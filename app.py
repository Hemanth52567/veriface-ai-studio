"""Hugging Face Gradio Space entrypoint for VeriFace AI Verification Studio."""

from __future__ import annotations

import base64
import json
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKEND_DIR = ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import cv2
import gradio as gr
import mediapipe as mp
import numpy as np

from download_models import main as download_missing_models
from forensics.ai_detector import get_active_model_name, predict_face_deepfake, warmup_ai_models
from forensics.fusion import fuse_evidence
from forensics.ocular import analyze_ocular
from forensics.rppg import analyze_rppg, extract_face_rois
from forensics.spatial import analyze_spatial

_MODEL_PATH = BACKEND_DIR / "models" / "face_landmarker.task"
_LOCK = threading.Lock()
_LANDMARKER = None
_READY = False

try:
    import spaces
    _GPU_DECORATOR = spaces.GPU
except ImportError:
    def _GPU_DECORATOR(fn):
        return fn


def _ensure_ready() -> None:
    global _LANDMARKER, _READY
    if _READY:
        return
    with _LOCK:
        if _READY:
            return
        download_missing_models()
        if _LANDMARKER is None:
            from mediapipe.tasks.python import BaseOptions, vision

            opts = vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(_MODEL_PATH)),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.45,
                min_face_presence_confidence=0.45,
            )
            _LANDMARKER = vision.FaceLandmarker.create_from_options(opts)
        warmup_ai_models()
        _READY = True


threading.Thread(target=_ensure_ready, daemon=True).start()


def _analyze_bgr_frame(img_bgr: np.ndarray, times=None, green=None, rgb=None, ai_history=None) -> dict:
    _ensure_ready()
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    rgb_img = np.ascontiguousarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_img)

    with _LOCK:
        det = _LANDMARKER.detect(mp_image)

    faces = det.face_landmarks or []
    face_detected = len(faces) > 0
    rois = None
    face_bbox_px = None
    ocular_res = {"eye_iou": None, "divergence_deg": None, "gaze_jitter": None, "ocular_authenticity": None}

    if face_detected:
        lms = faces[0]
        rois = extract_face_rois(lms, img_bgr.shape, img_bgr)
        bx, by, bw, bh = rois["face_bbox"]
        face_bbox_px = (int(bx * w), int(by * h), int((bx + bw) * w), int((by + bh) * h))
        ocular_res = analyze_ocular(gray, lms)

    ai_res = predict_face_deepfake(img_bgr, face_bbox_px) if face_detected else None
    spatial_res = analyze_spatial(img_bgr, face_bbox=face_bbox_px, ai_prediction=ai_res)
    rppg_res = analyze_rppg(times or [], green or [], rgb=rgb or None)
    decision = fuse_evidence(face_detected, spatial_res, rppg_res, ocular_res if face_detected else None, ai_history=ai_history)

    annotated = rgb_img.copy()
    if rois and rois.get("face_bbox"):
        fx, fy, fw, fh = rois["face_bbox"]
        cv2.rectangle(annotated, (int(fx * w), int(fy * h)), (int((fx + fw) * w), int((fy + fh) * h)), (119, 237, 190), 2)
        for key in ("forehead", "left_cheek", "right_cheek"):
            rx, ry, rw, rh = rois[key]
            cv2.rectangle(annotated, (int(rx * w), int(ry * h)), (int((rx + rw) * w), int((ry + rh) * h)), (131, 207, 255), 1)

    return {
        "annotated_rgb": annotated,
        "rois": rois,
        "spatial": spatial_res,
        "hemodynamics": rppg_res,
        "ocular": ocular_res,
        "decision": decision,
    }


@_GPU_DECORATOR
def analyze_image(image_rgb: np.ndarray):
    if image_rgb is None:
        return None, "Upload or capture an image.", {}, {}
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    res = _analyze_bgr_frame(bgr)
    dec = res["decision"]
    sp = res["spatial"]
    oc = res["ocular"]
    summary = (
        f"### {dec['verdict']}\n"
        f"**{dec['label']}** · Model: `{get_active_model_name()}`\n\n"
        f"{dec['detail']}\n\n"
        f"- **Spatial / AI**: artifact `{sp['artifact_score']}` · compression `{sp['compression_tier']}` · Laplacian `{sp['edge_variance']}`\n"
        f"- **Ocular**: highlight IoU `{oc.get('eye_iou')}` · divergence `{oc.get('divergence_deg')}°`"
    )
    return res["annotated_rgb"], summary, dec, sp


@_GPU_DECORATOR
def analyze_video(video_path: str):
    if not video_path:
        return None, "Upload a video file to scan.", {}
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, "Could not open video file.", {}

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total_frames / fps if total_frames > 0 else 0.0

    # Sample up to 180 frames evenly or sequentially for rPPG + 6 keyframes for Dual-ViT AI
    times, green, rgb_series = [], [], []
    ai_history = []
    last_annotated = None
    last_res = None

    step = max(1, total_frames // 180) if total_frames > 180 else 1
    ai_stride = max(1, total_frames // 6) if total_frames >= 6 else 1
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t_s = idx / fps
        if idx % step == 0:
            # Sample skin ROI or center face proxy for rPPG
            h, w = frame.shape[:2]
            patch = frame[int(h * 0.25) : int(h * 0.65), int(w * 0.35) : int(w * 0.65)]
            if patch.size > 0:
                bgr_mean = patch.mean(axis=(0, 1))
                times.append(t_s)
                green.append(float(bgr_mean[1]))
                rgb_series.append([float(bgr_mean[2]), float(bgr_mean[1]), float(bgr_mean[0])])

        if idx % ai_stride == 0 and len(ai_history) < 6:
            res = _analyze_bgr_frame(frame, times=times, green=green, rgb=rgb_series, ai_history=ai_history)
            last_res = res
            last_annotated = res["annotated_rgb"]
            if res["spatial"].get("ai_real_prob") is not None:
                ai_history.append(res["spatial"]["ai_real_prob"])
        idx += 1
    cap.release()

    if last_res is None:
        return None, "No readable frames found in video.", {}

    # Final rPPG evaluation across full collected trace
    rppg_final = analyze_rppg(times, green, rgb=rgb_series)
    dec_final = fuse_evidence(
        last_res["rois"] is not None,
        last_res["spatial"],
        rppg_final,
        last_res["ocular"] if last_res["rois"] is not None else None,
        ai_history=ai_history[:-1] if len(ai_history) > 1 else None,
    )
    sp = last_res["spatial"]
    oc = last_res["ocular"]
    summary = (
        f"### {dec_final['verdict']}\n"
        f"**{dec_final['label']}** · Duration `{duration:.1f}s` · Sampled `{len(ai_history)}` AI keyframes\n\n"
        f"{dec_final['detail']}\n\n"
        f"- **Spatial / AI**: smoothed real `{(dec_final.get('smoothed_ai_real') or 0)*100:.0f}%` · `{sp['compression_tier']}`\n"
        f"- **Hemodynamics (rPPG)**: `{rppg_final.get('bpm') or '—'} BPM` · coherence `{rppg_final.get('coherence')}` · SNR `{rppg_final.get('snr')}`\n"
        f"- **Ocular**: highlight IoU `{oc.get('eye_iou')}` · divergence `{oc.get('divergence_deg')}°`"
    )
    return last_annotated, summary, {"decision": dec_final, "hemodynamics": rppg_final, "ocular": oc}


@_GPU_DECORATOR
def analyze_api(payload_json: str) -> dict:
    """JSON API endpoint for the GitHub Pages React studio."""
    _ensure_ready()
    t0 = time.perf_counter()
    req = json.loads(payload_json)
    b64 = req.get("jpeg", "")
    if "," in b64:
        b64 = b64.split(",", 1)[1]
    raw = base64.b64decode(b64, validate=True)
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Invalid JPEG")

    res = _analyze_bgr_frame(
        img,
        times=req.get("times") or [],
        green=req.get("green") or [],
        rgb=req.get("rgb") or None,
        ai_history=req.get("ai_history") or None,
    )
    # Include ear/head_yaw/overlays/iris_history support via analyze_ocular
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    rgb_img = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_img)
    with _LOCK:
        det = _LANDMARKER.detect(mp_image)
    faces = det.face_landmarks or []
    ocular_res = res["ocular"]
    if faces and req.get("iris_history"):
        ocular_res = analyze_ocular(gray, faces[0], iris_history=req.get("iris_history"))
        res["decision"] = fuse_evidence(
            True, res["spatial"], res["hemodynamics"], ocular_res, ai_history=req.get("ai_history") or None
        )

    return {
        "face": res["rois"] is not None,
        "latency_ms": round((time.perf_counter() - t0) * 1000),
        "rois": res["rois"],
        "spatial": res["spatial"],
        "hemodynamics": res["hemodynamics"],
        "ocular": ocular_res,
        "decision": res["decision"],
    }


@_GPU_DECORATOR
def batch_api(payload_json: str) -> dict:
    """Batch JSON API endpoint for multi-frame video timeline scan."""
    _ensure_ready()
    t0 = time.perf_counter()
    req = json.loads(payload_json)
    results = []
    ai_reals = []
    for item in req.get("frames", [])[:12]:
        b64 = item.get("jpeg", "")
        if "," in b64:
            b64 = b64.split(",", 1)[1]
        raw = base64.b64decode(b64, validate=True)
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        res = _analyze_bgr_frame(img)
        sp = res["spatial"]
        if sp.get("ai_real_prob") is not None:
            ai_reals.append(sp["ai_real_prob"])
        results.append({
            "time_s": round(float(item.get("time_s", 0.0)), 2),
            "face": res["rois"] is not None,
            "ai_real_prob": sp.get("ai_real_prob"),
            "artifact_score": sp["artifact_score"],
            "compression_tier": sp["compression_tier"],
        })

    avg_real = round(sum(ai_reals) / len(ai_reals), 4) if ai_reals else None
    verdict = (
        "No faces detected across sampled frames"
        if avg_real is None
        else "Verified: likely authentic"
        if avg_real >= 0.68
        else "Flagged: likely deepfake"
        if avg_real < 0.42
        else "Borderline: manual review"
    )
    return {
        "frames": results,
        "faces_found": len(ai_reals),
        "avg_ai_real": avg_real,
        "verdict": verdict,
        "latency_ms": round((time.perf_counter() - t0) * 1000),
    }


with gr.Blocks(title="VeriFace AI | Verification Studio", theme=gr.themes.Base()) as demo:
    gr.Markdown(
        "# VeriFace AI | Verification Studio\n"
        "Multi-modal deepfake inspection combining **Dual-ViT FP32 Ensemble** (Spatial AI), "
        "**POS Hemodynamics (rPPG)**, and **MediaPipe Ocular Corneal Highlights**."
    )
    with gr.Tab("Video Verification"):
        with gr.Row():
            vid_in = gr.Video(label="Upload Video or Record")
            vid_out = gr.Image(label="Tracked Face & Skin ROIs")
        vid_btn = gr.Button("Analyze Video", variant="primary")
        vid_md = gr.Markdown("Upload a video and click **Analyze Video**.")
        vid_json = gr.JSON(label="Detailed Telemetry")
        vid_btn.click(fn=analyze_video, inputs=vid_in, outputs=[vid_out, vid_md, vid_json])

    with gr.Tab("Image / Webcam Snapshot"):
        with gr.Row():
            img_in = gr.Image(label="Camera or Image", sources=["webcam", "upload"], type="numpy")
            img_out = gr.Image(label="Tracked Face & Skin ROIs")
        img_btn = gr.Button("Analyze Frame", variant="primary")
        img_md = gr.Markdown("Capture or upload a face image and click **Analyze Frame**.")
        with gr.Row():
            img_dec = gr.JSON(label="Fusion Decision")
            img_sp = gr.JSON(label="Spatial & AI Details")
        img_btn.click(fn=analyze_image, inputs=img_in, outputs=[img_out, img_md, img_dec, img_sp])

    with gr.Accordion("API Bridge (for GitHub Pages Frontend)", open=False):
        _api_in = gr.Textbox(visible=False)
        _api_out = gr.JSON(visible=False)
        _api_btn = gr.Button("Analyze API", visible=False)
        _api_btn.click(fn=analyze_api, inputs=_api_in, outputs=_api_out, api_name="analyze_api")
        _batch_btn = gr.Button("Batch API", visible=False)
        _batch_btn.click(fn=batch_api, inputs=_api_in, outputs=_api_out, api_name="batch_api")

if __name__ == "__main__":
    demo.launch()
