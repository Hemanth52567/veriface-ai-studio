"""VeriFace AI Verification Studio — FastAPI forensic analysis backend."""

from __future__ import annotations

import base64
import os
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

import cv2
import mediapipe as mp
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision
from pydantic import BaseModel, Field

from forensics.ai_detector import (
    get_active_model_name,
    is_ai_model_available,
    predict_face_deepfake,
    warmup_ai_models,
)
from forensics.fusion import fuse_evidence
from forensics.ocular import analyze_ocular
from forensics.rppg import analyze_rppg, extract_face_rois
from forensics.spatial import analyze_spatial

_MODEL_PATH = Path(__file__).resolve().parent / "models" / "face_landmarker.task"
_mesh_lock = threading.Lock()
_landmarker = None
_warmup_done = False


def _get_face_landmarker():
    """Return a lazily initialized, reusable MediaPipe FaceLandmarker instance."""
    global _landmarker
    if _landmarker is None:
        if not _MODEL_PATH.is_file():
            raise FileNotFoundError(f"Missing FaceLandmarker model asset at {_MODEL_PATH}")
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(_MODEL_PATH)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.45,
            min_face_presence_confidence=0.45,
        )
        _landmarker = vision.FaceLandmarker.create_from_options(options)
    return _landmarker


def _background_warmup() -> None:
    global _warmup_done
    try:
        from download_models import main as download_missing_models

        download_missing_models()
        _get_face_landmarker()
        warmup_ai_models()
    finally:
        _warmup_done = True


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm up MediaPipe + 487MB Dual-ViT models in background so port binds immediately on HF cold-start
    threading.Thread(target=_background_warmup, daemon=True).start()
    yield
    global _landmarker
    if _landmarker is not None:
        _landmarker.close()
        _landmarker = None


app = FastAPI(title="VeriFace AI Verification Studio API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:4173",
        "http://localhost:4173",
        "https://hemanth52567.github.io",
    ],
    allow_origin_regex=r"https://.*\.hf\.space",
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class FrameRequest(BaseModel):
    jpeg: str = Field(max_length=1_500_000)
    green: list[float] = Field(default_factory=list, max_length=900)
    times: list[float] = Field(default_factory=list, max_length=900)
    rgb: list[list[float]] = Field(default_factory=list, max_length=900)
    iris_history: list[list[float]] = Field(default_factory=list, max_length=120)
    ai_history: list[float] = Field(default_factory=list, max_length=60)


class BatchFrameItem(BaseModel):
    time_s: float
    jpeg: str = Field(max_length=1_500_000)


class BatchAnalyzeRequest(BaseModel):
    frames: list[BatchFrameItem] = Field(min_length=1, max_length=16)


def _decode_jpeg(jpeg_b64: str) -> np.ndarray:
    """Validate and decode a base64 JPEG string (max 1280px dimension) into a BGR image."""
    payload = jpeg_b64.split(",", 1)[-1] if "," in jpeg_b64 else jpeg_b64
    try:
        raw = base64.b64decode(payload, validate=True)
        if raw[:2] != b"\xff\xd8":
            raise ValueError("Missing JPEG SOI marker")
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is None or max(img.shape[:2]) > 1280:
            raise ValueError("Invalid or oversized image")
        return img
    except Exception as exc:
        raise HTTPException(status_code=422, detail="Expected a valid JPEG frame (<= 1280px)") from exc


@app.get("/health")
@app.get("/api/health")
def health() -> dict:
    """Report backend readiness, pretrained ONNX AI model status, and forensic modules."""
    return {
        "status": "ok",
        "ready": _warmup_done,
        "mode": "ai+forensics" if is_ai_model_available() else "forensic-heuristic",
        "trained_weights": is_ai_model_available(),
        "ai_model": get_active_model_name(),
        "face_mesh_ready": _landmarker is not None,
        "model_asset": _MODEL_PATH.name if _MODEL_PATH.is_file() else None,
        "channels": ["spatial-vit-ensemble", "hemodynamics", "ocular", "fusion"],
    }


@app.post("/analyze")
@app.post("/api/analyze")
def analyze(req: FrameRequest) -> dict:
    """Analyze a video/webcam frame across spatial, hemodynamic, and ocular channels."""
    start = time.perf_counter()
    img = _decode_jpeg(req.jpeg)
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    rgb_img = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_img)

    with _mesh_lock:
        landmarker = _get_face_landmarker()
        result = landmarker.detect(mp_image)

    faces = result.face_landmarks or []
    face_detected = len(faces) > 0

    rois = None
    face_bbox_px = None
    ocular_res = {
        "eye_iou": None,
        "divergence_deg": None,
        "gaze_jitter": None,
        "ocular_authenticity": None,
        "current_iris": None,
        "overlays": None,
    }

    if face_detected:
        landmarks = faces[0]
        rois = extract_face_rois(landmarks, img.shape, img)
        bx, by, bw, bh = rois["face_bbox"]
        face_bbox_px = (
            int(bx * w),
            int(by * h),
            int((bx + bw) * w),
            int((by + bh) * h),
        )
        ocular_res = analyze_ocular(gray, landmarks, iris_history=req.iris_history or None)

    ai_res = predict_face_deepfake(img, face_bbox_px) if face_detected else None
    spatial_res = analyze_spatial(img, face_bbox=face_bbox_px, ai_prediction=ai_res)
    rppg_res = analyze_rppg(req.times, req.green, rgb=req.rgb or None)
    fusion_res = fuse_evidence(
        face_detected,
        spatial_res,
        rppg_res,
        ocular_res if face_detected else None,
        ai_history=req.ai_history or None,
    )

    latency_ms = round((time.perf_counter() - start) * 1000)

    return {
        "face": face_detected,
        "latency_ms": latency_ms,
        "rois": rois,
        "spatial": spatial_res,
        "hemodynamics": rppg_res,
        "ocular": ocular_res,
        "decision": fusion_res,
        "eye_iou": ocular_res["eye_iou"],
        "spectral_peak_hz": rppg_res["spectral_peak_hz"],
        "edge_variance": spatial_res["edge_variance"],
        "verdict": fusion_res["verdict"],
    }


@app.post("/analyze/batch")
@app.post("/api/analyze/batch")
def analyze_batch(req: BatchAnalyzeRequest) -> dict:
    """Analyze multiple evenly-sampled frames from an uploaded video for timeline consistency."""
    start = time.perf_counter()
    results = []
    ai_reals = []

    for item in req.frames:
        img = _decode_jpeg(item.jpeg)
        h, w = img.shape[:2]
        rgb_img = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_img)

        with _mesh_lock:
            landmarker = _get_face_landmarker()
            det = landmarker.detect(mp_image)

        faces = det.face_landmarks or []
        face_detected = len(faces) > 0
        face_bbox_px = None
        if face_detected:
            xs = [lm.x for lm in faces[0]]
            ys = [lm.y for lm in faces[0]]
            face_bbox_px = (
                max(0, int(min(xs) * w)),
                max(0, int(min(ys) * h)),
                min(w, int(max(xs) * w)),
                min(h, int(max(ys) * h)),
            )

        ai_res = predict_face_deepfake(img, face_bbox_px) if face_detected else None
        sp = analyze_spatial(img, face_bbox=face_bbox_px, ai_prediction=ai_res)
        if sp.get("ai_real_prob") is not None:
            ai_reals.append(sp["ai_real_prob"])

        results.append({
            "time_s": round(item.time_s, 2),
            "face": face_detected,
            "ai_real_prob": sp.get("ai_real_prob"),
            "artifact_score": sp["artifact_score"],
            "compression_tier": sp["compression_tier"],
        })

    avg_real = round(sum(ai_reals) / len(ai_reals), 4) if ai_reals else None
    if avg_real is None:
        verdict = "No faces detected across sampled frames"
    elif avg_real >= 0.68:
        verdict = "Verified: likely authentic"
    elif avg_real < 0.42:
        verdict = "Flagged: likely deepfake"
    else:
        verdict = "Borderline: manual review"

    return {
        "frames": results,
        "faces_found": len(ai_reals),
        "avg_ai_real": avg_real,
        "min_ai_real": round(min(ai_reals), 4) if ai_reals else None,
        "max_ai_real": round(max(ai_reals), 4) if ai_reals else None,
        "verdict": verdict,
        "latency_ms": round((time.perf_counter() - start) * 1000),
    }


# Serve built React production bundle for 100% offline single-server deployment
_DIST_DIR = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if _DIST_DIR.is_dir():
    _ASSETS_DIR = _DIST_DIR / "assets"
    if _ASSETS_DIR.is_dir():
        app.mount("/assets", StaticFiles(directory=str(_ASSETS_DIR)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        candidate = _DIST_DIR / full_path
        if full_path and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(_DIST_DIR / "index.html"))
