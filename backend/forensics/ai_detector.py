"""Full-precision Dual-ViT ONNX deepfake ensemble (Deep-Fake-Detector-v2 FP32 + CommunityForensics-ViT-384 FP32)."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
_VIT_FP32_PATH = _MODELS_DIR / "deepfake_vit_fp32.onnx"
_VIT_INT8_PATH = _MODELS_DIR / "deepfake_vit_int8.onnx"
_CF_384_FP32_PATH = _MODELS_DIR / "community_forensics_384_fp32.onnx"

_CF_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
_CF_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

_SESSION_LOCK = threading.Lock()
_SESSIONS: dict[str, ort.InferenceSession] = {}


def _resolve_vit_path() -> Path | None:
    if _VIT_FP32_PATH.is_file():
        return _VIT_FP32_PATH
    if _VIT_INT8_PATH.is_file():
        return _VIT_INT8_PATH
    return None


def is_ai_model_available() -> bool:
    """Return True if at least one pretrained ONNX deepfake model is available on disk."""
    return _resolve_vit_path() is not None or _CF_384_FP32_PATH.is_file()


def get_active_model_name() -> str | None:
    has_vit_fp32 = _VIT_FP32_PATH.is_file()
    has_vit_int8 = _VIT_INT8_PATH.is_file()
    has_cf = _CF_384_FP32_PATH.is_file()
    if has_vit_fp32 and has_cf:
        return "Dual-ViT FP32 Ensemble (ViT-Base-224 + CommunityForensics-384)"
    if has_vit_fp32:
        return "Deep-Fake-Detector-v2 (ViT-Base FP32)"
    if has_cf:
        return "CommunityForensics-ViT (384px FP32)"
    if has_vit_int8:
        return "Deep-Fake-Detector-v2 (ViT-Base INT8)"
    return None


def _load_session(key: str, path: Path) -> ort.InferenceSession | None:
    if key in _SESSIONS:
        return _SESSIONS[key]
    if not path.is_file():
        return None
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    _SESSIONS[key] = sess
    return sess


def warmup_ai_models() -> None:
    """Lazily initialize all available ONNX inference sessions."""
    with _SESSION_LOCK:
        vit_path = _resolve_vit_path()
        if vit_path is not None:
            _load_session("vit", vit_path)
        if _CF_384_FP32_PATH.is_file():
            _load_session("cf384", _CF_384_FP32_PATH)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def _crop_face(img_bgr: np.ndarray, face_bbox: tuple[int, int, int, int]) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = face_bbox
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    mx = int(0.18 * bw)
    my = int(0.18 * bh)
    cx1 = max(0, x1 - mx)
    cy1 = max(0, y1 - my)
    cx2 = min(w, x2 + mx)
    cy2 = min(h, y2 + my)
    crop = img_bgr[cy1:cy2, cx1:cx2]
    return crop if crop.size > 0 else img_bgr


def predict_face_deepfake(
    img_bgr: np.ndarray,
    face_bbox: tuple[int, int, int, int] | None,
) -> dict:
    """Run the full-precision Dual-ViT ensemble on the cropped face region."""
    warmup_ai_models()
    model_name = get_active_model_name()
    if not _SESSIONS:
        return {
            "model_loaded": False,
            "model_name": None,
            "real_prob": None,
            "fake_prob": None,
            "ai_inference_ms": None,
        }

    if face_bbox is None:
        return {
            "model_loaded": True,
            "model_name": model_name,
            "real_prob": None,
            "fake_prob": None,
            "ai_inference_ms": 0.0,
        }

    t0 = time.perf_counter()
    crop_bgr = _crop_face(img_bgr, face_bbox)
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)

    preds: list[tuple[float, float]] = []  # (weight, fake_prob)
    details: dict[str, float] = {}

    if "vit" in _SESSIONS:
        sess = _SESSIONS["vit"]
        resized_224 = cv2.resize(crop_rgb, (224, 224), interpolation=cv2.INTER_CUBIC)
        tensor_224 = (resized_224.astype(np.float32) / 127.5) - 1.0
        tensor_224 = np.transpose(tensor_224, (2, 0, 1))[None, ...]
        with _SESSION_LOCK:
            out = sess.run(None, {sess.get_inputs()[0].name: tensor_224})
        probs = _softmax(np.asarray(out[0][0], dtype=np.float64))
        vit_fake = float(probs[1])
        preds.append((0.60, vit_fake))
        details["vit_base_fake"] = round(vit_fake, 4)

    if "cf384" in _SESSIONS:
        sess = _SESSIONS["cf384"]
        resized_384 = cv2.resize(crop_rgb, (384, 384), interpolation=cv2.INTER_CUBIC)
        tensor_384 = ((resized_384.astype(np.float32) / 255.0) - _CF_MEAN) / _CF_STD
        tensor_384 = np.transpose(tensor_384, (2, 0, 1))[None, ...]
        with _SESSION_LOCK:
            out = sess.run(None, {sess.get_inputs()[0].name: tensor_384})
        probs = _softmax(np.asarray(out[0][0], dtype=np.float64))
        cf_fake = float(probs[1])
        preds.append((0.40, cf_fake))
        details["community_forensics_fake"] = round(cf_fake, 4)

    w_sum = sum(w for w, _ in preds)
    fake_prob = sum(w * p for w, p in preds) / w_sum
    real_prob = 1.0 - fake_prob
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "model_loaded": True,
        "model_name": model_name,
        "real_prob": round(real_prob, 4),
        "fake_prob": round(fake_prob, 4),
        "ai_inference_ms": round(elapsed_ms, 1),
        "ensemble_details": details,
    }
