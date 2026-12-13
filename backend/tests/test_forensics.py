"""Unit and API tests for VeriFace forensic pipeline."""

from __future__ import annotations

import base64
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import app  # noqa: E402
from forensics.ai_detector import is_ai_model_available, predict_face_deepfake  # noqa: E402
from forensics.fusion import fuse_evidence  # noqa: E402
from forensics.ocular import analyze_ocular  # noqa: E402
from forensics.rppg import analyze_rppg  # noqa: E402
from forensics.spatial import analyze_spatial  # noqa: E402


class _Lm:
    def __init__(self, x: float, y: float):
        self.x = x
        self.y = y


def test_ocular_measures_consistent_corneal_highlights():
    gray = np.full((200, 200), 40, dtype=np.uint8)
    # Left iris centered at (60, 100), right iris centered at (140, 100)
    # Matching specular highlight offset (+2, -2) on both eyes
    gray[97:100, 61:64] = 240
    gray[97:100, 141:144] = 240

    lms = [_Lm(0.5, 0.5) for _ in range(478)]
    lms[33] = _Lm(0.25, 0.5)
    lms[133] = _Lm(0.35, 0.5)
    lms[362] = _Lm(0.65, 0.5)
    lms[263] = _Lm(0.75, 0.5)
    lms[468] = _Lm(0.30, 0.5)
    lms[469] = _Lm(0.33, 0.5)
    lms[471] = _Lm(0.27, 0.5)
    lms[473] = _Lm(0.70, 0.5)
    lms[474] = _Lm(0.73, 0.5)
    lms[476] = _Lm(0.67, 0.5)

    res = analyze_ocular(gray, lms)
    assert res["eye_iou"] is not None and res["eye_iou"] > 0.7
    assert res["divergence_deg"] is not None and res["divergence_deg"] < 5.0
    assert res["ocular_authenticity"] is not None and res["ocular_authenticity"] > 0.75


def test_flat_eye_returns_none():
    flat = np.full((120, 120), 80, dtype=np.uint8)
    lms = [_Lm(0.5, 0.5) for _ in range(478)]
    lms[33] = _Lm(0.25, 0.5)
    lms[133] = _Lm(0.35, 0.5)
    lms[362] = _Lm(0.65, 0.5)
    lms[263] = _Lm(0.75, 0.5)
    lms[468] = _Lm(0.30, 0.5)
    lms[473] = _Lm(0.70, 0.5)

    res = analyze_ocular(flat, lms)
    assert res["eye_iou"] is None
    assert res["ocular_authenticity"] is None


def test_flat_rppg_returns_none():
    t = np.arange(300) / 30.0
    flat_green = np.full(300, 110.0)
    res = analyze_rppg(t.tolist(), flat_green.tolist())
    assert res["bpm"] is None
    assert res["spectral_peak_hz"] is None


def test_short_2s_rppg_succeeds_provisionally():
    t = np.arange(60) / 30.0  # 2.0 seconds
    pulse = 1.5 * np.sin(2.0 * math.pi * 1.2 * t)
    green = 128.0 + pulse
    rgb = np.column_stack([140.0 + 0.3 * pulse, green, 110.0 + 0.2 * pulse])
    res = analyze_rppg(t.tolist(), green.tolist(), rgb=rgb.tolist())
    assert res["rppg_authenticity"] is not None
    assert res["provisional"] is True
    assert res["bpm"] is not None and 65 <= res["bpm"] <= 80


def test_spatial_returns_expected_heatmaps():
    img = np.random.randint(60, 180, (240, 320, 3), dtype=np.uint8)
    res = analyze_spatial(img, face_bbox=(80, 40, 240, 200))
    assert 0.0 <= res["artifact_score"] <= 1.0
    assert 0.0 <= res["spatial_authenticity"] <= 1.0
    assert res["edge_variance"] > 0
    assert len(res["heatmaps"]["blend"]) == 240
    assert len(res["heatmaps"]["frequency"]) == 240
    assert len(res["heatmaps"]["noise"]) == 240


def test_rppg_detects_synthetic_72bpm_pulse():
    fs = 30.0
    duration = 10.0
    t = np.linspace(0.0, duration, int(fs * duration))
    freq_hz = 1.2  # 72 BPM
    # Clean green-channel pulse plus slight RGB modulation
    pulse = 1.5 * np.sin(2.0 * math.pi * freq_hz * t)
    green = 128.0 + pulse
    rgb = np.column_stack([140.0 + 0.3 * pulse, green, 110.0 + 0.2 * pulse])

    res = analyze_rppg(t.tolist(), green.tolist(), rgb=rgb.tolist())
    assert res["bpm"] is not None
    assert 68 <= res["bpm"] <= 76
    assert res["spectral_peak_hz"] is not None
    assert res["rppg_authenticity"] is not None and res["rppg_authenticity"] > 0.6
    assert len(res["waveform"]) > 20


def test_fusion_adapts_weights_for_c40():
    spatial = {"spatial_authenticity": 0.45, "artifact_score": 0.55, "compression_tier": "c40"}
    rppg = {"rppg_authenticity": 0.20, "bpm": None, "coherence": 0.22}
    ocular = {"ocular_authenticity": 0.20, "eye_iou": 0.18, "divergence_deg": 19.0}

    decision = fuse_evidence(True, spatial, rppg, ocular)
    assert decision["weights"]["spatial"] < decision["weights"]["rppg"]
    assert decision["telemetry_band"] == "anomalous"
    assert decision["fusion_score"] < 0.40

    blank = fuse_evidence(False, spatial, rppg, None)
    assert blank["verdict"] == "No face detected"
    assert blank["fusion_score"] is None


def test_fusion_consensus_prevents_ai_deepfake_borderline_dilution():
    ai_fake_spatial = {
        "spatial_authenticity": 0.12,
        "artifact_score": 0.88,
        "heuristic_artifact": 0.45,
        "compression_tier": "RAW / c23",
        "trained_weights": True,
        "ai_real_prob": 0.12,
    }
    noisy_rppg = {"rppg_authenticity": 0.65, "bpm": 70, "coherence": 0.60, "provisional": True}
    noisy_ocular = {"ocular_authenticity": 0.58, "eye_iou": 0.45, "divergence_deg": 12.0}

    decision = fuse_evidence(True, ai_fake_spatial, noisy_rppg, noisy_ocular, ai_history=[0.10, 0.14])
    assert decision["fusion_score"] < 0.42
    assert decision["verdict"] == "Flagged: likely deepfake"

    ai_real_spatial = {
        "spatial_authenticity": 0.86,
        "artifact_score": 0.14,
        "heuristic_artifact": 0.25,
        "compression_tier": "low light",
        "trained_weights": True,
        "ai_real_prob": 0.88,
    }
    dim_ocular = {"ocular_authenticity": 0.35, "eye_iou": 0.25, "divergence_deg": 16.0}
    real_decision = fuse_evidence(True, ai_real_spatial, noisy_rppg, dim_ocular, ai_history=[0.84, 0.86])
    assert real_decision["fusion_score"] >= 0.68
    assert real_decision["verdict"] == "Verified: likely authentic"


def test_ai_detector_loads_and_skips_blank_face():
    if not is_ai_model_available():
        pytest.skip("ONNX weights not present in CI environment")
    assert is_ai_model_available() is True
    img = np.full((240, 320, 3), 120, dtype=np.uint8)
    skipped = predict_face_deepfake(img, None)
    assert skipped["model_loaded"] is True
    assert skipped["fake_prob"] is None

    pred = predict_face_deepfake(img, (60, 40, 260, 220))
    assert pred["model_loaded"] is True
    assert "Dual-ViT FP32 Ensemble" in pred["model_name"]
    assert pred["real_prob"] is not None and pred["fake_prob"] is not None
    assert abs((pred["real_prob"] + pred["fake_prob"]) - 1.0) < 1e-3
    assert "vit_base_fake" in pred["ensemble_details"]
    assert "community_forensics_fake" in pred["ensemble_details"]


def test_api_health_and_analyze():
    img = np.full((240, 320, 3), 120, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        resp = client.post("/analyze", json={"jpeg": b64, "green": [], "times": []})
        assert resp.status_code == 200
        data = resp.json()
        assert data["face"] is False
        assert data["decision"]["verdict"] == "No face detected"
        assert "heatmaps" in data["spatial"]

        batch_resp = client.post(
            "/analyze/batch",
            json={"frames": [{"time_s": 0.5, "jpeg": b64}, {"time_s": 1.5, "jpeg": b64}]},
        )
        assert batch_resp.status_code == 200
        batch_data = batch_resp.json()
        assert batch_data["faces_found"] == 0
        assert len(batch_data["frames"]) == 2
