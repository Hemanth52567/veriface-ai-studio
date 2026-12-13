"""Spatial texture, compression, and blend-salience forensic analysis."""

from __future__ import annotations

import cv2
import numpy as np


HEATMAP_COLS = 40
HEATMAP_ROWS = 6


def _downsample_grid(arr: np.ndarray, rows: int = HEATMAP_ROWS, cols: int = HEATMAP_COLS) -> list[float]:
    """Resize a 2D map into a normalized flattened [rows x cols] grid in [0, 1]."""
    if arr.size == 0:
        return [0.0] * (rows * cols)
    resized = cv2.resize(arr.astype(np.float32), (cols, rows), interpolation=cv2.INTER_AREA)
    lo = float(resized.min())
    hi = float(resized.max())
    if hi - lo < 1e-6:
        return [0.0] * (rows * cols)
    norm = np.clip((resized - lo) / (hi - lo), 0.0, 1.0)
    return [round(float(v), 3) for v in norm.ravel()]


def _estimate_jpeg_blockiness(gray: np.ndarray) -> float:
    """Estimate 8x8 block boundary discontinuity relative to interior gradients."""
    f = gray.astype(np.float32)
    h, w = f.shape
    if h < 24 or w < 24:
        return 0.0
    dx = np.abs(np.diff(f, axis=1))
    dy = np.abs(np.diff(f, axis=0))

    bx = dx[:, 7::8]
    ix = np.delete(dx, slice(7, None, 8), axis=1)
    by = dy[7::8, :]
    iy = np.delete(dy, slice(7, None, 8), axis=0)

    b_mean = 0.5 * (float(bx.mean()) + float(by.mean())) if bx.size and by.size else 0.0
    i_mean = 0.5 * (float(ix.mean()) + float(iy.mean())) if ix.size and iy.size else 1.0
    ratio = b_mean / (i_mean + 1e-5)
    return float(np.clip((ratio - 0.95) / 0.65, 0.0, 1.0))


def _estimate_frequency_artifact(gray: np.ndarray) -> tuple[float, np.ndarray]:
    """Compute 2D FFT high-frequency periodicity score and spatial frequency map."""
    f = gray.astype(np.float32)
    h, w = f.shape
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    spectrum = np.abs(np.fft.fftshift(np.fft.fft2((f - f.mean()) * win)))
    log_spec = np.log1p(spectrum)

    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    max_r = min(cy, cx)
    mid_ring = (dist >= 0.30 * max_r) & (dist <= 0.85 * max_r)
    if not mid_ring.any():
        return 0.0, np.zeros_like(f)

    ring_vals = log_spec[mid_ring]
    peak_ratio = float((np.percentile(ring_vals, 99.5) - np.median(ring_vals)) / (np.std(ring_vals) + 1e-5))
    freq_score = float(np.clip((peak_ratio - 3.2) / 4.5, 0.0, 1.0))

    # Local high-pass energy map for visualization
    blur = cv2.GaussianBlur(f, (7, 7), 1.5)
    hp_map = np.abs(f - blur)
    return freq_score, hp_map


def analyze_spatial(
    img_bgr: np.ndarray,
    face_bbox: tuple[int, int, int, int] | None = None,
    ai_prediction: dict | None = None,
) -> dict:
    """Run spatial texture, compression, and blend-boundary forensics on a BGR image."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    if face_bbox is not None:
        x1, y1, x2, y2 = face_bbox
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
    else:
        x1, y1, x2, y2 = int(0.25 * w), int(0.15 * h), int(0.75 * w), int(0.85 * h)

    face_gray = gray[y1:y2, x1:x2] if (x2 - x1 > 16 and y2 - y1 > 16) else gray
    edge_variance = float(cv2.Laplacian(face_gray, cv2.CV_64F).var())
    mean_luma = float(face_gray.mean())

    # Noise residual: high-frequency residual from 3x3 median filter
    denoised = cv2.medianBlur(gray, 3)
    residual = np.abs(gray.astype(np.float32) - denoised.astype(np.float32))

    # Compare face interior noise vs outer boundary noise to spot face-swap pasting
    face_mask = np.zeros((h, w), dtype=np.uint8)
    face_mask[y1:y2, x1:x2] = 1
    kernel = np.ones((15, 15), np.uint8)
    dilated = cv2.dilate(face_mask, kernel)
    eroded = cv2.erode(face_mask, kernel)
    boundary_ring = (dilated == 1) & (eroded == 0)

    inner_noise = float(residual[eroded == 1].std()) if (eroded == 1).any() else float(residual.std())
    outer_noise = float(residual[face_mask == 0].std()) if (face_mask == 0).any() else inner_noise
    noise_mismatch = abs(inner_noise - outer_noise) / (max(inner_noise, outer_noise) + 1e-4)
    noise_mismatch = float(np.clip(noise_mismatch, 0.0, 1.0))

    # Blend salience map: emphasize high-gradient seam around face boundary + residual mismatch
    gx = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    boundary_grad = float(grad_mag[boundary_ring].mean()) if boundary_ring.any() else float(grad_mag.mean())
    inner_grad = float(grad_mag[eroded == 1].mean()) if (eroded == 1).any() else float(grad_mag.mean())
    seam_ratio = float(np.clip((boundary_grad / (inner_grad + 1e-4) - 1.1) / 1.4, 0.0, 1.0))

    blend_map = grad_mag * (0.4 + 0.6 * dilated.astype(np.float32))

    blockiness = _estimate_jpeg_blockiness(face_gray)
    freq_score, freq_map = _estimate_frequency_artifact(face_gray)

    if mean_luma < 52.0:
        compression_tier = "low light"
    elif blockiness >= 0.45 or edge_variance < 45.0:
        compression_tier = "c40"
    else:
        compression_tier = "RAW / c23"

    # Weighted heuristic artifact likelihood (0 = clean, 1 = strong synthetic/blend anomalies)
    heuristic_artifact = float(
        np.clip(
            0.35 * noise_mismatch + 0.30 * seam_ratio + 0.25 * freq_score + 0.10 * blockiness,
            0.0,
            1.0,
        )
    )

    ai_fake_prob = ai_prediction.get("fake_prob") if ai_prediction else None
    ai_real_prob = ai_prediction.get("real_prob") if ai_prediction else None
    trained_weights = ai_fake_prob is not None

    if trained_weights:
        artifact_score = float(np.clip(0.75 * float(ai_fake_prob) + 0.25 * heuristic_artifact, 0.0, 1.0))
    else:
        artifact_score = heuristic_artifact

    spatial_authenticity = float(np.clip(1.0 - artifact_score, 0.0, 1.0))

    return {
        "artifact_score": round(artifact_score, 3),
        "heuristic_artifact": round(heuristic_artifact, 3),
        "spatial_authenticity": round(spatial_authenticity, 3),
        "trained_weights": trained_weights,
        "ai_model_name": ai_prediction.get("model_name") if ai_prediction else None,
        "ai_real_prob": ai_real_prob,
        "ai_fake_prob": ai_fake_prob,
        "ai_inference_ms": ai_prediction.get("ai_inference_ms") if ai_prediction else None,
        "edge_variance": round(edge_variance, 2),
        "compression_tier": compression_tier,
        "blockiness": round(blockiness, 3),
        "noise_mismatch": round(noise_mismatch, 3),
        "seam_ratio": round(seam_ratio, 3),
        "freq_score": round(freq_score, 3),
        "mean_luma": round(mean_luma, 1),
        "heatmaps": {
            "blend": _downsample_grid(blend_map),
            "frequency": _downsample_grid(freq_map),
            "noise": _downsample_grid(residual),
        },
    }
