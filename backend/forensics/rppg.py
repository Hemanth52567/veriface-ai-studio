"""Hemodynamic (rPPG) pulse signal extraction and cardiac-band PSD analysis."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt, welch


def _clamp_box(x1: float, y1: float, x2: float, y2: float) -> list[float]:
    """Clamp normalized [x, y, w, h] ROI box to [0, 1]."""
    x1 = float(np.clip(x1, 0.0, 0.98))
    y1 = float(np.clip(y1, 0.0, 0.98))
    x2 = float(np.clip(x2, x1 + 0.02, 1.0))
    y2 = float(np.clip(y2, y1 + 0.02, 1.0))
    return [round(x1, 4), round(y1, 4), round(x2 - x1, 4), round(y2 - y1, 4)]


def extract_face_rois(landmarks, img_shape: tuple[int, int, int], img_bgr: np.ndarray) -> dict:
    """Compute normalized face bbox and forehead/cheek ROIs from FaceMesh landmarks,
    plus the current frame's mean RGB across skin ROIs.
    """
    h, w = img_shape[:2]
    xs = [lm.x for lm in landmarks]
    ys = [lm.y for lm in landmarks]
    fx1, fy1, fx2, fy2 = min(xs), min(ys), max(xs), max(ys)
    fw, fh = max(fx2 - fx1, 0.05), max(fy2 - fy1, 0.05)

    forehead = _clamp_box(
        landmarks[109].x,
        max(fy1, landmarks[10].y + 0.01 * fh),
        landmarks[338].x,
        landmarks[151].y + 0.04 * fh,
    )
    left_cheek = _clamp_box(
        landmarks[116].x,
        landmarks[118].y,
        landmarks[101].x,
        landmarks[205].y,
    )
    right_cheek = _clamp_box(
        landmarks[330].x,
        landmarks[347].y,
        landmarks[345].x,
        landmarks[425].y,
    )
    face_bbox = _clamp_box(fx1, fy1, fx2, fy2)

    rgb_samples = []
    for box in (forehead, left_cheek, right_cheek):
        px1 = max(0, int(box[0] * w))
        py1 = max(0, int(box[1] * h))
        px2 = min(w, int((box[0] + box[2]) * w))
        py2 = min(h, int((box[1] + box[3]) * h))
        if px2 > px1 and py2 > py1:
            patch = img_bgr[py1:py2, px1:px2]
            bgr_mean = patch.mean(axis=(0, 1))
            rgb_samples.append([float(bgr_mean[2]), float(bgr_mean[1]), float(bgr_mean[0])])

    if rgb_samples:
        rgb_mean = np.mean(rgb_samples, axis=0)
        sample_rgb = [round(float(rgb_mean[0]), 3), round(float(rgb_mean[1]), 3), round(float(rgb_mean[2]), 3)]
    else:
        sample_rgb = None

    return {
        "face_bbox": face_bbox,
        "forehead": forehead,
        "left_cheek": left_cheek,
        "right_cheek": right_cheek,
        "sample_rgb": sample_rgb,
    }


def _pos_signal(rgb: np.ndarray, fs: float) -> np.ndarray:
    """Plane-Orthogonal-to-Skin (POS) pulse projection over an RGB time series."""
    win_len = max(10, int(round(1.6 * fs)))
    n = len(rgb)
    if n <= win_len:
        mean_c = np.mean(rgb, axis=0) + 1e-6
        cn = rgb / mean_c
        s1 = cn[:, 1] - cn[:, 2]
        s2 = cn[:, 1] + cn[:, 2] - 2.0 * cn[:, 0]
        alpha = np.std(s1) / (np.std(s2) + 1e-6)
        return s1 + alpha * s2

    pulse = np.zeros(n, dtype=np.float64)
    for start in range(0, n - win_len + 1):
        end = start + win_len
        seg = rgb[start:end]
        cn = seg / (np.mean(seg, axis=0) + 1e-6)
        s1 = cn[:, 1] - cn[:, 2]
        s2 = cn[:, 1] + cn[:, 2] - 2.0 * cn[:, 0]
        alpha = np.std(s1) / (np.std(s2) + 1e-6)
        h_seg = s1 + alpha * s2
        pulse[start:end] += h_seg - np.mean(h_seg)
    return pulse


def analyze_rppg(
    times: list[float],
    green: list[float],
    rgb: list[list[float]] | None = None,
) -> dict:
    """Estimate cardiac-band rPPG spectral peak, BPM, SNR, and coherence."""
    t_raw = np.asarray(times, dtype=np.float64)
    g_raw = np.asarray(green, dtype=np.float64)

    empty_result = {
        "bpm": None,
        "spectral_peak_hz": None,
        "snr": 0.0,
        "coherence": 0.0,
        "rppg_authenticity": None,
        "provisional": True,
        "waveform": [],
        "buffered_seconds": 0.0,
        "reason": "awaiting samples",
    }

    if len(t_raw) < 2 or len(t_raw) != len(g_raw):
        return empty_result

    valid_mask = np.isfinite(t_raw) & np.isfinite(g_raw)
    t = t_raw[valid_mask]
    g = g_raw[valid_mask]
    use_rgb = None
    if rgb is not None and len(rgb) == len(t_raw):
        rgb_cand = np.asarray(rgb, dtype=np.float64)
        if rgb_cand.ndim == 2 and rgb_cand.shape[1] == 3:
            rgb_valid = rgb_cand[valid_mask]
            if np.isfinite(rgb_valid).all():
                use_rgb = rgb_valid

    if len(t) >= 2:
        keep = [0]
        for idx in range(1, len(t)):
            if t[idx] > t[keep[-1]] + 1e-4:
                keep.append(idx)
        t = t[keep]
        g = g[keep]
        if use_rgb is not None:
            use_rgb = use_rgb[keep]

    # Keep only the most recent contiguous segment (after any stall > 1.5s)
    if len(t) >= 2:
        gaps = np.where(np.diff(t) > 1.5)[0]
        if len(gaps) > 0:
            cut = int(gaps[-1]) + 1
            t = t[cut:]
            g = g[cut:]
            if use_rgb is not None:
                use_rgb = use_rgb[cut:]

    duration = float(t[-1] - t[0]) if len(t) >= 2 else 0.0
    empty_result["buffered_seconds"] = round(duration, 2)
    if len(g) >= 2:
        g_centered = g - np.mean(g)
        g_norm = float(np.max(np.abs(g_centered))) or 1.0
        step = max(1, len(g_centered) // 150)
        empty_result["waveform"] = [round(float(v / g_norm), 4) for v in g_centered[::step]]

    if len(t) < 15 or duration < 1.5:
        empty_result["reason"] = f"{duration:.1f}s / 1.5s min ({len(t)} frames)"
        return empty_result

    fs = (len(t) - 1) / duration
    if fs < 4.0:
        empty_result["reason"] = f"low frame rate ({fs:.1f} Hz)"
        return empty_result

    if float(g.std()) <= 1e-4:
        empty_result["reason"] = "flat ROI intensity"
        return empty_result

    t_uniform = np.linspace(t[0], t[-1], len(t))
    if use_rgb is not None:
        rgb_uniform = np.column_stack([np.interp(t_uniform, t, use_rgb[:, c]) for c in range(3)])
        raw_sig = _pos_signal(rgb_uniform, fs)
    else:
        raw_sig = np.interp(t_uniform, t, g)

    high_cut = min(4.0, 0.45 * fs)
    if high_cut > 0.85 and len(raw_sig) > 24:
        b, a = butter(3, [0.7 / (0.5 * fs), high_cut / (0.5 * fs)], btype="band")
        filtered = filtfilt(b, a, raw_sig)
    else:
        filtered = raw_sig - np.mean(raw_sig)

    freqs, psd = welch(
        filtered,
        fs=fs,
        nperseg=min(256, len(filtered)),
        nfft=max(256, len(filtered)),
        detrend="linear",
    )
    band = (freqs >= 0.7) & (freqs <= min(4.0, 0.48 * fs))
    if not band.any():
        empty_result["reason"] = "no cardiac frequency bins"
        return empty_result

    band_psd = psd[band]
    band_freqs = freqs[band]
    peak_idx = int(np.argmax(band_psd))
    peak_hz = float(band_freqs[peak_idx])
    peak_power = float(band_psd[peak_idx])
    mean_power = float(band_psd.mean()) + 1e-12
    snr = peak_power / mean_power

    peak_band = np.abs(band_freqs - peak_hz) <= 0.15
    coherence = float(np.clip(band_psd[peak_band].sum() / (band_psd.sum() + 1e-12), 0.0, 1.0))

    stable_peak = snr >= 2.2 and duration >= 1.5
    bpm = int(round(peak_hz * 60.0)) if stable_peak else None

    provisional = duration < 8.0
    snr_norm = float(np.clip((snr - 1.5) / 7.5, 0.0, 1.0))
    rppg_auth = round(float(np.clip(0.55 * coherence + 0.45 * snr_norm, 0.0, 1.0)), 3)

    step = max(1, len(filtered) // 150)
    disp = filtered[::step]
    max_abs = float(np.max(np.abs(disp))) or 1.0
    waveform = [round(float(v / max_abs), 4) for v in disp]

    return {
        "bpm": bpm,
        "spectral_peak_hz": round(peak_hz, 3) if stable_peak else None,
        "snr": round(snr, 2),
        "coherence": round(coherence, 3),
        "rppg_authenticity": rppg_auth,
        "provisional": provisional,
        "waveform": waveform,
        "buffered_seconds": round(duration, 2),
        "reason": "ok",
    }
