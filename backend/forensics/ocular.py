"""Ocular corneal reflection consistency and gaze-jitter forensic analysis."""

from __future__ import annotations

import math
import numpy as np


def _eye_highlight_patch(gray: np.ndarray, cx: int, cy: int, radius: int) -> tuple[np.ndarray | None, tuple[float, float] | None]:
    """Extract specular highlight coordinates inside an iris patch and mean offset vector."""
    h, w = gray.shape
    r = max(8, min(18, radius))
    if cx < r or cy < r or cx + r >= w or cy + r >= h:
        return None, None

    patch = gray[cy - r : cy + r, cx - r : cx + r]
    med = float(np.median(patch))
    peak = int(patch.max())
    if peak - med < 20:
        return None, None

    thresh = max(med + 15.0, math.ceil(0.82 * peak))
    yy, xx = np.where(patch >= thresh)
    if not (2 <= len(xx) <= 0.30 * patch.size):
        return None, None

    pts = np.stack([xx, yy], axis=1)
    offset = (float(xx.mean() - r), float(yy.mean() - r))
    return pts, offset


def _angle_diff_deg(v1: tuple[float, float], v2: tuple[float, float]) -> float:
    """Smallest angular difference in degrees between two 2D reflection offset vectors."""
    n1 = math.hypot(v1[0], v1[1])
    n2 = math.hypot(v2[0], v2[1])
    if n1 < 0.35 or n2 < 0.35:
        return 0.0
    cos_a = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
    return math.degrees(math.acos(cos_a))


def analyze_ocular(
    gray: np.ndarray,
    landmarks,
    iris_history: list[list[float]] | None = None,
) -> dict:
    """Measure bilateral corneal highlight IoU, reflection divergence, and gaze jitter."""
    h, w = gray.shape
    l_lm = landmarks[468]
    r_lm = landmarks[473]

    # Estimate iris radius from refined iris rim landmarks when available
    if len(landmarks) >= 478:
        l_rad = int(max(8, abs(landmarks[469].x - landmarks[471].x) * w * 0.7))
        r_rad = int(max(8, abs(landmarks[474].x - landmarks[476].x) * w * 0.7))
        radius = max(l_rad, r_rad)
    else:
        radius = 8

    lx, ly = int(l_lm.x * w), int(l_lm.y * h)
    rx, ry = int(r_lm.x * w), int(r_lm.y * h)

    a, off_a = _eye_highlight_patch(gray, lx, ly, radius)
    b, off_b = _eye_highlight_patch(gray, rx, ry, radius)

    eye_iou = None
    divergence_deg = None

    if a is not None and b is not None and off_a is not None and off_b is not None:
        patch_w = max(8, min(18, radius)) * 2
        b_aligned = b.copy()
        b_aligned[:, 0] = (patch_w - 1) - b_aligned[:, 0]
        shift = np.floor(a.mean(axis=0) - b_aligned.mean(axis=0) + 0.5).astype(int)
        b_aligned += shift

        set_a = set(map(tuple, a))
        set_b = set(map(tuple, b_aligned))
        union = len(set_a | set_b)
        if union > 0:
            eye_iou = round(len(set_a & set_b) / union, 3)

        # Mirror right horizontal offset only for shape, keep world vector for light-source consistency
        divergence_deg = round(_angle_diff_deg(off_a, off_b), 1)

    # Normalized iris position within eye corners for gaze-jitter tracking
    l_eye_w = max(1e-4, abs(landmarks[133].x - landmarks[33].x))
    r_eye_w = max(1e-4, abs(landmarks[263].x - landmarks[362].x))
    l_rel_x = (l_lm.x - landmarks[33].x) / l_eye_w
    r_rel_x = (r_lm.x - landmarks[362].x) / r_eye_w
    current_iris = [round(float(l_rel_x), 4), round(float(r_rel_x), 4)]

    # Eye Aspect Ratio (EAR) for blink detection & head yaw for active liveness
    def _ear(p1: int, p2: int, p3: int, p4: int, p5: int, p6: int) -> float:
        v1 = math.hypot(landmarks[p2].x - landmarks[p6].x, landmarks[p2].y - landmarks[p6].y)
        v2 = math.hypot(landmarks[p3].x - landmarks[p5].x, landmarks[p3].y - landmarks[p5].y)
        horiz = max(1e-4, math.hypot(landmarks[p1].x - landmarks[p4].x, landmarks[p1].y - landmarks[p4].y))
        return (v1 + v2) / (2.0 * horiz)

    ear_avg = round(0.5 * (_ear(33, 160, 158, 133, 153, 144) + _ear(362, 385, 387, 263, 373, 380)), 3)
    face_span_x = max(1e-4, landmarks[454].x - landmarks[234].x)
    head_yaw = round(float((landmarks[1].x - landmarks[234].x) / face_span_x - 0.5), 3)

    gaze_jitter = None
    if iris_history and len(iris_history) >= 5:
        hist = np.asarray(iris_history + [current_iris], dtype=np.float64)
        # Difference between left and right normalized iris motion jitter
        diff_series = hist[:, 0] - hist[:, 1]
        gaze_jitter = round(float(np.std(np.diff(diff_series)) * 100.0), 3)

    ocular_authenticity = None
    if eye_iou is not None and divergence_deg is not None:
        div_score = max(0.0, 1.0 - max(0.0, divergence_deg - 10.0) / 35.0)
        iou_score = min(1.0, eye_iou / 0.65)
        jitter_penalty = 0.0
        if gaze_jitter is not None and gaze_jitter > 1.8:
            jitter_penalty = min(0.35, (gaze_jitter - 1.8) * 0.12)
        ocular_authenticity = round(max(0.0, min(1.0, 0.55 * div_score + 0.45 * iou_score - jitter_penalty)), 3)

    return {
        "eye_iou": eye_iou,
        "divergence_deg": divergence_deg,
        "gaze_jitter": gaze_jitter,
        "ocular_authenticity": ocular_authenticity,
        "ear": ear_avg,
        "head_yaw": head_yaw,
        "current_iris": current_iris,
        "overlays": {
            "left_iris": [round(float(l_lm.x), 4), round(float(l_lm.y), 4)],
            "right_iris": [round(float(r_lm.x), 4), round(float(r_lm.y), 4)],
            "left_highlight_offset": [round(off_a[0] / w, 4), round(off_a[1] / h, 4)] if off_a else None,
            "right_highlight_offset": [round(off_b[0] / w, 4), round(off_b[1] / h, 4)] if off_b else None,
        },
    }
