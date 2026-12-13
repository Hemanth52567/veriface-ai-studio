"""Adaptive multi-modal forensic evidence fusion with two-pass AI consistency."""

from __future__ import annotations


def fuse_evidence(
    face_detected: bool,
    spatial: dict | None,
    rppg: dict | None,
    ocular: dict | None,
    ai_history: list[float] | None = None,
) -> dict:
    """Combine AI spatial ViT, hemodynamic rPPG, and ocular evidence into a consistent decision."""
    supporting: list[str] = []
    missing: list[str] = []
    review_actions: list[str] = []

    if not face_detected:
        return {
            "verdict": "No face detected",
            "label": "Awaiting subject",
            "fusion_score": None,
            "smoothed_ai_real": None,
            "telemetry_band": "insufficient",
            "confidence": "insufficient",
            "trained_weights": bool(spatial and spatial.get("trained_weights")),
            "weights": {"spatial": 0.0, "rppg": 0.0, "ocular": 0.0},
            "supporting_signals": [],
            "missing_signals": ["Face landmarks", "AI face crop", "rPPG pulse buffer", "Corneal highlights"],
            "review_actions": ["Center a single face in even lighting within the capture frame."],
            "detail": "No face detected. A blank frame or missing face is never treated as a deepfake.",
        }

    trained_weights = bool(spatial and spatial.get("trained_weights"))
    compression = spatial.get("compression_tier", "RAW / c23") if spatial else "RAW / c23"

    if trained_weights:
        base_weights = (
            {"spatial": 0.44, "rppg": 0.28, "ocular": 0.28}
            if compression == "c40"
            else {"spatial": 0.56, "rppg": 0.22, "ocular": 0.22}
        )
    else:
        base_weights = (
            {"spatial": 0.22, "rppg": 0.40, "ocular": 0.38}
            if compression == "c40"
            else {"spatial": 0.33, "rppg": 0.34, "ocular": 0.33}
        )

    # Smooth AI real probability over recent frames to prevent single-frame flicker
    smoothed_ai_real = None
    if trained_weights and spatial and spatial.get("ai_real_prob") is not None:
        current_ai_real = float(spatial["ai_real_prob"])
        if ai_history and len(ai_history) > 0:
            vals = [float(v) for v in ai_history[-11:]] + [current_ai_real]
            smoothed_ai_real = sum(vals) / len(vals)
        else:
            smoothed_ai_real = current_ai_real

    scores: dict[str, float] = {}
    if spatial and spatial.get("spatial_authenticity") is not None:
        if smoothed_ai_real is not None:
            heuristic_auth = 1.0 - float(spatial.get("heuristic_artifact", 1.0 - spatial["spatial_authenticity"]))
            scores["spatial"] = 0.85 * smoothed_ai_real + 0.15 * heuristic_auth
            supporting.append(f"ViT AI ({smoothed_ai_real * 100:.0f}% real · {compression})")
        else:
            scores["spatial"] = float(spatial["spatial_authenticity"])
            supporting.append(f"Spatial texture ({compression}, artifact {spatial['artifact_score']:.2f})")
    else:
        missing.append("Spatial face analysis")

    if rppg and rppg.get("rppg_authenticity") is not None:
        scores["rppg"] = float(rppg["rppg_authenticity"])
        bpm_txt = f"{rppg['bpm']} BPM" if rppg.get("bpm") else "no stable peak"
        prov_txt = ", provisional" if rppg.get("provisional") else ""
        supporting.append(f"Hemodynamics ({bpm_txt}, coh {rppg['coherence']:.2f}{prov_txt})")
    else:
        reason = rppg.get("reason") if rppg else None
        buf = rppg.get("buffered_seconds", 0.0) if rppg else 0.0
        missing.append(f"Hemodynamics ({reason or f'{buf:.1f}s / 1.5s min'})")

    if ocular and ocular.get("ocular_authenticity") is not None:
        scores["ocular"] = float(ocular["ocular_authenticity"])
        supporting.append(
            f"Ocular highlights (IoU {ocular['eye_iou']:.2f}, div {ocular['divergence_deg']:.1f}°)"
        )
    else:
        missing.append("Paired corneal eye highlights")

    active_weight_sum = sum(base_weights[k] for k in scores)
    if active_weight_sum <= 0:
        return {
            "verdict": "Collecting evidence",
            "label": "Awaiting telemetry",
            "fusion_score": None,
            "smoothed_ai_real": None,
            "telemetry_band": "insufficient",
            "confidence": "insufficient",
            "trained_weights": trained_weights,
            "weights": {"spatial": 0.0, "rppg": 0.0, "ocular": 0.0},
            "supporting_signals": supporting,
            "missing_signals": missing,
            "review_actions": ["Hold steady for 1.5–4 seconds so rPPG can accumulate samples."],
            "detail": "Hold steady for at least 1.5 seconds to accumulate cardiac-band rPPG samples.",
        }

    norm_weights = {k: round(base_weights[k] / active_weight_sum, 3) if k in scores else 0.0 for k in base_weights}
    fusion_score = sum(scores[k] * (base_weights[k] / active_weight_sum) for k in scores)

    # Pass 2: Two-pass consistency reconciliation between AI and secondary channels
    discrepancy_note = ""
    if smoothed_ai_real is not None:
        ai_pct = int(round(smoothed_ai_real * 100))
        if smoothed_ai_real <= 0.35:
            # Strong AI deepfake signal
            strong_bio = scores.get("rppg", 0.0) > 0.80 and scores.get("ocular", 0.0) > 0.80
            if strong_bio:
                fusion_score = max(0.45, min(0.58, fusion_score))
                discrepancy_note = (
                    f"ViT AI flagged synthetic patterns ({ai_pct}% real), while physiological/ocular "
                    "signals appeared consistent — inspect heatmaps and run a multi-frame scan."
                )
            else:
                fusion_score = min(fusion_score, 0.36)
        elif smoothed_ai_real >= 0.65:
            # AI indicates authentic face — NEVER emit "Flagged: likely deepfake"
            if fusion_score < 0.46:
                fusion_score = max(fusion_score, 0.50)
                discrepancy_note = (
                    f"ViT AI indicates {ai_pct}% real, but weak secondary channels "
                    "(low rPPG coherence or uneven eye reflections) lowered confidence."
                )
            elif smoothed_ai_real >= 0.72:
                bio_anomalous = (
                    ("rppg" in scores and scores["rppg"] < 0.20)
                    and ("ocular" in scores and scores["ocular"] < 0.20)
                )
                if not bio_anomalous:
                    fusion_score = max(fusion_score, 0.70)

    fusion_score = round(float(max(0.0, min(1.0, fusion_score))), 3)
    telemetry_band = "consistent" if fusion_score >= 0.68 else "anomalous" if fusion_score < 0.42 else "mixed"

    if trained_weights:
        confidence = "full" if len(scores) == 3 else "partial"
        if fusion_score >= 0.68:
            verdict = "Verified: likely authentic"
        elif fusion_score < 0.42:
            verdict = "Flagged: likely deepfake"
        else:
            verdict = "Borderline: manual review"
            review_actions = [
                "Inspect Blend salience & Noise residual heatmaps in Panel A for jawline/blending seams.",
                "For live camera: hold steady 8s in even front lighting and complete the Active Liveness check.",
                "For uploaded video: run 'Scan full video' to evaluate multiple timestamps across the clip.",
                "Export the Forensic Report (JSON) below if escalating to human review.",
            ]
        label = f"AI + Multi-Modal Fusion {fusion_score:.3f}"
        detail = discrepancy_note or (
            f"Dual-ViT FP32 ensemble + {len(scores)}/3 channels ({compression} weighting). "
            + (f"Still awaiting: {', '.join(missing)}." if missing else "All three forensic channels active.")
        )
    else:
        confidence = "full" if len(scores) == 3 else "partial"
        verdict = f"Telemetry index {fusion_score:.3f} ({telemetry_band} · heuristic only)"
        label = f"Research telemetry · heuristic {fusion_score:.3f}"
        detail = (
            f"Uncalibrated heuristic summary across {len(scores)}/3 channels ({compression} weighting). "
            + (f"Missing: {', '.join(missing)}." if missing else "All three measurement channels active.")
        )

    return {
        "verdict": verdict,
        "label": label,
        "fusion_score": fusion_score,
        "smoothed_ai_real": round(smoothed_ai_real, 4) if smoothed_ai_real is not None else None,
        "telemetry_band": telemetry_band,
        "confidence": confidence,
        "trained_weights": trained_weights,
        "weights": norm_weights,
        "supporting_signals": supporting,
        "missing_signals": missing,
        "review_actions": review_actions,
        "detail": detail,
    }
