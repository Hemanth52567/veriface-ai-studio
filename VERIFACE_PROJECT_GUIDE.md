# VeriFace AI: Deepfake Face Verification and Detection System

Project: Major project. Project contact supplied in the specification:
hemanthkumar52567@gmail.com. Remove the contact before public distribution if desired.

## 1. Purpose and evidence boundary

VeriFace is a research dashboard for inspecting spatial, physiological and ocular
signals in face video. It is not biometric identity matching: there is no enrolled
identity, gallery or identity comparison. It is not a medical heart-rate monitor,
a validated liveness detector or an access-control system.

The four sample scenarios have scripted inputs and computed fusion scores.
Local capture displays pixel measurements and uncalibrated heuristic telemetry.
Live mode does not authenticate or block a person; a missing pulse, a blurred
face or poor eye visibility is missing evidence, not evidence of a deepfake.

## 2. Original brief and project history

Visual brief: dark Aurora Glassmorphism, luminous borders, responsive studio,
benchmark explorer and Python blueprint. Original semantic colours: authentic
#10B981, intrusion #EF4444, warning #F59E0B.

## 3. Inventory and operating modes

- `frontend/`: React 18 + Vite verification studio (`Studio`, `Benchmarks`, `Guide & References`, `Source & API`).
- `backend/app.py`: `GET /health` and `POST /analyze` local forensic analysis service.
- `backend/forensics/`: modular spatial, hemodynamic (rPPG), ocular, and adaptive fusion pipelines.
- `backend/tests/test_forensics.py`: deterministic signal, ocular mask, fusion, and API tests.
- `data/project.json`: canonical scenario inputs, weights, ablation stages, and benchmark targets.
- `VERIFACE_PROJECT_GUIDE.md`: complete project handover and research references.

## 4. Stream A: spatial and temporal evidence

Brief: spatial-temporal texture/blending artifact inspection (`RAW/c23` vs heavy `c40`),
and toggles for Blend salience, Frequency pattern, and Noise residual inspection.
The local backend computes Laplacian variance, 8×8 JPEG blockiness, median-filter
noise residual mismatch, boundary seam gradient ratios, and 2D FFT spectral periodicity.
Sharpness alone is not an authenticity probability; a trained Xception/CNN checkpoint
and genuine Grad-CAM activations remain future work when licensed datasets are available.

## 5. Stream B: hemodynamics

Forehead and left/right cheek RGB traces, `0.7–4.0 Hz` cardiac band (42–240 BPM),
Plane-Orthogonal-to-Skin (POS) projection, bandpass filtering, and Welch PSD spectral peak.
Camera motion, display flicker, illumination, irregular samples and compression can
create peaks. Wait for at least 8 usable seconds. The app withholds the BPM estimate if
the spectral peak is weak; a strong peak alone does not prove authenticity.

## 6. Stream C: ocular geometry

MediaPipe FaceLandmarker refined-iris landmarks (`468`, `473`), corneal specular highlight
segmentation with contrast and area gates, mirrored centroid-aligned mask IoU, reflection
angular divergence, and iris gaze-jitter tracking. Flat, saturated, clipped, or unusable
patches return `None` rather than producing a positive verdict.

Calibration proposal: use two distinct genuine recordings from the deployment camera (~30s each).
Fit a candidate lower-tail IoU threshold only on the first; inspect coverage and fraction below
threshold on the second. The earlier 0.52 default and 15° angle are uncalibrated references.

## 7. Scenario fusion and interpretation

`Score = wA*A + wB*B + wC*C`. Ordinary weights: `0.33 / 0.34 / 0.33`.
Heavy c40: `0.22 / 0.40 / 0.38`.
`Score >= 0.70`: `VERIFIED: AUTHENTIC`. `Score < 0.40`: `BLOCKED: DEEPFAKE INTRUSION`.
Otherwise: `BORDERLINE / MANUAL REVIEW`. These verdicts apply to the scripted scenarios;
live mode reports uncalibrated telemetry and missing-signal indicators without issuing an
access-control decision.

## 8. Benchmarks, ablation, costs and claims

Dataset order: `FF++ RAW/c23`, `FF++ c40`, `Celeb-DF`, `DFDC`, `WildDeepfake`.
VeriFace target F1: `0.982, 0.948, 0.955, 0.939, 0.932` (mean `0.9512`).
Illustrative spatial baseline: `0.912, 0.642, 0.731, 0.705, 0.688`.
Illustrative rPPG baseline: `0.804, 0.780, 0.772, 0.746, 0.759`.
Projected c40 ablation: spatial `0.642`; +rPPG `0.815` (+0.173); +corneal `0.891` (+0.076);
+micro-saccades/full `0.948` (+0.057).
Hardware goals: ~34 FPS and <120 ms end-to-end on RTX 3060 (not runtime measurements).

## 9. Research references

1. **Rössler et al.** *FaceForensics++: Learning to Detect Manipulated Facial Images.* https://arxiv.org/abs/1901.08971
2. **Li et al.** *Celeb-DF: A Large-scale Challenging Dataset for DeepFake Forensics.* https://arxiv.org/abs/1909.12962
3. **Dolhansky et al.** *The DeepFake Detection Challenge (DFDC) Dataset.* https://arxiv.org/abs/2006.07397
4. **Zi et al.** *WildDeepfake: A Challenging Real-World Dataset for Deepfake Detection.* https://arxiv.org/abs/2101.01456
5. **Hernandez-Ortega et al.** *DeepFakesON-Phys: DeepFakes Detection based on Heart Rate Estimation.* https://arxiv.org/abs/2010.00400
6. **Ciftci, Demir and Yin.** *FakeCatcher: Detection of Synthetic Portrait Videos using Biological Signals.* https://arxiv.org/abs/1901.02212
7. **Hu, Li and Lyu.** *Exposing GAN-generated Faces Using Inconsistent Corneal Specular Highlights.* https://arxiv.org/abs/2009.11924

## 10. Privacy, consent and deployment

Get informed permission before recording or analyzing anyone. Local preview does not
upload samples. Live analysis sends resized frames and buffered ROI traces strictly to
the localhost FastAPI service (`127.0.0.1:8000`); no server code writes images to disk.
Resetting or switching tabs releases the camera and video URL. Bind to loopback; do not
publicly expose this research endpoint without authentication and transport security.

## 11. Verification and remaining engineering work

- Verify the four scripted scenarios, reset camera release, blank-wall handling, and backend failure recovery.
- Future work: request licensed dataset access, train Stream A Xception/spatial-temporal weights with strict source-group splits, train Stream B CAN on synchronized temporal inputs, calibrate thresholds on validation splits, and profile p50/p95 latency on target GPU hardware.
