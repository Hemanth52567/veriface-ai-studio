---
title: VeriFace AI Verification Studio
emoji: 🛡️
colorFrom: green
colorTo: gray
sdk: gradio
app_file: app.py
startup_duration_timeout: 30m
pinned: false
---

# VeriFace AI | Verification Studio

Full-stack multi-modal deepfake & liveness verification workspace built with **React + Vite (PWA)** and **FastAPI + MediaPipe + Dual-ViT FP32 ONNX + SciPy**.

## Channels & Features

1. **A / Spatial (`backend/forensics/ai_detector.py`, `spatial.py`)** — Full-precision Dual-ViT FP32 ensemble (`Deep-Fake-Detector-v2` 224px + `CommunityForensics-384` 384px, 487 MB) + Laplacian edge variance, 8×8 JPEG blockiness, median-filter noise residual mismatch, jawline seam ratio, and 2D FFT spectral periodicity.
2. **B / Hemodynamics (`backend/forensics/rppg.py`)** — Dynamic MediaPipe FaceLandmarker forehead & cheek ROI tracking, Plane-Orthogonal-to-Skin (POS) projection, bandpass filtering (`0.7–4.0 Hz`), and Welch PSD cardiac-band estimation.
3. **C / Ocular (`backend/forensics/ocular.py`)** — Refined iris specular highlight IoU, reflection angular divergence, gaze jitter, plus Eye Aspect Ratio (EAR) blink & head-yaw Active Liveness verification.
4. **Two-Pass Adaptive Fusion (`backend/forensics/fusion.py`)** — Compression-aware weighting with temporal AI smoothing, AI/multi-modal consistency reconciliation, actionable Manual Review checklists, and JSON Forensic Report export.
5. **Multi-Camera Switcher & Batch Video Timeline Scanner** — Switch between connected/virtual cameras on the fly, or scan multiple evenly spaced frames across uploaded videos.
6. **100% Offline PWA** — FastAPI serves the built React PWA bundle (`frontend/dist`) and local ONNX models with zero internet dependency (`VeriFace-Offline.bat`).

## Local Setup

```powershell
# 1. Backend
cd backend
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe download_models.py
.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000

# 2. Frontend (dev)
cd frontend
npm install
npm run dev
```

Or run `VeriFace-Offline.bat` to launch the production PWA + API on `http://127.0.0.1:8000`.

## Cloud Auto-Sleep & Auto-Wake (Hugging Face Spaces + GitHub Pages)
- **Hugging Face Space**: [Stopcheese/veriface-ai-studio](https://huggingface.co/spaces/Stopcheese/veriface-ai-studio) (`https://stopcheese-veriface-ai-studio.hf.space`). Set **Sleep time** to `30 minutes` (`1800s`) in Space **Settings → Sleep time**. When a visitor opens the Space URL (or the GitHub Pages auto-waker at `https://hemanth52567.github.io/veriface-ai-studio/`), Hugging Face automatically wakes the container without manual developer intervention, and the backend warms up models in the background so port `7860` passes health checks immediately.
