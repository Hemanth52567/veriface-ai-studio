"""Download MediaPipe FaceLandmarker and Dual-ViT FP32 ONNX models if not present."""

from __future__ import annotations

from pathlib import Path
import httpx

MODELS_DIR = Path(__file__).resolve().parent / "models"
ASSETS = {
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "deepfake_vit_fp32.onnx": "https://huggingface.co/onnx-community/Deep-Fake-Detector-v2-Model-ONNX/resolve/main/onnx/model.onnx",
    "community_forensics_384_fp32.onnx": "https://huggingface.co/onnx-community/CommunityForensics-DeepfakeDet-ViT-ONNX/resolve/main/onnx/model.onnx",
}


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for filename, url in ASSETS.items():
        dest = MODELS_DIR / filename
        if dest.is_file() and dest.stat().st_size > 1000:
            print(f"[skip] {filename} already exists ({dest.stat().st_size} bytes)")
            continue
        print(f"[download] {filename} ...")
        with httpx.stream("GET", url, follow_redirects=True, timeout=300) as resp:
            resp.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                    f.write(chunk)
        print(f"[ok] {filename} ({dest.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
