"""Hugging Face Gradio Space entrypoint serving VeriFace AI FastAPI + React PWA."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKEND_DIR = ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import gradio as gr
import uvicorn
from app import app as fastapi_app

with gr.Blocks(title="VeriFace AI") as _gr_app:
    gr.Markdown("# VeriFace AI Verification Studio\nMain studio is served at `/`.")

app = gr.mount_gradio_app(fastapi_app, _gr_app, path="/gradio")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "7860"))
    uvicorn.run(app, host="0.0.0.0", port=port)
