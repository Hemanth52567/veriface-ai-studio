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

try:
    import spaces

    @spaces.GPU
    def _zerogpu_probe() -> str:
        return "VeriFace AI Ready"
except ImportError:
    def _zerogpu_probe() -> str:
        return "VeriFace AI Ready"

with gr.Blocks(title="VeriFace AI") as _gr_app:
    gr.Markdown("# VeriFace AI Verification Studio\nMain studio is served at `/`.")
    _probe_btn = gr.Button("Status", visible=False)
    _probe_out = gr.Textbox(visible=False)
    _probe_btn.click(fn=_zerogpu_probe, outputs=_probe_out)

app = gr.mount_gradio_app(fastapi_app, _gr_app, path="/gradio")

if __name__ == "__main__":
    port = int(os.environ.get("GRADIO_SERVER_PORT") or os.environ.get("PORT") or "7860")
    print(f"[startup] GRADIO_SERVER_PORT={os.environ.get('GRADIO_SERVER_PORT')} PORT={os.environ.get('PORT')} -> binding {port}", flush=True)
    uvicorn.run(app, host="0.0.0.0", port=port)
