"""Hugging Face Gradio Space entrypoint serving VeriFace AI FastAPI + React PWA."""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKEND_DIR = ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import gradio as gr
from app import _background_warmup, app as fastapi_app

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

if __name__ == "__main__":
    # Let Gradio/ZeroGPU negotiate its internal port (7860 is held by ZeroGPU's proxy)
    launch_ret = _gr_app.launch(server_name="0.0.0.0", prevent_thread_lock=True)
    candidates = [
        launch_ret[0] if isinstance(launch_ret, tuple) and len(launch_ret) > 0 else None,
        getattr(getattr(getattr(_gr_app, "server", None), "config", None), "app", None),
        getattr(_gr_app, "server_app", None),
        getattr(_gr_app, "app", None),
    ]
    gradio_fastapi = next((c for c in candidates if c is not None and hasattr(c, "router")), None)
    if gradio_fastapi is not None:
        gradio_fastapi.router.routes[0:0] = list(fastapi_app.router.routes)
    threading.Thread(target=_background_warmup, daemon=True).start()
    while True:
        time.sleep(3600)
