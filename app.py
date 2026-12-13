"""Hugging Face Gradio Space entrypoint serving VeriFace AI FastAPI + React PWA."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKEND_DIR = ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import gradio as gr
import uvicorn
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


class _VeriFaceASGIMiddleware:
    """Route all VeriFace PWA & /api traffic to FastAPI, leaving /gradio to Gradio."""

    def __init__(self, app):
        self.gradio_app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            path = scope.get("path", "/")
            if not (path.startswith("/gradio") or path.startswith("/queue")):
                await fastapi_app(scope, receive, send)
                return
        await self.gradio_app(scope, receive, send)


_orig_config_init = uvicorn.Config.__init__


def _patched_config_init(self, app, *args, **kwargs):
    if app is not fastapi_app and not isinstance(app, _VeriFaceASGIMiddleware):
        app = _VeriFaceASGIMiddleware(app)
    return _orig_config_init(self, app, *args, **kwargs)


uvicorn.Config.__init__ = _patched_config_init

if __name__ == "__main__":
    threading.Thread(target=_background_warmup, daemon=True).start()
    _gr_app.launch(server_name="0.0.0.0", prevent_thread_lock=True)
    while True:
        time.sleep(3600)
