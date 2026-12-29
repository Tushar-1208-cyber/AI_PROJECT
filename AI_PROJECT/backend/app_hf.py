"""Hugging Face Gradio Space entrypoint mounting the AgriPest Flask app at root."""

import os

from a2wsgi import WSGIMiddleware
from fastapi import FastAPI
import gradio as gr
import uvicorn

os.environ.setdefault("FLASK_DEBUG", "false")
os.environ.setdefault("SERVE_FRONTEND", "true")

from app import app as flask_app  # noqa: E402

try:
    import spaces

    @spaces.GPU
    def _zerogpu_keepalive():
        return "ok"
except ImportError:
    pass

fastapi_app = FastAPI(title="AgriPest API")

with gr.Blocks(title="AgriPest API Status") as demo:
    gr.Markdown(
        "# AgriPest 10-Class Pest Detection API\n"
        "Flask + EfficientNetB0 + Gemini Vision backend is running. "
        "Check `/health` for model and database readiness."
    )
    status_box = gr.Textbox(label="Runtime Status", value="Ready")
    probe_btn = gr.Button("Verify ZeroGPU Runtime")
    if "_zerogpu_keepalive" in globals():
        probe_btn.click(_zerogpu_keepalive, outputs=status_box)

gr.mount_gradio_app(fastapi_app, demo, path="/ui")
fastapi_app.mount("/", WSGIMiddleware(flask_app))

app = fastapi_app

if __name__ == "__main__":
    import socket

    port = int(os.environ.get("GRADIO_SERVER_PORT") or os.environ.get("PORT") or "7860")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        if sock.connect_ex(("127.0.0.1", port)) == 0:
            print(f"WARNING: port {port} already bound; checking fallback 7861", flush=True)
            port = 7861
    print(f"Starting AgriPest HF Space on port={port} (GRADIO_SERVER_PORT={os.environ.get('GRADIO_SERVER_PORT')}, PORT={os.environ.get('PORT')})", flush=True)
    uvicorn.run(fastapi_app, host="0.0.0.0", port=port)
