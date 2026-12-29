"""Hugging Face Gradio Space entrypoint mounting the AgriPest Flask app at root."""

import os

from a2wsgi import WSGIMiddleware
from fastapi import FastAPI
import gradio as gr
import uvicorn

os.environ.setdefault("FLASK_DEBUG", "false")
os.environ.setdefault("SERVE_FRONTEND", "true")

from app import app as flask_app  # noqa: E402

fastapi_app = FastAPI(title="AgriPest API")

with gr.Blocks(title="AgriPest API Status") as demo:
    gr.Markdown(
        "# AgriPest 10-Class Pest Detection API\n"
        "Flask + EfficientNetB0 + Gemini Vision backend is running. "
        "Check `/health` for model and database readiness."
    )

gr.mount_gradio_app(fastapi_app, demo, path="/ui")
fastapi_app.mount("/", WSGIMiddleware(flask_app))

if __name__ == "__main__":
    port = int(os.environ.get("PORT", os.environ.get("GRADIO_SERVER_PORT", "7860")))
    uvicorn.run(fastapi_app, host="0.0.0.0", port=port)
