"""Hugging Face Gradio Space entrypoint routing AgriPest Flask API routes alongside ZeroGPU."""
# Synced automatically from GitHub main via .github/workflows/deploy-hf-space.yml

import os

from a2wsgi import WSGIMiddleware
import gradio as gr

os.environ.setdefault("FLASK_DEBUG", "false")
os.environ.setdefault("SERVE_FRONTEND", "false")

from app import app as flask_app  # noqa: E402

try:
    import spaces

    @spaces.GPU
    def _zerogpu_keepalive():
        return "ok"
except ImportError:
    def _zerogpu_keepalive():
        return "ok"


API_EXACT_PATHS = {
    "/health",
    "/ready",
    "/analyze",
    "/analyze-disease",
    "/predict",
    "/predict-detailed",
    "/predict-gemini",
    "/metadata",
}


class _FlaskApiRouterMiddleware:
    """Route AgriPest Flask API paths to WSGIMiddleware while leaving Gradio UI/ZeroGPU intact."""

    def __init__(self, app, flask_asgi):
        self.app = app
        self.flask_asgi = flask_asgi

    async def __call__(self, scope, receive, send):
        if scope.get("type") == "http":
            path = scope.get("path", "")
            if path in API_EXACT_PATHS or path.startswith("/api/"):
                await self.flask_asgi(scope, receive, send)
                return
        await self.app(scope, receive, send)


_orig_create_app = gr.routes.App.create_app


def _create_app_with_flask(blocks, *args, **kwargs):
    gradio_app = _orig_create_app(blocks, *args, **kwargs)
    gradio_app.add_middleware(_FlaskApiRouterMiddleware, flask_asgi=WSGIMiddleware(flask_app))
    return gradio_app


gr.routes.App.create_app = _create_app_with_flask

with gr.Blocks(title="AgriPest API") as demo:
    gr.Markdown(
        "# AgriPest 10-Class Pest Detection API\n"
        "Flask + EfficientNetB0 + Gemini Vision backend is active.\n\n"
        "- Health check: `/health`\n"
        "- Frontend: https://agripest-ai.vercel.app"
    )
    status_box = gr.Textbox(label="ZeroGPU Runtime", value="Ready")
    probe_btn = gr.Button("Check ZeroGPU")
    probe_btn.click(_zerogpu_keepalive, outputs=status_box)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", ssr_mode=False)
