"""Automated backend test suite for AgriPest Flask API."""

import base64
import io
import os
import sys
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image
import pytest

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from app import create_app  # noqa: E402
from insect_metadata import CLASS_NAMES  # noqa: E402


def _make_image_bytes(fmt: str = "PNG", size=(64, 64), color=(34, 139, 34)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format=fmt)
    return buf.getvalue()


def _make_base64_image(fmt: str = "JPEG") -> str:
    return "data:image/jpeg;base64," + base64.b64encode(_make_image_bytes(fmt=fmt)).decode("ascii")


def _make_mock_model(output_probs: np.ndarray, is_binary: bool = False):
    model = MagicMock()
    model.input_shape = (None, 224, 224, 3)
    model.output_shape = (None, 1 if is_binary else len(CLASS_NAMES))

    rescaling_layer = MagicMock()
    type(rescaling_layer).__name__ = "Rescaling"
    last_layer = MagicMock()
    last_layer.name = "dense_out"
    last_layer.get_config.return_value = {"activation": "sigmoid" if is_binary else "softmax"}
    model.layers = [rescaling_layer, last_layer]
    model.predict.return_value = output_probs
    return model


def test_health_and_ready_no_model(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    app = create_app({"TESTING": True, "SKIP_MODEL_LOAD": True})
    client = app.test_client()

    res = client.get("/health")
    assert res.status_code == 200
    data = res.get_json()
    assert data["model_loaded"] is False
    assert data["multiclass_ready"] is False
    assert data["gemini_configured"] is False
    assert len(data["supported_classes"]) == 10

    ready_res = client.get("/ready")
    assert ready_res.status_code == 503
    assert ready_res.get_json()["ready"] is False


def test_predict_model_unavailable():
    app = create_app({"TESTING": True, "SKIP_MODEL_LOAD": True})
    client = app.test_client()
    res = client.post("/predict", json={"image": _make_base64_image()})
    assert res.status_code == 503
    assert res.get_json()["error"] == "Model unavailable"


def test_binary_model_capability_mismatch_rejected():
    binary_model = _make_mock_model(np.array([[0.88]], dtype="float32"), is_binary=True)
    app = create_app({"TESTING": True, "PRELOADED_MODEL": binary_model})
    client = app.test_client()

    health = client.get("/health").get_json()
    assert health["model_loaded"] is True
    assert health["multiclass_ready"] is False
    assert health["model_capabilities"]["is_binary_model"] is True

    res = client.post("/predict-detailed", json={"image": _make_base64_image()})
    assert res.status_code == 422
    assert res.get_json()["error"] == "Model capability mismatch"


def test_valid_multiclass_upload_and_schema():
    probs = np.array([[0.01, 0.85, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.01, 0.01]], dtype="float32")
    mc_model = _make_mock_model(probs, is_binary=False)
    app = create_app({"TESTING": True, "PRELOADED_MODEL": mc_model})
    client = app.test_client()

    # Multipart upload
    res = client.post(
        "/predict",
        data={"image": (io.BytesIO(_make_image_bytes("PNG")), "test.png")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    body = res.get_json()
    assert body["success"] is True
    assert body["prediction"]["name"] == "Ladybug"
    assert len(body["prediction"]["top_predictions"]) == 3
    assert body["prediction"]["is_uncertain"] is False

    # Base64 detailed upload with crop context
    res2 = client.post(
        "/predict-detailed",
        json={"image": _make_base64_image(), "lang": "hi", "crop": "Wheat", "plant_part": "Leaves"},
    )
    assert res2.status_code == 200
    body2 = res2.get_json()
    assert body2["class_key"] == "Ladybug"
    assert "translations" in body2
    assert "en" in body2["translations"] and "hi" in body2["translations"]
    assert "Wheat" in body2["translations"]["en"]["recommendation"]


def test_uncertain_low_confidence_flagged():
    probs = np.full((1, 10), 0.10, dtype="float32")
    mc_model = _make_mock_model(probs, is_binary=False)
    app = create_app({"TESTING": True, "PRELOADED_MODEL": mc_model})
    client = app.test_client()

    res = client.post("/predict-detailed", json={"image": _make_base64_image()})
    assert res.status_code == 200
    data = res.get_json()
    assert data["is_uncertain"] is True
    assert data["is_insect"] is False


def test_non_finite_confidence_rejected():
    probs = np.array([[np.nan, 0.5, 0.1, 0.1, 0.1, 0.05, 0.05, 0.05, 0.025, 0.025]], dtype="float32")
    mc_model = _make_mock_model(probs, is_binary=False)
    app = create_app({"TESTING": True, "PRELOADED_MODEL": mc_model})
    client = app.test_client()

    res = client.post("/predict", json={"image": _make_base64_image()})
    assert res.status_code == 500


@pytest.mark.parametrize(
    "payload,expected_status",
    [
        ({}, 400),
        ({"image": ""}, 400),
        ({"image": "not-valid-base64!!!"}, 400),
        ({"image": "data:text/plain;base64,SGVsbG8="}, 415),
        ({"image": "data:image/png;base64," + base64.b64encode(b"not-an-image").decode("ascii")}, 400),
    ],
)
def test_invalid_inputs(payload, expected_status):
    app = create_app({"TESTING": True, "SKIP_MODEL_LOAD": True})
    client = app.test_client()
    res = client.post("/predict", json=payload)
    assert res.status_code == expected_status


def test_unsupported_tiff_format_rejected():
    tiff_bytes = _make_image_bytes(fmt="TIFF")
    app = create_app({"TESTING": True, "SKIP_MODEL_LOAD": True})
    client = app.test_client()
    res = client.post(
        "/predict",
        data={"image": (io.BytesIO(tiff_bytes), "test.tiff")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 415


def test_oversized_upload_returns_413():
    app = create_app({"TESTING": True, "SKIP_MODEL_LOAD": True, "MAX_CONTENT_LENGTH": 100})
    client = app.test_client()
    res = client.post("/predict", json={"image": _make_base64_image()})
    assert res.status_code == 413


def test_gemini_proxy_failure_and_success(monkeypatch):
    app = create_app({"TESTING": True, "SKIP_MODEL_LOAD": True})
    client = app.test_client()

    # Missing key -> 503
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    res_missing = client.post("/predict-gemini", json={"image": _make_base64_image()})
    assert res_missing.status_code == 503

    # Mocked Gemini success -> 200
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    mock_resp = MagicMock()
    mock_resp.ok = True
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": '{"is_insect": true, "name": "Aphid", "scientific": "Aphidoidea", "family": "Aphididae", "habitat": "Leaves", "harmful": "Yes - Harmful", "recommendation": "Use neem oil", "prevention": "Inspect seedlings", "description": "Sap-sucking pest"}'
                        }
                    ]
                }
            }
        ]
    }
    with patch("gemini_service.requests.post", return_value=mock_resp):
        res_ok = client.post("/predict-gemini", json={"image": _make_base64_image()})
        assert res_ok.status_code == 200
        assert res_ok.get_json()["name"] == "Aphid"

    # Mocked Gemini rate limit -> 429
    mock_429 = MagicMock()
    mock_429.ok = False
    mock_429.status_code = 429
    with patch("gemini_service.requests.post", return_value=mock_429):
        res_429 = client.post("/predict-gemini", json={"image": _make_base64_image()})
        assert res_429.status_code == 429
