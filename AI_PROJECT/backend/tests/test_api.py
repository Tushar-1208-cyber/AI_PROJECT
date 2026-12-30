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
    # MODEL_CLASS_NAMES is alphabetical: index 7 is Ladybug
    probs = np.array([[0.01, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.85, 0.01, 0.01]], dtype="float32")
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
        data_ok = res_ok.get_json()
        assert data_ok["name"] == "Aphid"
        assert "translations" in data_ok
        assert data_ok["translations"]["en"]["scientific"] == "Aphidoidea"
        assert data_ok["translations"]["hi"]["scientific"] == "Aphidoidea"

    # Mocked bilingual Gemini response keeps Latin scientific name in both languages
    mock_bilingual = MagicMock()
    mock_bilingual.ok = True
    mock_bilingual.status_code = 200
    mock_bilingual.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": '{"is_insect": true, "scientific": "Coccinella septempunctata", "status_code": "beneficial", "en": {"name": "Seven-spotted Ladybird", "family": "Coccinellidae", "habitat": "Gardens", "harmful": "No - Beneficial", "recommendation": "Protect", "prevention": "Plant flowers", "description": "Feeds on aphids."}, "hi": {"name": "सात-धब्बेदार लेडीबर्ड", "family": "कोक्सिनेलिडे", "habitat": "बगीचे", "harmful": "नहीं - लाभकारी", "recommendation": "संरक्षण करें", "prevention": "फूल लगाएं", "description": "एफिड खाती है।"}}'
                        }
                    ]
                }
            }
        ]
    }
    with patch("gemini_service.requests.post", return_value=mock_bilingual):
        res_hi = client.post("/predict-gemini", json={"image": _make_base64_image(), "lang": "hi"})
        assert res_hi.status_code == 200
        body_hi = res_hi.get_json()
        assert body_hi["name"] == "सात-धब्बेदार लेडीबर्ड"
        assert body_hi["scientific"] == "Coccinella septempunctata"
        assert body_hi["translations"]["en"]["name"] == "Seven-spotted Ladybird"
        assert body_hi["translations"]["hi"]["scientific"] == "Coccinella septempunctata"

    # Mocked Gemini rate limit -> 429
    mock_429 = MagicMock()
    mock_429.ok = False
    mock_429.status_code = 429
    with patch("gemini_service.requests.post", return_value=mock_429):
        res_429 = client.post("/predict-gemini", json={"image": _make_base64_image()})
        assert res_429.status_code == 429


def test_gemini_503_retries_with_backoff_and_recovers(monkeypatch):
    app = create_app({"TESTING": True, "SKIP_MODEL_LOAD": True})
    client = app.test_client()
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")

    mock_503 = MagicMock()
    mock_503.ok = False
    mock_503.status_code = 503
    mock_503.json.return_value = {"error": {"code": 503, "message": "The model is overloaded.", "status": "UNAVAILABLE"}}

    mock_ok = MagicMock()
    mock_ok.ok = True
    mock_ok.status_code = 200
    mock_ok.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": '{"is_insect": true, "name": "Caterpillar"}'}]}}]
    }

    with patch("gemini_service.time.sleep") as mock_sleep, patch(
        "gemini_service.requests.post", side_effect=[mock_503, mock_503, mock_ok]
    ) as mock_post:
        res = client.post("/predict-gemini", json={"image": _make_base64_image()})
        assert res.status_code == 200
        assert res.get_json()["name"] == "Caterpillar"
        assert mock_post.call_count == 3
        assert [c.args[0] for c in mock_sleep.call_args_list] == [1, 2]


def test_gemini_503_exhausts_3_retries_and_returns_friendly_503(monkeypatch):
    app = create_app({"TESTING": True, "SKIP_MODEL_LOAD": True})
    client = app.test_client()
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")

    mock_503 = MagicMock()
    mock_503.ok = False
    mock_503.status_code = 503
    mock_503.json.return_value = {"error": {"code": 503, "message": "The model is overloaded.", "status": "UNAVAILABLE"}}

    with patch("gemini_service.time.sleep") as mock_sleep, patch(
        "gemini_service.requests.post", return_value=mock_503
    ) as mock_post:
        res = client.post("/predict-gemini", json={"image": _make_base64_image()})
        assert res.status_code == 503
        body = res.get_json()
        assert body["error"] == "GEMINI_TEMPORARY_UNAVAILABLE"
        assert "fake-test-key" not in body["message"]
        assert mock_post.call_count == 4  # 1 initial + 3 retries
        assert [c.args[0] for c in mock_sleep.call_args_list] == [1, 2, 4]


def test_persistent_storage_survives_restart_view_delete_export_import_backup(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "super-secret-do-not-export")

    # 1. Boot first app instance, save preferences and multiple identifications
    app1 = create_app({"TESTING": True, "SKIP_MODEL_LOAD": True, "DATA_DIR": str(tmp_path)})
    c1 = app1.test_client()

    pref_res = c1.put(
        "/api/preferences",
        json={"language": "hi", "default_crop": "Wheat", "default_plant_part": "Leaves", "gemini_api_key": "ignored"},
    )
    assert pref_res.status_code == 200
    assert "gemini_api_key" not in pref_res.get_json()["preferences"]

    mock_ok_1 = MagicMock(ok=True, status_code=200)
    mock_ok_1.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": '{"is_insect": true, "scientific": "Coccinella septempunctata", "en": {"name": "Ladybird"}, "hi": {"name": "लेडीबर्ड"}}'}]}}]
    }
    mock_ok_2 = MagicMock(ok=True, status_code=200)
    mock_ok_2.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": '{"is_insect": true, "scientific": "Lepidoptera", "en": {"name": "Caterpillar"}, "hi": {"name": "कैटरपिलर"}}'}]}}]
    }

    with patch("gemini_service.requests.post", side_effect=[mock_ok_1, mock_ok_2]):
        r1 = c1.post("/analyze", json={"image": _make_base64_image("PNG"), "lang": "hi", "crop": "Wheat"})
        r2 = c1.post("/analyze", json={"image": _make_base64_image("JPEG"), "lang": "en", "crop": "Rice"})
        assert r1.status_code == 200 and r2.status_code == 200
        id1 = r1.get_json()["record_id"]
        img_url = r1.get_json()["image_url"]

    # 2. Simulate full server/computer restart with a brand new app instance on same DATA_DIR
    app2 = create_app({"TESTING": True, "SKIP_MODEL_LOAD": True, "DATA_DIR": str(tmp_path)})
    c2 = app2.test_client()

    prefs2 = c2.get("/api/preferences").get_json()["preferences"]
    assert prefs2["language"] == "hi"
    assert prefs2["default_crop"] == "Wheat"
    assert prefs2["default_plant_part"] == "Leaves"

    list_res = c2.get("/api/identifications").get_json()["identifications"]
    assert len(list_res) == 2

    # View specific record and fetch persisted image from data/uploads/
    view_res = c2.get(f"/api/identifications/{id1}")
    assert view_res.status_code == 200
    assert view_res.get_json()["identification"]["result"]["scientific"] == "Coccinella septempunctata"

    img_res = c2.get(img_url)
    assert img_res.status_code == 200
    assert len(img_res.data) > 0

    # Export (must contain records & prefs, never secrets)
    export_res = c2.get("/api/data/export")
    assert export_res.status_code == 200
    bundle = export_res.get_json()
    assert "super-secret-do-not-export" not in str(bundle)
    assert len(bundle["identifications"]) == 2

    # Backup DB
    backup_res = c2.post("/api/data/backup")
    assert backup_res.status_code == 200
    backup_name = backup_res.get_json()["backup_filename"]
    assert (tmp_path / "backups" / backup_name).is_file()

    # Delete one record, then re-import bundle (safe deduplication)
    assert c2.delete(f"/api/identifications/{id1}").status_code == 200
    assert len(c2.get("/api/identifications").get_json()["identifications"]) == 1

    import_res = c2.post("/api/data/import", json=bundle)
    assert import_res.status_code == 200
    assert len(c2.get("/api/identifications").get_json()["identifications"]) == 2

    # Sync IndexedDB records without duplicates
    sync_res = c2.post(
        "/api/identifications/sync",
        json={"records": [{"id": 99, "timestamp": 1700000000000, "result": {"name": "Aphid"}}]},
    )
    assert sync_res.status_code == 200
    assert sync_res.get_json()["synced_count"] == 1
    assert len(c2.get("/api/identifications").get_json()["identifications"]) == 3


def test_zip_export_import_restores_images_and_tempdir_cleans_without_winerror32(tmp_path):
    import hashlib
    import tempfile
    from storage import PersistentStore

    app = create_app({"TESTING": True, "SKIP_MODEL_LOAD": True, "DATA_DIR": str(tmp_path)})
    client = app.test_client()

    # 1. Create record with actual uploaded image
    img_data_url = _make_base64_image("PNG")
    sync_res = client.post(
        "/api/identifications/sync",
        json={
            "records": [
                {
                    "client_uid": "zip-rec-1",
                    "timestamp": 1735390000000,
                    "crop": "Cotton",
                    "plant_part": "Leaves",
                    "thumbnail": img_data_url,
                    "result": {"name": "Aphid", "scientific": "Aphidoidea"},
                }
            ]
        },
    )
    assert sync_res.status_code == 200
    rec = sync_res.get_json()["identifications"][0]
    orig_fname = rec["image_filename"]
    orig_sha = rec["image_sha256"]
    orig_url = rec["image_url"]
    assert orig_fname and orig_sha and orig_url

    # 2. Export complete ZIP dataset
    zip_res = client.get("/api/data/export?format=zip")
    assert zip_res.status_code == 200
    assert zip_res.mimetype == "application/zip"
    zip_bytes = zip_res.data

    # 3. Delete record AND delete its associated image from uploads/
    assert client.delete(f"/api/identifications/{rec['id']}").status_code == 200
    img_disk_path = tmp_path / "uploads" / orig_fname
    assert img_disk_path.is_file()
    img_disk_path.unlink()
    assert not img_disk_path.exists()

    # 4. Import the exported ZIP dataset
    imp_res = client.post(
        "/api/data/import",
        data={"file": (io.BytesIO(zip_bytes), "agripest-backup.zip")},
        content_type="multipart/form-data",
    )
    assert imp_res.status_code == 200
    assert imp_res.get_json()["restored_images"] == 1

    # 5 & 6. Verify restored record has valid image_filename, image_url, and matching SHA-256 bytes
    restored_list = client.get("/api/identifications").get_json()["identifications"]
    assert len(restored_list) == 1
    restored = restored_list[0]
    assert restored["image_filename"] == orig_fname
    assert restored["image_url"] == orig_url
    fetched_img = client.get(restored["image_url"])
    assert fetched_img.status_code == 200
    assert hashlib.sha256(fetched_img.data).hexdigest() == orig_sha

    # 7. Duplicate ZIP import does not create duplicate records or duplicate image files
    imp_res2 = client.post(
        "/api/data/import",
        data={"file": (io.BytesIO(zip_bytes), "agripest-backup.zip")},
        content_type="multipart/form-data",
    )
    assert imp_res2.status_code == 200
    assert len(client.get("/api/identifications").get_json()["identifications"]) == 1
    assert len(list((tmp_path / "uploads").iterdir())) == 1

    # 8. Legacy JSON export bundle remains importable
    legacy_res = client.post(
        "/api/data/import",
        json={"identifications": [{"timestamp": 1735390005000, "result": {"name": "Bee"}}]},
    )
    assert legacy_res.status_code == 200
    assert len(client.get("/api/identifications").get_json()["identifications"]) == 2

    # 9. Backup, restore, and migration inside TemporaryDirectory clean up with ZERO WinError 32
    bak_path = client.post("/api/data/backup").get_json()["backup_filename"]
    full_bak = str(tmp_path / "backups" / bak_path)
    with tempfile.TemporaryDirectory() as td:
        s = PersistentStore(data_dir=td)
        s.restore_backup(full_bak)
        s._run_migrations()
        assert len(s.list_identifications()) == 2


def test_non_insect_forces_uncertain_harmful_status_in_both_languages(monkeypatch):
    app = create_app({"TESTING": True, "SKIP_MODEL_LOAD": True})
    client = app.test_client()
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")

    mock_non_insect = MagicMock(ok=True, status_code=200)
    mock_non_insect.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": '{"is_insect": false, "scientific": "N/A", "status_code": "beneficial", "en": {"name": "Unknown / Not an Insect", "harmful": "No - Beneficial"}, "hi": {"name": "अज्ञात / कीट नहीं है", "harmful": "नहीं - लाभकारी"}}'
                        }
                    ]
                }
            }
        ]
    }
    with patch("gemini_service.requests.post", return_value=mock_non_insect):
        res = client.post("/predict-gemini", json={"image": _make_base64_image(), "lang": "en"})
        assert res.status_code == 200
        body = res.get_json()
        assert body["is_insect"] is False
        assert body["status_code"] == "unknown"
        assert body["harmful"] == "Uncertain / N/A"
        assert body["translations"]["en"]["harmful"] == "Uncertain / N/A"
        assert body["translations"]["hi"]["harmful"] == "अनिश्चित / लागू नहीं"


def test_class_names_mapping_matches_trained_order():
    from app import MODEL_CLASS_NAMES

    expected = [
        "Ant",
        "Aphid",
        "Bee",
        "Beetle",
        "Butterfly",
        "Caterpillar",
        "Grasshopper",
        "Ladybug",
        "Moth",
        "Spider",
    ]
    assert MODEL_CLASS_NAMES == expected
    assert set(MODEL_CLASS_NAMES) == set(CLASS_NAMES)


def test_real_10class_keras_model_loads_and_predicts(tmp_path):
    candidate_path = os.path.abspath(os.path.join(BACKEND_DIR, "..", "best_efficientnetb0_multiclass_candidate.keras"))
    if not os.path.isfile(candidate_path):
        pytest.skip("Candidate 10-class .keras model not present on disk.")

    app = create_app({"TESTING": True, "MODEL_PATH": candidate_path, "DATA_DIR": str(tmp_path)})
    client = app.test_client()

    health = client.get("/health").get_json()
    assert health["model_loaded"] is True
    assert health["multiclass_ready"] is True
    caps = health["model_capabilities"]
    assert caps["input_shape"] == [None, 224, 224, 3]
    assert caps["output_shape"] == [None, 10]
    assert caps["has_internal_rescaling"] is True
    assert caps["last_conv_layer"] == "top_activation"
    assert caps["last_conv_parent"] == "efficientnetb0"

    res = client.post("/predict", json={"image": _make_base64_image("JPEG")})
    assert res.status_code == 200
    pred = res.get_json()["prediction"]
    assert 0.0 <= pred["confidence"] <= 1.0
    assert len(pred["top_predictions"]) == 3


def test_analyze_hybrid_gemini_non_insect_and_confirmed_insect(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    probs = np.array([[0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.91, 0.01, 0.01]], dtype="float32")
    mc_model = _make_mock_model(probs, is_binary=False)
    app = create_app({"TESTING": True, "PRELOADED_MODEL": mc_model, "DATA_DIR": str(tmp_path)})
    client = app.test_client()

    # 1. Non-insect verified by Gemini -> rejects forced insect classification
    non_insect_payload = {
        "is_insect": False,
        "scientific": "N/A",
        "family": "N/A",
        "habitat": "N/A",
        "harmful": "Uncertain / N/A",
        "status_code": "unknown",
        "name": "Unknown / Not an Insect",
        "recommendation": "Upload an insect photo.",
        "prevention": "",
        "description": "Not an insect.",
        "translations": {
            "en": {"name": "Unknown / Not an Insect", "harmful": "Uncertain / N/A", "status_code": "unknown"},
            "hi": {"name": "अज्ञात / कीट नहीं है", "harmful": "अनिश्चित / लागू नहीं", "status_code": "unknown"},
        },
        "model_type": "gemini_vision",
    }
    with patch("app.identify_with_gemini", return_value=non_insect_payload):
        res = client.post("/analyze", json={"image": _make_base64_image(), "lang": "en"})
        assert res.status_code == 200
        body = res.get_json()
        assert body["is_insect"] is False
        assert body["verification_status"] == "verified_non_insect"
        assert body["top_predictions"] == []
        assert body["record_id"] >= 1

    # 2. Insect confirmed by Gemini -> returns local 10-class prediction & persists
    insect_payload = {
        "is_insect": True,
        "name": "Ladybug",
        "scientific": "Coccinellidae",
        "status_code": "beneficial",
        "translations": {"en": {"name": "Ladybug"}, "hi": {"name": "लेडीबग"}},
    }
    with patch("app.identify_with_gemini", return_value=insect_payload):
        res2 = client.post("/analyze", json={"image": _make_base64_image(), "lang": "hi", "crop": "Mustard"})
        assert res2.status_code == 200
        body2 = res2.get_json()
        assert body2["is_insect"] is True
        assert body2["class_key"] == "Ladybug"
        assert body2["verification_status"] == "recognized_insect"
        assert body2["gemini_verified"] is True
        assert len(body2["top_predictions"]) == 3
        assert body2["record_id"] >= 2


def test_analyze_hybrid_gemini_failure_and_low_confidence_fallback(tmp_path, monkeypatch):
    from gemini_service import GeminiServiceError

    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    high_probs = np.array([[0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.91, 0.01, 0.01]], dtype="float32")
    mc_model = _make_mock_model(high_probs, is_binary=False)
    app = create_app({"TESTING": True, "PRELOADED_MODEL": mc_model, "DATA_DIR": str(tmp_path)})
    client = app.test_client()

    # Verification failure must NOT silently force an insect classification
    with patch("app.identify_with_gemini", side_effect=GeminiServiceError("Timeout", 504, "GEMINI_TIMEOUT")):
        res = client.post("/analyze", json={"image": _make_base64_image(), "lang": "hi"})
        assert res.status_code == 200
        body = res.get_json()
        assert body["is_uncertain"] is True
        assert body["is_insect"] is False
        assert body["verification_status"] == "uncertain_verification_failed"
        assert "translations" in body and "hi" in body["translations"]

    # Low-confidence local prediction falls back to Gemini
    low_probs = np.full((1, 10), 0.10, dtype="float32")
    mc_low = _make_mock_model(low_probs, is_binary=False)
    app_low = create_app({"TESTING": True, "PRELOADED_MODEL": mc_low, "DATA_DIR": str(tmp_path)})
    client_low = app_low.test_client()
    with patch(
        "app.identify_with_gemini",
        return_value={"is_insect": True, "name": "Weevil", "scientific": "Curculionidae", "status_code": "harmful"},
    ):
        res2 = client_low.post("/analyze", json={"image": _make_base64_image(), "lang": "en"})
        assert res2.status_code == 200
        body2 = res2.get_json()
        assert body2["verification_status"] == "gemini_fallback_from_uncertain"
        assert body2["local_model_uncertain"] is True


def test_analyze_local_only_without_gemini_marks_unverified(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    high_probs = np.array([[0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.91, 0.01, 0.01]], dtype="float32")
    mc_model = _make_mock_model(high_probs, is_binary=False)
    app = create_app({"TESTING": True, "PRELOADED_MODEL": mc_model, "DATA_DIR": str(tmp_path)})
    client = app.test_client()

    res = client.post("/analyze", json={"image": _make_base64_image(), "lang": "hi"})
    assert res.status_code == 200
    body = res.get_json()
    assert body["verification_status"] == "unverified_local_prediction"
    assert body["is_verified_insect"] is False
    assert body["gemini_verified"] is False
    assert "verification_notice" in body
    assert "असत्यापित" in body["translations"]["hi"]["description"]
    assert "Unverified" in body["translations"]["en"]["description"]


def test_single_service_serves_frontend_and_blocks_sensitive_paths(tmp_path):
    app = create_app({"TESTING": True, "SKIP_MODEL_LOAD": True, "DATA_DIR": str(tmp_path)})
    client = app.test_client()

    res_index = client.get("/")
    assert res_index.status_code == 200
    assert b"AgriPest" in res_index.data

    res_cfg = client.get("/config.js")
    assert res_cfg.status_code == 200
    assert b"AGRIPEST_CONFIG" in res_cfg.data

    res_asset = client.get("/assets/ladybug.jpg")
    assert res_asset.status_code == 200

    assert client.get("/manifest.webmanifest").status_code == 200
    assert client.get("/sw.js").status_code == 200
    assert client.get("/offline.html").status_code == 200

    assert client.get("/backend/app.py").status_code == 404
    assert client.get("/.env").status_code == 404
    assert client.get("/../.env").status_code == 404


def test_analyze_disease_success_healthy_and_non_plant(tmp_path):
    app = create_app({"TESTING": True, "SKIP_MODEL_LOAD": True, "DATA_DIR": str(tmp_path)})
    client = app.test_client()

    disease_payload = {
        "analysis_type": "crop_disease",
        "is_plant": True,
        "is_healthy": False,
        "is_uncertain": False,
        "crop_name": "Tomato",
        "disease_name": "Early Blight",
        "scientific": "Alternaria solani",
        "disease_category": "Fungal",
        "symptoms": "Dark concentric ring spots on lower leaves.",
        "causes": "Alternaria solani fungus favored by warm humid weather.",
        "severity": "Moderate",
        "severity_code": "moderate",
        "confidence_note": "High visual match with concentric target-board lesions.",
        "next_steps": "Remove infected lower leaves and consult an agronomist for fungicide guidance.",
        "name": "Early Blight",
        "harmful": "Moderate",
        "status_code": "moderate",
        "recommendation": "Remove infected lower leaves and consult an agronomist for fungicide guidance.",
        "description": "Dark concentric ring spots on lower leaves.",
        "translations": {
            "en": {
                "crop_name": "Tomato",
                "disease_name": "Early Blight",
                "scientific": "Alternaria solani",
                "disease_category": "Fungal",
                "symptoms": "Dark concentric ring spots on lower leaves.",
                "causes": "Alternaria solani fungus favored by warm humid weather.",
                "severity": "Moderate",
                "severity_code": "moderate",
                "confidence_note": "High visual match with concentric target-board lesions.",
                "next_steps": "Remove infected lower leaves and consult an agronomist for fungicide guidance.",
                "name": "Early Blight",
                "harmful": "Moderate",
                "status_code": "moderate",
                "is_plant": True,
                "is_healthy": False,
                "is_uncertain": False,
            },
            "hi": {
                "crop_name": "टमाटर",
                "disease_name": "अगेती झुलसा (Early Blight)",
                "scientific": "Alternaria solani",
                "disease_category": "फफूंद जनित (Fungal)",
                "symptoms": "निचली पत्तियों पर गहरे संकेंद्रित गोल धब्बे।",
                "causes": "गर्म और आर्द्र मौसम में Alternaria solani फफूंद।",
                "severity": "मध्यम",
                "severity_code": "moderate",
                "confidence_note": "लक्षणों से मजबूत मिलान।",
                "next_steps": "संक्रमित निचली पत्तियां हटाएं और कृषि विशेषज्ञ से परामर्श करें।",
                "name": "अगेती झुलसा (Early Blight)",
                "harmful": "मध्यम",
                "status_code": "moderate",
                "is_plant": True,
                "is_healthy": False,
                "is_uncertain": False,
            },
        },
    }

    with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), patch(
        "app.identify_crop_disease_with_gemini", return_value=disease_payload
    ) as mock_disease:
        res = client.post(
            "/analyze-disease",
            json={"image": _make_base64_image(), "lang": "en", "crop": "Tomato", "plant_part": "Leaf"},
        )
        assert res.status_code == 200
        body = res.get_json()
        assert body["success"] is True
        assert body["analysis_type"] == "crop_disease"
        assert body["disease_name"] == "Early Blight"
        assert body["severity_code"] == "moderate"
        assert body["translations"]["hi"]["crop_name"] == "टमाटर"
        assert body["record_id"] is not None
        assert body["image_url"].startswith("/api/uploads/")
        assert "top_predictions" not in body
        mock_disease.assert_called_once()

    hist_res = client.get("/api/identifications")
    assert hist_res.status_code == 200
    hist_items = hist_res.get_json()["identifications"]
    assert any(item["result"].get("analysis_type") == "crop_disease" for item in hist_items)

    healthy_payload = {
        **disease_payload,
        "is_healthy": True,
        "disease_name": "Healthy Plant",
        "severity": "Low",
        "severity_code": "healthy",
    }
    with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), patch(
        "app.identify_crop_disease_with_gemini", return_value=healthy_payload
    ):
        res_healthy = client.post("/analyze-disease", json={"image": _make_base64_image(), "lang": "en"})
        assert res_healthy.status_code == 200
        assert res_healthy.get_json()["is_healthy"] is True
        assert res_healthy.get_json()["severity_code"] == "healthy"

    non_plant_payload = {
        **disease_payload,
        "is_plant": False,
        "is_healthy": False,
        "is_uncertain": True,
        "crop_name": "Not a plant / Unknown",
        "disease_name": "No Crop or Leaf Detected",
        "severity": "Uncertain",
        "severity_code": "uncertain",
    }
    with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), patch(
        "app.identify_crop_disease_with_gemini", return_value=non_plant_payload
    ):
        res_non_plant = client.post("/analyze-disease", json={"image": _make_base64_image(), "lang": "en"})
        assert res_non_plant.status_code == 200
        assert res_non_plant.get_json()["is_plant"] is False
        assert res_non_plant.get_json()["severity_code"] == "uncertain"


def test_analyze_disease_validation_and_gemini_failures(tmp_path):
    app = create_app({"TESTING": True, "SKIP_MODEL_LOAD": True, "DATA_DIR": str(tmp_path)})
    client = app.test_client()

    res_missing = client.post("/analyze-disease", json={})
    assert res_missing.status_code == 400

    res_invalid = client.post("/analyze-disease", json={"image": "not-an-image-at-all"})
    assert res_invalid.status_code == 400

    with patch.dict(os.environ, {}, clear=True):
        os.environ.pop("GEMINI_API_KEY", None)
        res_no_key = client.post("/analyze-disease", json={"image": _make_base64_image()})
        assert res_no_key.status_code == 503
        assert res_no_key.get_json()["error"] == "GEMINI_NOT_CONFIGURED"

    from gemini_service import GeminiServiceError

    with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), patch(
        "app.identify_crop_disease_with_gemini",
        side_effect=GeminiServiceError(
            "Gemini API returned status 503",
            status_code=503,
            code="GEMINI_TEMPORARY_UNAVAILABLE",
        ),
    ):
        res_503 = client.post("/analyze-disease", json={"image": _make_base64_image()})
        assert res_503.status_code == 503
        assert res_503.get_json()["error"] == "GEMINI_TEMPORARY_UNAVAILABLE"


def test_treatment_advice_insect_disease_healthy_and_uncertain(tmp_path):
    app = create_app({"TESTING": True, "SKIP_MODEL_LOAD": True, "DATA_DIR": str(tmp_path)})
    client = app.test_client()

    mock_gemini_json = {
        "en": {
            "summary": "IPM guidance for Aphids on Tomato.",
            "immediate_actions": ["Inspect leaf undersides for aphid colonies."],
            "treatment_recommendations": ["Start with mechanical water spray; consult KVK for approved options."],
            "natural_methods": ["Conserve natural predators such as ladybugs and lacewings."],
            "prevention_methods": ["Avoid excessive nitrogen fertilizer."],
            "monitoring_instructions": ["Scout 10 plants twice weekly."],
            "safety_precautions": ["Follow official product labels if any approved input is used."],
            "when_to_consult_expert": "Contact local KVK if leaves curl severely.",
            "disclaimer": "Preliminary IPM guidance; confirm locally.",
        },
        "hi": {
            "summary": "टमाटर पर माहू के लिए IPM सलाह।",
            "immediate_actions": ["पत्तियों के निचले हिस्से की जांच करें।"],
            "treatment_recommendations": ["पहले पानी की तेज धार से धोएं; आवश्यक हो तो KVK से पूछें।"],
            "natural_methods": ["लेडीबग जैसे मित्र कीटों को बचाएं।"],
            "prevention_methods": ["अत्यधिक नाइट्रोजन खाद से बचें।"],
            "monitoring_instructions": ["सप्ताह में दो बार 10 पौधों की जांच करें।"],
            "safety_precautions": ["आधिकारिक लेबल निर्देशों का पालन करें।"],
            "when_to_consult_expert": "पत्तियां ज्यादा मुड़ने पर KVK से संपर्क करें।",
            "disclaimer": "यह प्रारंभिक IPM सलाह है।",
        },
    }

    # 1. Insect-based advice + DB persistence + GET/DELETE
    with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), patch(
        "gemini_service._post_gemini_json", return_value=(mock_gemini_json, "gemini-3.5-flash-lite")
    ):
        res = client.post(
            "/api/treatment-advice",
            json={
                "source_type": "insect",
                "identification_id": 7,
                "target_name": "Aphid",
                "crop": "Tomato",
                "severity": "Yes - Harmful",
                "confidence": 0.92,
                "lang": "en",
            },
        )
        assert res.status_code == 200
        body = res.get_json()
        assert body["success"] is True
        assert body["advisory_status"] == "ipm_advice_ready"
        assert body["advice_id"] is not None
        assert body["identification_id"] == 7
        assert body["translations"]["hi"]["summary"].startswith("टमाटर")
        advice_id = body["advice_id"]

    # 2. Crop disease-based advice
    with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), patch(
        "gemini_service._post_gemini_json", return_value=(mock_gemini_json, "gemini-3.5-flash-lite")
    ):
        res_dis = client.post(
            "/api/treatment-advice",
            json={
                "source_type": "crop_disease",
                "target_name": "Early Blight",
                "crop": "Potato",
                "severity": "Moderate",
                "symptoms": "Concentric brown spots",
                "lang": "hi",
            },
        )
        assert res_dis.status_code == 200
        assert res_dis.get_json()["source_type"] == "crop_disease"

    # Verify list, single GET, and DELETE persistence
    list_res = client.get("/api/treatment-advice")
    assert list_res.status_code == 200
    assert len(list_res.get_json()["advice_list"]) == 2
    assert client.get(f"/api/treatment-advice/{advice_id}").status_code == 200
    assert client.delete(f"/api/treatment-advice/{advice_id}").status_code == 200
    assert client.get(f"/api/treatment-advice/{advice_id}").status_code == 404

    # 3. Uncertain identification -> deterministic confirm-first safety guard (never calls Gemini)
    with patch("gemini_service._post_gemini_json") as mock_gem:
        res_unc = client.post(
            "/api/treatment-advice",
            json={"source_type": "insect", "target_name": "Unknown", "is_uncertain": True, "lang": "hi"},
        )
        assert res_unc.status_code == 200
        unc_body = res_unc.get_json()
        assert unc_body["advisory_status"] == "uncertain_confirm_first"
        assert unc_body["is_uncertain"] is True
        assert "पुष्टि" in unc_body["summary"]
        mock_gem.assert_not_called()

    # 4. Healthy crop -> deterministic no-treatment guard (never calls Gemini)
    with patch("gemini_service._post_gemini_json") as mock_gem:
        res_healthy = client.post(
            "/api/treatment-advice",
            json={"source_type": "crop_disease", "target_name": "Healthy Crop", "is_healthy": True, "lang": "en"},
        )
        assert res_healthy.status_code == 200
        h_body = res_healthy.get_json()
        assert h_body["advisory_status"] == "healthy_no_treatment"
        assert h_body["is_healthy"] is True
        assert "No curative treatment" in h_body["treatment_recommendations"][0]
        mock_gem.assert_not_called()


def test_treatment_advice_validation_and_gemini_failures(tmp_path):
    from gemini_service import GeminiServiceError

    app = create_app({"TESTING": True, "SKIP_MODEL_LOAD": True, "DATA_DIR": str(tmp_path)})
    client = app.test_client()

    assert client.post("/api/treatment-advice", json={}).status_code == 400
    assert client.post("/api/treatment-advice", json={"source_type": "invalid", "target_name": "Aphid"}).status_code == 400
    assert client.post("/api/treatment-advice", json={"source_type": "insect", "target_name": "Aphid", "confidence": "bad"}).status_code == 400

    with patch.dict(os.environ, {}, clear=True):
        os.environ.pop("GEMINI_API_KEY", None)
        res_no_key = client.post("/api/treatment-advice", json={"source_type": "insect", "target_name": "Aphid"})
        assert res_no_key.status_code == 503
        assert res_no_key.get_json()["error"] == "GEMINI_NOT_CONFIGURED"

    with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), patch(
        "gemini_service._post_gemini_json",
        side_effect=GeminiServiceError("Gemini API request timed out.", status_code=504, code="GEMINI_TIMEOUT"),
    ):
        res_timeout = client.post("/api/treatment-advice", json={"source_type": "insect", "target_name": "Aphid"})
        assert res_timeout.status_code == 504
        assert res_timeout.get_json()["error"] == "GEMINI_TIMEOUT"

    with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), patch(
        "gemini_service._post_gemini_json",
        side_effect=GeminiServiceError("Service unavailable", status_code=503, code="GEMINI_TEMPORARY_UNAVAILABLE"),
    ):
        res_503 = client.post("/api/treatment-advice", json={"source_type": "crop_disease", "target_name": "Early Blight"})
        assert res_503.status_code == 503
        assert res_503.get_json()["error"] == "GEMINI_TEMPORARY_UNAVAILABLE"


def test_weather_risk_success_dedup_persistence_and_risk_levels(tmp_path):
    from datetime import datetime, timezone

    app = create_app({"TESTING": True, "SKIP_MODEL_LOAD": True, "DATA_DIR": str(tmp_path)})
    client = app.test_client()

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M")
    sample_weather = {
        "provider": "Open-Meteo",
        "license": "CC BY 4.0",
        "location_name": "Pune, Maharashtra, India",
        "latitude": 18.5204,
        "longitude": 73.8567,
        "timezone": "Asia/Kolkata",
        "observed_time": now_iso,
        "fetched_at": now_iso,
        "forecast_period": "2026-12-30 to 2027-01-03",
        "is_incomplete": False,
        "is_stale": False,
        "current": {
            "temperature_c": 26.5,
            "humidity_pct": 82,
            "rainfall_mm": 3.2,
            "precipitation_probability_pct": 70,
            "wind_speed_kmh": 11.4,
            "weather_code": 61,
            "condition_en": "Slight rain",
            "condition_hi": "हल्की बारिश",
        },
        "forecast": [
            {"date": f"2026-12-3{i}", "condition_en": "Slight rain", "condition_hi": "हल्की बारिश", "temp_min_c": 20, "temp_max_c": 28, "precipitation_mm": 2.0, "precipitation_probability_pct": 60, "wind_max_kmh": 12}
            for i in range(5)
        ],
    }

    for r_code, r_en, r_hi in [("low", "Low", "कम"), ("moderate", "Moderate", "मध्यम"), ("high", "High", "उच्च")]:
        mock_wx_ai = {
            "risk_code": r_code,
            "en": {
                "summary": f"{r_en} potential risk for Tomato.",
                "potential_risks": ["Early blight favorability"],
                "contributing_weather": ["82% humidity and 26.5°C"],
                "preventive_actions": ["Improve airflow and drainage."],
                "monitoring_recommendations": ["Scout lower leaves every 2 days."],
                "when_to_consult_expert": "Consult KVK if lesions appear.",
                "disclaimer": "Potential risk only, not a confirmed outbreak.",
            },
            "hi": {
                "summary": f"टमाटर के लिए {r_hi} संभावित जोखिम।",
                "potential_risks": ["अगेती झुलसा अनुकूल स्थिति"],
                "contributing_weather": ["82% नमी और 26.5°C"],
                "preventive_actions": ["हवा का प्रवाह और जल निकासी सुधारें।"],
                "monitoring_recommendations": ["हर 2 दिन में निचली पत्तियां जांचें।"],
                "when_to_consult_expert": "धब्बे दिखने पर KVK से संपर्क करें।",
                "disclaimer": "यह केवल संभावित जोखिम है, प्रकोप की पुष्टि नहीं।",
            },
        }
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), patch(
            "app.get_weather_for_location", return_value=sample_weather
        ), patch("gemini_service._post_gemini_json", return_value=(mock_wx_ai, "gemini-3.5-flash-lite")):
            res = client.post("/api/weather-risk", json={"location": "Pune", "crop": "Tomato", "lang": "en"})
            assert res.status_code == 200
            body = res.get_json()
            assert body["success"] is True
            assert body["assessment"]["risk_code"] == r_code
            assert body["assessment"]["risk_level"] == r_en
            assert body["assessment"]["translations"]["hi"]["risk_level"] == r_hi
            assert body["weather"]["provider"] == "Open-Meteo"

    # Deduplication check: identical conditions for 'high' again -> deduplicated=True
    with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), patch(
        "app.get_weather_for_location", return_value=sample_weather
    ), patch("gemini_service._post_gemini_json", return_value=(mock_wx_ai, "gemini-3.5-flash-lite")):
        res_dup = client.post("/api/weather-risk", json={"location": "Pune", "crop": "Tomato", "lang": "en"})
        assert res_dup.status_code == 200
        assert res_dup.get_json()["deduplicated"] is True
        alert_id = res_dup.get_json()["alert_id"]

    # Persistence GET + DELETE
    list_res = client.get("/api/weather-risk")
    assert list_res.status_code == 200
    assert len(list_res.get_json()["alerts"]) == 3
    assert client.get(f"/api/weather-risk/{alert_id}").status_code == 200
    assert client.delete(f"/api/weather-risk/{alert_id}").status_code == 200
    assert client.get(f"/api/weather-risk/{alert_id}").status_code == 404

    # Stale weather -> deterministic Uncertain without calling Gemini
    stale_weather = {**sample_weather, "is_stale": True}
    with patch("app.get_weather_for_location", return_value=stale_weather), patch(
        "gemini_service._post_gemini_json"
    ) as mock_gem:
        res_stale = client.post("/api/weather-risk", json={"location": "Pune", "crop": "Tomato", "lang": "hi"})
        assert res_stale.status_code == 200
        assert res_stale.get_json()["assessment"]["risk_code"] == "uncertain"
        mock_gem.assert_not_called()


def test_weather_risk_errors_missing_location_timeout_invalid_and_gemini_unavailable(tmp_path):
    from weather_service import WeatherServiceError

    app = create_app({"TESTING": True, "SKIP_MODEL_LOAD": True, "DATA_DIR": str(tmp_path)})
    client = app.test_client()

    assert client.post("/api/weather-risk", json={}).status_code == 400
    assert client.post("/api/weather-risk", json={"crop": "UnknownCrop", "location": "Pune"}).status_code == 400
    assert client.post("/api/weather-risk", json={"crop": "Tomato"}).status_code == 400
    assert client.post("/api/weather-risk", json={"crop": "Tomato", "latitude": "bad", "longitude": 73.8}).status_code == 400

    with patch(
        "app.get_weather_for_location",
        side_effect=WeatherServiceError("Weather service timed out.", status_code=504, code="WEATHER_TIMEOUT"),
    ):
        res_to = client.post("/api/weather-risk", json={"crop": "Tomato", "location": "Pune"})
        assert res_to.status_code == 504
        assert res_to.get_json()["error"] == "WEATHER_TIMEOUT"

    with patch(
        "app.get_weather_for_location",
        side_effect=WeatherServiceError("Weather API returned invalid JSON.", status_code=502, code="WEATHER_INVALID_RESPONSE"),
    ):
        res_inv = client.post("/api/weather-risk", json={"crop": "Tomato", "location": "Pune"})
        assert res_inv.status_code == 502

    # When Gemini is unavailable, real weather still returns with risk_code='uncertain' & gemini_available=False
    valid_wx = {
        "provider": "Open-Meteo",
        "license": "CC BY 4.0",
        "location_name": "Nashik, Maharashtra, India",
        "latitude": 20.0,
        "longitude": 73.78,
        "timezone": "Asia/Kolkata",
        "observed_time": "2026-12-30T10:00",
        "fetched_at": "2026-12-30T10:00:00Z",
        "forecast_period": "2026-12-30 to 2027-01-03",
        "is_incomplete": False,
        "is_stale": False,
        "current": {"temperature_c": 24, "humidity_pct": 60, "rainfall_mm": 0, "precipitation_probability_pct": 10, "wind_speed_kmh": 8, "condition_en": "Clear sky", "condition_hi": "साफ आसमान"},
        "forecast": [],
    }
    with patch.dict(os.environ, {}, clear=True), patch("app.get_weather_for_location", return_value=valid_wx):
        os.environ.pop("GEMINI_API_KEY", None)
        res_no_gem = client.post("/api/weather-risk", json={"crop": "Tomato", "location": "Nashik"})
        assert res_no_gem.status_code == 200
        b = res_no_gem.get_json()
        assert b["gemini_available"] is False
        assert b["gemini_error"] == "GEMINI_NOT_CONFIGURED"
        assert b["assessment"]["risk_code"] == "uncertain"


def test_voice_assistant_english_hindi_persistence_and_clear(tmp_path):
    app = create_app({"TESTING": True, "SKIP_MODEL_LOAD": True, "DATA_DIR": str(tmp_path)})
    client = app.test_client()

    mock_reply = {
        "is_uncertain": False,
        "en": {
            "answer": "Inspect tomato leaf undersides and encourage ladybugs before considering any locally approved spray.",
            "follow_up_tips": ["Check neighboring plants for aphids."],
        },
        "hi": {
            "answer": "टमाटर की पत्तियों के निचले हिस्से की जांच करें और लेडीबग जैसे मित्र कीटों को सुरक्षित रखें।",
            "follow_up_tips": ["आसपास के पौधों में माहू की जांच करें।"],
        },
    }

    with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), patch(
        "gemini_service._post_gemini_json", return_value=(mock_reply, "gemini-3.5-flash-lite")
    ):
        res_en = client.post(
            "/api/assistant",
            json={
                "question": "How do I manage aphids on tomato?",
                "lang": "en",
                "context": {"crop": "Tomato", "last_insect": "Aphid"},
            },
        )
        assert res_en.status_code == 200
        b_en = res_en.get_json()
        assert b_en["success"] is True
        assert "ladybugs" in b_en["answer"]
        assert b_en["message_id"] is not None
        msg_id = b_en["message_id"]

        res_hi = client.post(
            "/api/assistant",
            json={"question": "टमाटर में माहू कैसे रोकें?", "lang": "hi"},
        )
        assert res_hi.status_code == 200
        assert "टमाटर" in res_hi.get_json()["answer"]

    list_res = client.get("/api/assistant")
    assert list_res.status_code == 200
    assert len(list_res.get_json()["messages"]) == 2

    assert client.delete(f"/api/assistant/{msg_id}").status_code == 200
    assert len(client.get("/api/assistant").get_json()["messages"]) == 1

    clear_res = client.delete("/api/assistant")
    assert clear_res.status_code == 200
    assert len(client.get("/api/assistant").get_json()["messages"]) == 0


def test_voice_assistant_validation_timeout_and_gemini_unavailable(tmp_path):
    from gemini_service import GeminiServiceError

    app = create_app({"TESTING": True, "SKIP_MODEL_LOAD": True, "DATA_DIR": str(tmp_path)})
    client = app.test_client()

    assert client.post("/api/assistant", json={}).status_code == 400
    assert client.post("/api/assistant", json={"question": "   "}).status_code == 400
    assert client.post("/api/assistant", json={"question": "a" * 1501}).status_code == 400

    with patch.dict(os.environ, {}, clear=True):
        os.environ.pop("GEMINI_API_KEY", None)
        res_no_key = client.post("/api/assistant", json={"question": "How to prevent early blight?"})
        assert res_no_key.status_code == 503
        assert res_no_key.get_json()["error"] == "GEMINI_NOT_CONFIGURED"

    with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), patch(
        "gemini_service._post_gemini_json",
        side_effect=GeminiServiceError("Timed out", status_code=504, code="GEMINI_TIMEOUT"),
    ):
        res_to = client.post("/api/assistant", json={"question": "How to prevent early blight?"})
        assert res_to.status_code == 504
        assert res_to.get_json()["error"] == "GEMINI_TIMEOUT"

    with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}), patch(
        "gemini_service._post_gemini_json",
        side_effect=GeminiServiceError("Busy", status_code=503, code="GEMINI_TEMPORARY_UNAVAILABLE"),
    ):
        res_503 = client.post("/api/assistant", json={"question": "How to prevent early blight?"})
        assert res_503.status_code == 503
        assert res_503.get_json()["error"] == "GEMINI_TEMPORARY_UNAVAILABLE"
