"""HTTP-level smoke tests for api.py -- unlike test_api.py (which exercises
internal pipeline functions offline), these go through the actual FastAPI
routes via TestClient, covering auth/size/shape rejection paths a real
client can hit. Run: mamba run -n mimic python3 test_api_http.py
"""
import io

import cv2
import numpy as np
from fastapi.testclient import TestClient

import api

client = TestClient(api.app)


def test_health_is_open_and_ok():
    r = client.get("/health")
    assert r.status_code == 200, r.text
    assert r.json()["status"] == "ok"


def test_model_info_ok():
    r = client.get("/model-info")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["modality"] == "Flow"
    assert "checkpoint_sha256" in body


def _make_video_bytes(num_frames=20, size=224):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    buf = io.BytesIO()
    import tempfile, os
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        path = tmp.name
    writer = cv2.VideoWriter(path, fourcc, 20.0, (size, size))
    for _ in range(num_frames):
        writer.write(np.random.randint(0, 255, (size, size, 3), dtype=np.uint8))
    writer.release()
    with open(path, "rb") as f:
        data = f.read()
    os.remove(path)
    return data


def test_predict_valid_video_returns_200():
    data = _make_video_bytes(num_frames=20)
    r = client.post("/predict", files={"file": ("clip.mp4", data, "video/mp4")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0.0 <= body["risk_score"] <= 1.0
    assert body["num_frames_received"] >= api.MIN_FRAMES


def test_predict_under_min_frames_returns_400():
    data = _make_video_bytes(num_frames=3)
    r = client.post("/predict", files={"file": ("clip.mp4", data, "video/mp4")})
    assert r.status_code == 400, r.text


def test_predict_garbage_bytes_returns_400():
    r = client.post("/predict", files={"file": ("clip.mp4", b"not a real video", "video/mp4")})
    assert r.status_code == 400, r.text


def test_predict_unsupported_extension_returns_400():
    r = client.post("/predict", files={"file": ("clip.txt", b"hello", "text/plain")})
    assert r.status_code == 400, r.text


def test_predict_oversized_upload_returns_413():
    old_max = api.MAX_UPLOAD_BYTES
    api.MAX_UPLOAD_BYTES = 100  # shrink the cap so a tiny payload already exceeds it
    try:
        data = _make_video_bytes(num_frames=20)
        r = client.post("/predict", files={"file": ("clip.mp4", data, "video/mp4")})
        assert r.status_code == 413, r.text
    finally:
        api.MAX_UPLOAD_BYTES = old_max


def test_predict_requires_api_key_when_configured():
    old_key = api.API_KEY
    api.API_KEY = "test-secret-key"
    try:
        data = _make_video_bytes(num_frames=20)
        r_no_key = client.post("/predict", files={"file": ("clip.mp4", data, "video/mp4")})
        assert r_no_key.status_code == 401, r_no_key.text

        r_with_key = client.post(
            "/predict",
            files={"file": ("clip.mp4", data, "video/mp4")},
            headers={"X-API-Key": "test-secret-key"},
        )
        assert r_with_key.status_code == 200, r_with_key.text
    finally:
        api.API_KEY = old_key


if __name__ == "__main__":
    test_health_is_open_and_ok()
    test_model_info_ok()
    test_predict_valid_video_returns_200()
    test_predict_under_min_frames_returns_400()
    test_predict_garbage_bytes_returns_400()
    test_predict_unsupported_extension_returns_400()
    test_predict_oversized_upload_returns_413()
    test_predict_requires_api_key_when_configured()
    print("All api.py HTTP-level tests passed.")
