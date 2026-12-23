"""Smoke tests for FastAPI inference endpoints."""

from __future__ import annotations

import io

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from src.api.main import create_app


def _make_png_bytes(width: int = 64, height: int = 64) -> bytes:
    arr = np.random.default_rng(42).integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def test_api_health_model_info_and_predict() -> None:
    app = create_app()
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is True

        info = client.get("/model-info")
        assert info.status_code == 200
        body = info.json()
        assert body["num_classes"] == 43
        assert body["input_shape"] == [64, 64, 3]

        png = _make_png_bytes()
        resp = client.post(
            "/predict?top_k=3",
            files={"file": ("sign.png", png, "image/png")},
        )
        assert resp.status_code == 200
        pred = resp.json()
        assert 0 <= pred["predicted_class_id"] < 43
        assert len(pred["top_k"]) == 3
        assert "request_id" in pred
        assert "inference_ms" in pred
        assert "raw_confidence" in pred
        assert "calibrated_confidence" in pred
        assert "is_uncertain" in pred


def test_api_rejects_invalid_and_empty_uploads() -> None:
    app = create_app()
    with TestClient(app) as client:
        empty = client.post("/predict", files={"file": ("empty.png", b"", "image/png")})
        assert empty.status_code == 400

        bad_type = client.post(
            "/predict", files={"file": ("note.txt", b"hello", "text/plain")}
        )
        assert bad_type.status_code == 415

        bad_img = client.post(
            "/predict", files={"file": ("bad.png", b"not-a-png", "image/png")}
        )
        assert bad_img.status_code == 400
