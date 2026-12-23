"""FastAPI inference service for SignaVision AI.

Reuses the centralized TrafficSignPredictor and preprocessing contract so
Streamlit and FastAPI share identical resize, channel-order, and normalization.
"""

from __future__ import annotations

import io
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError

from config.settings import get_settings
from src.evaluation.calibration import (
    extract_logits_from_probs,
    load_calibration_params,
    softmax_with_temperature,
)
from src.prediction.predictor import TrafficSignPredictor

logger = logging.getLogger("signavision.api")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

ALLOWED_CONTENT_TYPES = {
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/bmp",
    "image/webp",
    "image/x-portable-pixmap",
    "application/octet-stream",
}


class _ServiceState:
    def __init__(self) -> None:
        self.predictor: TrafficSignPredictor | None = None
        self.calibration_params: dict[str, Any] | None = None
        self.preprocessing_config: dict[str, Any] = {}
        self.model_version: str = "unknown"
        self.ready: bool = False


def _load_service_state() -> _ServiceState:
    settings = get_settings()
    state = _ServiceState()
    predictor = TrafficSignPredictor(settings=settings)
    predictor.load_model()
    state.predictor = predictor

    if settings.preprocessing_config_path.is_file():
        try:
            state.preprocessing_config = json.loads(
                settings.preprocessing_config_path.read_text(encoding="utf-8")
            )
        except Exception:
            state.preprocessing_config = {}

    cal_path = settings.saved_models_dir / "calibration_params.json"
    state.calibration_params = load_calibration_params(cal_path)
    state.model_version = f"{settings.project_version}-{predictor.model.name}"
    state.ready = predictor.is_loaded
    return state


def create_app() -> FastAPI:
    """Create the FastAPI application with startup model loading."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            app.state.sv = _load_service_state()
            logger.info("Model loaded and ready version=%s", app.state.sv.model_version)
        except Exception as exc:
            app.state.sv = _ServiceState()
            logger.error("Failed to load model during startup: %s", type(exc).__name__)
        yield

    app = FastAPI(
        title="SignaVision AI Inference API",
        version=get_settings().project_version,
        description="Traffic sign classification API sharing preprocessing with Streamlit.",
        lifespan=lifespan,
    )
    app.state.sv = _ServiceState()

    @app.get("/health")
    def health() -> JSONResponse:
        state: _ServiceState = app.state.sv
        if not state.ready or state.predictor is None or not state.predictor.is_loaded:
            return JSONResponse(
                status_code=503,
                content={"status": "unavailable", "model_loaded": False},
            )
        return JSONResponse(
            status_code=200,
            content={
                "status": "ok",
                "model_loaded": True,
                "model_version": state.model_version,
            },
        )

    @app.get("/model-info")
    def model_info() -> dict[str, Any]:
        settings = get_settings()
        state: _ServiceState = app.state.sv
        if not state.ready or state.predictor is None:
            raise HTTPException(status_code=503, detail="Model is not loaded.")
        return {
            "model_version": state.model_version,
            "num_classes": settings.num_classes,
            "input_shape": list(settings.input_shape),
            "format": Path(state.predictor.model_path).suffix.lstrip(".") or "keras",
            "preprocessing_version": state.preprocessing_config.get(
                "normalization", "divide_by_255_float32"
            ),
            "calibration_loaded": state.calibration_params is not None,
        }

    @app.post("/predict")
    async def predict(
        file: UploadFile = File(...),
        top_k: int = Query(default=3, ge=1, le=10),
    ) -> dict[str, Any]:
        request_id = str(uuid.uuid4())
        t_start = time.perf_counter()
        settings = get_settings()
        state: _ServiceState = app.state.sv

        if not state.ready or state.predictor is None:
            raise HTTPException(status_code=503, detail="Model is not ready.")

        content_type = (file.content_type or "").lower().split(";")[0].strip()
        if content_type and content_type not in ALLOWED_CONTENT_TYPES:
            logger.info("request_id=%s outcome=rejected_content_type", request_id)
            raise HTTPException(
                status_code=415,
                detail="Unsupported media type. Upload a PNG, JPEG, BMP, WEBP, or PPM image.",
            )

        max_bytes = int(settings.max_upload_size_mb) * 1024 * 1024
        payload = await file.read()
        if not payload:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(payload) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds maximum allowed size of {settings.max_upload_size_mb} MB.",
            )

        try:
            with Image.open(io.BytesIO(payload)) as pil_img:
                pil_img.load()
                rgb_image = pil_img.convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError):
            logger.info("request_id=%s outcome=invalid_image", request_id)
            raise HTTPException(status_code=400, detail="Invalid or corrupted image file.")

        try:
            result = state.predictor.predict(rgb_image, top_k=top_k)
        except ValueError:
            logger.info("request_id=%s outcome=validation_error", request_id)
            raise HTTPException(status_code=400, detail="Image failed input validation.")
        except Exception:
            logger.exception("request_id=%s outcome=inference_error", request_id)
            raise HTTPException(status_code=500, detail="Inference failed.")

        raw_confidence = float(result["confidence"])
        calibrated_confidence: float | None = None
        is_uncertain: bool = False

        if state.calibration_params is not None:
            temp = float(state.calibration_params.get("temperature", 1.0))
            probs = np.asarray([result["probabilities"]], dtype=np.float64)
            logits = extract_logits_from_probs(probs)
            cal_probs = softmax_with_temperature(logits, temperature=temp)[0]
            calibrated_confidence = round(
                float(cal_probs[int(result["predicted_class_id"])]), 6
            )
            threshold = state.calibration_params.get("abstention_threshold")
            if threshold is not None:
                is_uncertain = bool(calibrated_confidence < float(threshold))

        inference_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
        logger.info(
            "request_id=%s model_version=%s duration_ms=%.3f outcome=ok",
            request_id,
            state.model_version,
            inference_ms,
        )

        return {
            "request_id": request_id,
            "model_version": state.model_version,
            "predicted_class_id": result["predicted_class_id"],
            "predicted_class_name": result["predicted_class_name"],
            "raw_confidence": raw_confidence,
            "calibrated_confidence": calibrated_confidence,
            "is_uncertain": is_uncertain,
            "top_k": result["top_3"],
            "inference_ms": inference_ms,
        }

    return app


app = create_app()
