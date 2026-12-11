"""FastAPI 추론 서버: /predict, /health, /reload, /metrics(Prometheus)."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from serving.model_loader import LoadedModel, load_champion
from serving.schemas import PredictRequest, PredictResponse

REQUESTS = Counter("demand_api_requests_total", "요청 수", ["endpoint", "status"])
LATENCY = Histogram("demand_api_latency_seconds", "추론 지연시간", ["endpoint"])
PREDICTION = Histogram(
    "demand_prediction_value", "예측 수요 분포 (출력 드리프트 감시용)",
    buckets=(0, 10, 25, 50, 100, 200, 400, 800, 1600),
)


def create_app(loader: Callable[[], LoadedModel] = load_champion) -> FastAPI:
    state: dict[str, LoadedModel | None] = {"model": None}

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            state["model"] = loader()
        except Exception:  # noqa: BLE001 - 레지스트리 장애 시에도 /health 로 상태 노출
            state["model"] = None
        yield

    app = FastAPI(title="Demand Forecast API", version="0.1.0", lifespan=lifespan)

    @app.middleware("http")
    async def observe(request: Request, call_next):  # noqa: ANN001, ANN202
        start = time.perf_counter()
        response = await call_next(request)
        LATENCY.labels(request.url.path).observe(time.perf_counter() - start)
        REQUESTS.labels(request.url.path, str(response.status_code)).inc()
        return response

    @app.get("/health")
    def health() -> dict[str, str]:
        model = state["model"]
        if model is None:
            raise HTTPException(status_code=503, detail="model not loaded")
        return {"status": "ok", "model_version": model.version}

    @app.post("/reload")
    def reload_model() -> dict[str, str]:
        state["model"] = loader()
        return {"status": "reloaded", "model_version": state["model"].version}

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        model = state["model"]
        if model is None:
            raise HTTPException(status_code=503, detail="model not loaded")
        df = pd.DataFrame([i.model_dump(by_alias=True) for i in req.instances])
        preds = np.clip(np.asarray(model.predictor.predict(df), dtype=float), 0, None)
        for p in preds:
            PREDICTION.observe(float(p))
        return PredictResponse(predictions=preds.round(2).tolist(), model_version=model.version)

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
