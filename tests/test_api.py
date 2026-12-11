from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from serving.app import create_app
from serving.model_loader import LoadedModel


class DummyModel:
    def predict(self, df):
        return np.full(len(df), 42.0)


def make_client() -> TestClient:
    return TestClient(create_app(loader=lambda: LoadedModel(DummyModel(), "test")))


def test_health_and_predict():
    with make_client() as client:
        assert client.get("/health").json()["model_version"] == "test"
        payload = {"instances": [{"hour": 8, "hour_bef_temperature": 12.3, "hour_bef_pm2.5": 20}]}
        res = client.post("/predict", json=payload)
        assert res.status_code == 200
        assert res.json()["predictions"] == [42.0]


def test_invalid_hour_rejected():
    with make_client() as client:
        res = client.post("/predict", json={"instances": [{"hour": 99}]})
        assert res.status_code == 422


def test_metrics_exposed():
    with make_client() as client:
        client.get("/health")
        assert "demand_api_requests_total" in client.get("/metrics").text
