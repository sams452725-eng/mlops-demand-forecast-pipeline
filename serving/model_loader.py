"""MLflow Model Registry alias(champion)로 모델을 로딩한다."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Protocol

import pandas as pd


class Predictor(Protocol):
    def predict(self, df: pd.DataFrame) -> Any: ...


@dataclass
class LoadedModel:
    predictor: Predictor
    version: str


def load_champion() -> LoadedModel:
    import mlflow
    from mlflow.tracking import MlflowClient

    name = os.getenv("MODEL_NAME", "bike-demand-forecaster")
    alias = os.getenv("MODEL_ALIAS", "champion")
    version = MlflowClient().get_model_version_by_alias(name, alias).version
    predictor = mlflow.pyfunc.load_model(f"models:/{name}@{alias}")
    return LoadedModel(predictor=predictor, version=str(version))
