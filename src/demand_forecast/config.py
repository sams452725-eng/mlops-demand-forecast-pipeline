"""params.yaml 로딩 및 타입이 지정된 설정 객체."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class DataConfig:
    dataset: str = "ddarung"
    raw_path: str = "data/raw/train.csv"
    processed_dir: str = "data/processed"
    target: str = "count"
    test_size: float = 0.2
    random_state: int = 42


@dataclass(frozen=True)
class PreprocessConfig:
    imputer: str = "knn"
    knn_neighbors: int = 5
    iqr_factor: float = 1.5
    log_target: bool = True


@dataclass(frozen=True)
class TrainConfig:
    models: list[str] = field(default_factory=lambda: ["xgboost", "lightgbm", "catboost"])
    n_splits: int = 5
    optuna_trials: int = 30
    stacking: bool = True


@dataclass(frozen=True)
class RegistryConfig:
    model_name: str = "bike-demand-forecaster"
    metric: str = "rmse"
    promotion_threshold: float = 0.02


@dataclass(frozen=True)
class MonitoringConfig:
    drift_share_threshold: float = 0.3


@dataclass(frozen=True)
class Settings:
    data: DataConfig
    preprocess: PreprocessConfig
    train: TrainConfig
    registry: RegistryConfig
    monitoring: MonitoringConfig


def load_settings(path: str | Path = "params.yaml") -> Settings:
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return Settings(
        data=DataConfig(**raw.get("data", {})),
        preprocess=PreprocessConfig(**raw.get("preprocess", {})),
        train=TrainConfig(**raw.get("train", {})),
        registry=RegistryConfig(**raw.get("registry", {})),
        monitoring=MonitoringConfig(**raw.get("monitoring", {})),
    )
