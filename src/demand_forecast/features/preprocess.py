"""전처리 파이프라인.

- 시간 파생변수(hour sin/cos, 요일, 월, 출퇴근 시간대 플래그)
- IQR 기반 이상치 클리핑 (fit 시점의 분위수를 저장해 학습/서빙 일관성 보장)
- KNN / Iterative / Median Imputer 선택
- StandardScaler

모든 단계를 하나의 sklearn Pipeline으로 묶어 MLflow 모델과 함께 직렬화한다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from demand_forecast.config import PreprocessConfig

DDARUNG_NUMERIC = [
    "hour_bef_temperature",
    "hour_bef_precipitation",
    "hour_bef_windspeed",
    "hour_bef_humidity",
    "hour_bef_visibility",
    "hour_bef_ozone",
    "hour_bef_pm10",
    "hour_bef_pm2.5",
]
BIKE_NUMERIC = ["season", "holiday", "workingday", "weather", "temp", "atemp", "humidity", "windspeed"]
TIME_FEATURES = ["hour", "hour_sin", "hour_cos", "is_rush_hour"]


class TimeFeatureAdder(BaseEstimator, TransformerMixin):
    """hour 컬럼(또는 datetime)에서 주기성 파생변수를 만든다."""

    def fit(self, X: pd.DataFrame, y: object = None) -> TimeFeatureAdder:
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        if "datetime" in out.columns:
            dt = pd.to_datetime(out["datetime"])
            out["hour"] = dt.dt.hour
            out["dayofweek"] = dt.dt.dayofweek
            out["month"] = dt.dt.month
            out = out.drop(columns=["datetime"])
        hour = out["hour"].astype(float)
        out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
        out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
        out["is_rush_hour"] = hour.isin([7, 8, 9, 17, 18, 19]).astype(int)
        return out


class IQRClipper(BaseEstimator, TransformerMixin):
    """학습 데이터의 IQR 경계로 이상치를 클리핑한다 (행 삭제 대신 정보 보존)."""

    def __init__(self, factor: float = 1.5) -> None:
        self.factor = factor

    def fit(self, X: np.ndarray, y: object = None) -> IQRClipper:
        arr = np.asarray(X, dtype=float)
        q1 = np.nanpercentile(arr, 25, axis=0)
        q3 = np.nanpercentile(arr, 75, axis=0)
        iqr = q3 - q1
        self.lower_ = q1 - self.factor * iqr
        self.upper_ = q3 + self.factor * iqr
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        return np.clip(arr, self.lower_, self.upper_)


def make_imputer(cfg: PreprocessConfig) -> BaseEstimator:
    if cfg.imputer == "knn":
        return KNNImputer(n_neighbors=cfg.knn_neighbors)
    if cfg.imputer == "iterative":
        return IterativeImputer(max_iter=10, random_state=42)
    if cfg.imputer == "median":
        return SimpleImputer(strategy="median")
    raise ValueError(f"알 수 없는 imputer: {cfg.imputer}")


def numeric_columns(dataset: str) -> list[str]:
    base = DDARUNG_NUMERIC if dataset == "ddarung" else BIKE_NUMERIC + ["dayofweek", "month"]
    return base + TIME_FEATURES


def build_preprocessor(dataset: str, cfg: PreprocessConfig) -> Pipeline:
    numeric = numeric_columns(dataset)
    numeric_pipe = Pipeline(
        steps=[
            ("impute", make_imputer(cfg)),
            ("clip", IQRClipper(factor=cfg.iqr_factor)),
            ("scale", StandardScaler()),
        ]
    )
    columns = ColumnTransformer(
        transformers=[("num", numeric_pipe, numeric)],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline(steps=[("time", TimeFeatureAdder()), ("columns", columns)])


def split_xy(df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, pd.Series]:
    drop = [c for c in (target, "casual", "registered") if c in df.columns]
    return df.drop(columns=drop), df[target].astype(float)
