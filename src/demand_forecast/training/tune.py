"""Optuna + K-Fold 교차검증 하이퍼파라미터 탐색 (각 trial은 MLflow nested run으로 기록)."""

from __future__ import annotations

from typing import Any

import mlflow
import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import KFold, cross_val_score

from demand_forecast.training.models import build_model, suggest_params


def tune_model(
    name: str,
    x: pd.DataFrame,
    y: pd.Series,
    n_trials: int,
    n_splits: int,
    seed: int = 42,
) -> tuple[dict[str, Any], float]:
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(name, trial)
        model = build_model(name, params, seed=seed)
        scores = cross_val_score(model, x, y, cv=cv, scoring="neg_root_mean_squared_error")
        cv_rmse = float(-np.mean(scores))
        with mlflow.start_run(run_name=f"{name}-trial-{trial.number}", nested=True):
            mlflow.log_params(params)
            mlflow.log_metric("cv_rmse", cv_rmse)
        return cv_rmse

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=5),
        study_name=f"{name}-study",
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params, float(study.best_value)
