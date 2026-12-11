"""학습 엔트리포인트.

1. feature store(parquet) 로드
2. 모델별 Optuna 튜닝 → best params로 재학습 → 검증셋 평가
3. (옵션) 상위 모델로 StackingRegressor(meta=Ridge) 구성
4. 전처리기 + 최종 모델을 하나의 sklearn Pipeline으로 묶어 MLflow에 log_model
5. reports/metrics.json 저장 (DVC metrics)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline

from demand_forecast.config import Settings, load_settings
from demand_forecast.training.evaluate import regression_report
from demand_forecast.training.models import build_model
from demand_forecast.training.tune import tune_model

TUNABLE = {"xgboost", "lightgbm", "catboost"}


def load_feature_set(processed_dir: str) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    train = pd.read_parquet(Path(processed_dir) / "train.parquet")
    valid = pd.read_parquet(Path(processed_dir) / "valid.parquet")
    return (
        train.drop(columns=["target"]),
        train["target"],
        valid.drop(columns=["target"]),
        valid["target"],
    )


def wrap_target(model: Any, log_target: bool) -> Any:
    """수요(count)는 right-skewed → log1p 변환 후 학습하고 예측 시 expm1로 복원."""
    if not log_target:
        return model
    return TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)


def run_training(cfg: Settings) -> dict[str, Any]:
    x_train, y_train, x_valid, y_valid = load_feature_set(cfg.data.processed_dir)
    mlflow.set_experiment(f"demand-forecast-{cfg.data.dataset}")

    results: dict[str, dict[str, Any]] = {}
    with mlflow.start_run(run_name="training-pipeline") as parent:
        mlflow.log_params({"dataset": cfg.data.dataset, "imputer": cfg.preprocess.imputer})
        mlflow.log_artifact(str(Path(cfg.data.processed_dir) / "feature_meta.json"))

        fitted: dict[str, Any] = {}
        for name in cfg.train.models:
            params: dict[str, Any] = {}
            if name in TUNABLE and cfg.train.optuna_trials > 0:
                y_fit = np.log1p(y_train) if cfg.preprocess.log_target else y_train
                params, cv_rmse = tune_model(
                    name, x_train, y_fit, cfg.train.optuna_trials, cfg.train.n_splits
                )
                mlflow.log_metric(f"{name}_best_cv_rmse", cv_rmse)

            model = wrap_target(build_model(name, params), cfg.preprocess.log_target)
            model.fit(x_train, y_train)
            report = regression_report(y_valid.to_numpy(), model.predict(x_valid))
            mlflow.log_metrics({f"{name}_{k}": v for k, v in report.items()})
            results[name] = {"params": params, **report}
            fitted[name] = (build_model(name, params), model)

        best_name = min(results, key=lambda n: results[n]["rmse"])
        final_model = fitted[best_name][1]

        if cfg.train.stacking and len(fitted) >= 2:
            top = sorted(results, key=lambda n: results[n]["rmse"])[:3]
            stack = StackingRegressor(
                estimators=[(n, fitted[n][0]) for n in top],
                final_estimator=RidgeCV(),
                cv=cfg.train.n_splits,
                n_jobs=1,
            )
            stack = wrap_target(stack, cfg.preprocess.log_target)
            stack.fit(x_train, y_train)
            report = regression_report(y_valid.to_numpy(), stack.predict(x_valid))
            mlflow.log_metrics({f"stacking_{k}": v for k, v in report.items()})
            results["stacking"] = {"members": top, **report}
            if report["rmse"] < results[best_name]["rmse"]:
                best_name, final_model = "stacking", stack

        preprocessor = joblib.load(Path(cfg.data.processed_dir) / "preprocessor.joblib")
        serving_pipeline = Pipeline([("preprocess", preprocessor), ("model", final_model)])

        mlflow.set_tag("best_model", best_name)
        mlflow.log_metric("best_rmse", results[best_name]["rmse"])
        # 서빙 파이프라인은 "원천 피처"를 입력으로 받으므로 raw 검증셋으로 시그니처를 추론한다.
        raw_valid = pd.read_parquet(Path(cfg.data.processed_dir) / "valid_raw.parquet")
        signature = infer_signature(raw_valid, serving_pipeline.predict(raw_valid))
        mlflow.sklearn.log_model(
            serving_pipeline,
            artifact_path="model",
            signature=signature,
            input_example=raw_valid.head(3),
        )

        summary = {
            "run_id": parent.info.run_id,
            "best_model": best_name,
            "best_rmse": results[best_name]["rmse"],
            "models": results,
        }
    Path("reports").mkdir(exist_ok=True)
    Path("reports/metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args()
    summary = run_training(load_settings(args.params))
    print(f"best={summary['best_model']} rmse={summary['best_rmse']:.4f} run={summary['run_id']}")


if __name__ == "__main__":
    main()
