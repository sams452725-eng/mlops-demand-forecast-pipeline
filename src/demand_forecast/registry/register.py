"""MLflow Model Registry 등록 + 메트릭 게이트 기반 승격.

- 새 run의 모델을 registry에 새 버전으로 등록하고 `challenger` alias 부여
- 현재 `champion` 대비 RMSE가 promotion_threshold 이상 개선되면 `champion`으로 승격
- 결과와 무관하게 model card(markdown)를 생성해 artifact로 남긴다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from demand_forecast.config import RegistryConfig, load_settings
from demand_forecast.registry.model_card import render_model_card

CHAMPION = "champion"
CHALLENGER = "challenger"


def champion_metric(client: MlflowClient, model_name: str, metric: str) -> float | None:
    try:
        version = client.get_model_version_by_alias(model_name, CHAMPION)
    except MlflowException:
        return None
    run = client.get_run(version.run_id)
    return run.data.metrics.get(f"best_{metric}")


def should_promote(new: float, current: float | None, threshold: float) -> bool:
    """RMSE는 낮을수록 좋다. champion이 없으면 무조건 승격."""
    if current is None:
        return True
    return new <= current * (1 - threshold)


def register_and_gate(summary: dict[str, Any], cfg: RegistryConfig) -> dict[str, Any]:
    client = MlflowClient()
    run_id = summary["run_id"]
    new_metric = float(summary[f"best_{cfg.metric}"])

    try:
        client.create_registered_model(cfg.model_name)
    except MlflowException:
        pass  # 이미 존재

    mv = mlflow.register_model(f"runs:/{run_id}/model", cfg.model_name)
    client.set_registered_model_alias(cfg.model_name, CHALLENGER, mv.version)

    current = champion_metric(client, cfg.model_name, cfg.metric)
    promoted = should_promote(new_metric, current, cfg.promotion_threshold)
    if promoted:
        client.set_registered_model_alias(cfg.model_name, CHAMPION, mv.version)
    client.set_model_version_tag(cfg.model_name, mv.version, "gate_passed", str(promoted))

    return {
        "model_name": cfg.model_name,
        "version": mv.version,
        "new_metric": new_metric,
        "champion_metric": current,
        "promoted": promoted,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args()
    cfg = load_settings(args.params)

    summary = json.loads(Path("reports/metrics.json").read_text())
    decision = register_and_gate(summary, cfg.registry)
    card = render_model_card(summary, decision, cfg)
    Path("reports/model_card.md").write_text(card, encoding="utf-8")
    with mlflow.start_run(run_id=summary["run_id"]):
        mlflow.log_artifact("reports/model_card.md")
    print(json.dumps(decision, ensure_ascii=False))


if __name__ == "__main__":
    main()
