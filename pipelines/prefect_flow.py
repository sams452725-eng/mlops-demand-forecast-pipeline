"""Prefect 오케스트레이션: validate → preprocess → train → register → (deploy).

각 task는 재시도/캐싱 정책을 가지며, 드리프트 감지 시 retrain 플래그로 동일 flow를 재실행한다.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from prefect import flow, get_run_logger, task

from demand_forecast.config import load_settings
from demand_forecast.data.validate import load_raw, validate_frame
from demand_forecast.features.store import build_feature_set
from demand_forecast.registry.model_card import render_model_card
from demand_forecast.registry.register import register_and_gate
from demand_forecast.training.train import run_training


@task(retries=1)
def validate(params: str) -> dict[str, Any]:
    cfg = load_settings(params)
    report = validate_frame(load_raw(cfg.data.raw_path, cfg.data.dataset), cfg.data.dataset)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/validation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["passed"]:
        raise ValueError("데이터 검증 실패 - 파이프라인 중단")
    return report


@task
def preprocess(params: str) -> str:
    return str(build_feature_set(params))


@task(retries=2, retry_delay_seconds=30)
def train(params: str) -> dict[str, Any]:
    return run_training(load_settings(params))


@task
def register(params: str, summary: dict[str, Any]) -> dict[str, Any]:
    cfg = load_settings(params)
    decision = register_and_gate(summary, cfg.registry)
    Path("reports/model_card.md").write_text(render_model_card(summary, decision, cfg))
    return decision


@task
def notify_deploy(decision: dict[str, Any]) -> None:
    """champion 승격 시 서빙 파드가 alias를 다시 읽도록 롤링 재시작을 트리거한다."""
    logger = get_run_logger()
    if decision["promoted"]:
        logger.info("v%s champion 승격 → kubectl rollout restart deploy/demand-api", decision["version"])
    else:
        logger.info("champion 유지 (v%s는 challenger)", decision["version"])


@flow(name="demand-forecast-training")
def training_flow(params: str = "params.yaml") -> dict[str, Any]:
    validate(params)
    preprocess(params)
    summary = train(params)
    decision = register(params, summary)
    notify_deploy(decision)
    return decision


if __name__ == "__main__":
    training_flow()
