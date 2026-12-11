"""Model Card 생성기 (Mitchell et al., 2019 'Model Cards for Model Reporting' 형식 간소화)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from demand_forecast.config import Settings


def render_model_card(summary: dict[str, Any], decision: dict[str, Any], cfg: Settings) -> str:
    meta_path = Path(cfg.data.processed_dir) / "feature_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    rows = "\n".join(
        f"| {name} | {m['rmse']:.4f} | {m['rmsle']:.4f} | {m['mae']:.4f} | {m['r2']:.4f} |"
        for name, m in summary["models"].items()
    )
    return f"""# Model Card: {decision['model_name']} v{decision['version']}

- 생성 시각: {datetime.now(timezone.utc).isoformat()}
- MLflow run: `{summary['run_id']}`
- 최종 모델: **{summary['best_model']}**
- 승격 여부: **{'champion 승격' if decision['promoted'] else 'challenger 유지'}**
  (new={decision['new_metric']:.4f}, champion={decision['champion_metric']})

## 데이터
- 데이터셋: {meta.get('dataset', cfg.data.dataset)} / raw hash `{meta.get('raw_hash', '-')}`
- 학습 {meta.get('n_train', '-')}행 · 검증 {meta.get('n_valid', '-')}행
- 결측치 처리: {cfg.preprocess.imputer} imputer, 이상치: IQR×{cfg.preprocess.iqr_factor} 클리핑

## 검증 성능
| model | RMSE | RMSLE | MAE | R2 |
|---|---|---|---|---|
{rows}

## 의도된 사용 / 한계
- 시간대별 자전거 대여 수요 예측(재배치·운영 계획 보조) 용도.
- 학습 기간 외 계절성·이벤트(축제, 폭우 등)에는 성능이 저하될 수 있으며
  monitoring/drift_job.py 의 데이터 드리프트 리포트로 재학습 시점을 판단한다.
"""
