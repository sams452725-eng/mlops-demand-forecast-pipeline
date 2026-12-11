"""Evidently 데이터 드리프트 리포트 + 재학습 트리거.

reference(학습 시 raw 검증셋) vs current(최근 운영 입력 로그)를 비교해
드리프트 컬럼 비율이 임계치를 넘으면 reports/retrain.flag 를 생성한다.
GitHub Actions retrain.yml 이 이 플래그를 보고 학습 flow 를 실행한다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report


def drift_summary(reference: pd.DataFrame, current: pd.DataFrame) -> dict[str, Any]:
    cols = [c for c in reference.columns if c in current.columns]
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference[cols], current_data=current[cols])
    Path("reports").mkdir(exist_ok=True)
    report.save_html("reports/drift_report.html")
    result = report.as_dict()["metrics"][0]["result"]
    return {
        "share_of_drifted_columns": float(result["share_of_drifted_columns"]),
        "number_of_drifted_columns": int(result["number_of_drifted_columns"]),
        "dataset_drift": bool(result["dataset_drift"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", default="data/processed/valid_raw.parquet")
    parser.add_argument("--current", required=True)
    parser.add_argument("--threshold", type=float, default=0.3)
    args = parser.parse_args()

    ref = pd.read_parquet(args.reference)
    cur = pd.read_csv(args.current, index_col=0)
    summary = drift_summary(ref, cur)
    summary["retrain"] = summary["share_of_drifted_columns"] >= args.threshold
    Path("reports/drift.json").write_text(json.dumps(summary, indent=2))
    if summary["retrain"]:
        Path("reports/retrain.flag").touch()
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
