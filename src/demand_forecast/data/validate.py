"""데이터 검증 단계: 스키마 + 결측/중복 리포트를 JSON으로 남기고 실패 시 파이프라인을 중단한다."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pandera as pa

from demand_forecast.config import load_settings
from demand_forecast.data.schema import get_schema


def load_raw(path: str | Path, dataset: str) -> pd.DataFrame:
    if dataset == "bike":
        return pd.read_csv(path, parse_dates=["datetime"])
    return pd.read_csv(path, index_col=0)


def validate_frame(df: pd.DataFrame, dataset: str) -> dict[str, Any]:
    schema = get_schema(dataset)
    report: dict[str, Any] = {
        "dataset": dataset,
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "missing_ratio": {c: round(float(v), 4) for c, v in df.isna().mean().items()},
        "duplicated_rows": int(df.duplicated().sum()),
        "passed": True,
        "errors": [],
    }
    try:
        schema.validate(df, lazy=True)
    except pa.errors.SchemaErrors as err:
        report["passed"] = False
        report["errors"] = err.failure_cases.head(50).astype(str).to_dict(orient="records")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--out", default="reports/validation.json")
    args = parser.parse_args()

    cfg = load_settings(args.params)
    df = load_raw(cfg.data.raw_path, cfg.data.dataset)
    report = validate_frame(df, cfg.data.dataset)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if not report["passed"]:
        raise SystemExit(f"데이터 검증 실패: {len(report['errors'])}건 (자세한 내용은 {args.out})")


if __name__ == "__main__":
    main()
