"""경량 Feature Store: 전처리 결과를 parquet + 메타데이터(json)로 버저닝한다.

DVC가 data/processed 디렉터리를 추적하므로 git 커밋 해시 ↔ 피처 버전이 1:1로 매칭된다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from demand_forecast.config import load_settings
from demand_forecast.data.validate import load_raw
from demand_forecast.features.preprocess import build_preprocessor, split_xy


def frame_hash(df: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=True).values.tobytes()).hexdigest()[:12]


def build_feature_set(params_path: str = "params.yaml") -> Path:
    cfg = load_settings(params_path)
    raw = load_raw(cfg.data.raw_path, cfg.data.dataset)
    raw = raw.dropna(subset=[cfg.data.target])

    x, y = split_xy(raw, cfg.data.target)
    x_train, x_valid, y_train, y_valid = train_test_split(
        x, y, test_size=cfg.data.test_size, random_state=cfg.data.random_state
    )

    preprocessor = build_preprocessor(cfg.data.dataset, cfg.preprocess)
    preprocessor.set_output(transform="pandas")
    xt_train = preprocessor.fit_transform(x_train)
    xt_valid = preprocessor.transform(x_valid)

    out_dir = Path(cfg.data.processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    xt_train.assign(target=y_train.values).to_parquet(out_dir / "train.parquet", index=False)
    xt_valid.assign(target=y_valid.values).to_parquet(out_dir / "valid.parquet", index=False)
    x_valid.to_parquet(out_dir / "valid_raw.parquet")  # 서빙 시그니처/드리프트 기준 데이터
    joblib.dump(preprocessor, out_dir / "preprocessor.joblib")

    meta = {
        "dataset": cfg.data.dataset,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "raw_hash": frame_hash(raw),
        "features": list(xt_train.columns),
        "n_train": len(xt_train),
        "n_valid": len(xt_valid),
        "imputer": cfg.preprocess.imputer,
        "log_target": cfg.preprocess.log_target,
    }
    (out_dir / "feature_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args()
    print(f"feature set saved to {build_feature_set(args.params)}")


if __name__ == "__main__":
    main()
