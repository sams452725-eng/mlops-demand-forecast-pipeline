from __future__ import annotations

import numpy as np

from demand_forecast.config import PreprocessConfig
from demand_forecast.features.preprocess import IQRClipper, build_preprocessor, split_xy


def test_iqr_clipper_bounds_outlier():
    x = np.array([[1.0], [2.0], [3.0], [4.0], [1000.0]])
    clipped = IQRClipper(factor=1.5).fit_transform(x)
    assert clipped.max() < 1000.0


def test_preprocessor_no_nan_and_time_features(ddarung_df):
    x, y = split_xy(ddarung_df, "count")
    for imputer in ("knn", "iterative", "median"):
        pipe = build_preprocessor("ddarung", PreprocessConfig(imputer=imputer))
        pipe.set_output(transform="pandas")
        out = pipe.fit_transform(x)
        assert not out.isna().any().any()
        assert {"hour_sin", "hour_cos", "is_rush_hour"} <= set(out.columns)
        assert len(out) == len(y)
