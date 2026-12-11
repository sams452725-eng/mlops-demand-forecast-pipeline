from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def ddarung_df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 120
    df = pd.DataFrame(
        {
            "hour": rng.integers(0, 24, n),
            "hour_bef_temperature": rng.normal(15, 8, n),
            "hour_bef_precipitation": rng.choice([0.0, 1.0], n),
            "hour_bef_windspeed": rng.gamma(2, 1.2, n),
            "hour_bef_humidity": rng.uniform(10, 100, n),
            "hour_bef_visibility": rng.uniform(100, 2000, n),
            "hour_bef_ozone": rng.uniform(0, 0.1, n),
            "hour_bef_pm10": rng.uniform(5, 150, n),
            "hour_bef_pm2.5": rng.uniform(1, 80, n),
            "count": rng.poisson(100, n).astype(float),
        }
    )
    # 결측치/이상치 주입
    df.loc[::10, "hour_bef_ozone"] = np.nan
    df.loc[3, "hour_bef_pm10"] = 5000.0
    return df
