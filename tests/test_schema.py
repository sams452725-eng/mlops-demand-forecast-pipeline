from __future__ import annotations

from demand_forecast.data.validate import validate_frame


def test_valid_frame_passes(ddarung_df):
    report = validate_frame(ddarung_df, "ddarung")
    assert report["passed"]
    assert report["missing_ratio"]["hour_bef_ozone"] > 0


def test_invalid_hour_fails(ddarung_df):
    bad = ddarung_df.copy()
    bad.loc[0, "hour"] = 30
    report = validate_frame(bad, "ddarung")
    assert not report["passed"]
    assert report["errors"]
