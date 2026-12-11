"""pandera 기반 원천 데이터 스키마 (Dacon 따릉이 / Kaggle Bike Sharing Demand)."""

from __future__ import annotations

import pandera as pa
from pandera import Check, Column

DDARUNG_SCHEMA = pa.DataFrameSchema(
    {
        "hour": Column(int, Check.in_range(0, 23)),
        "hour_bef_temperature": Column(float, Check.in_range(-30, 50), nullable=True),
        "hour_bef_precipitation": Column(float, Check.isin([0.0, 1.0]), nullable=True),
        "hour_bef_windspeed": Column(float, Check.ge(0), nullable=True),
        "hour_bef_humidity": Column(float, Check.in_range(0, 100), nullable=True),
        "hour_bef_visibility": Column(float, Check.ge(0), nullable=True),
        "hour_bef_ozone": Column(float, Check.ge(0), nullable=True),
        "hour_bef_pm10": Column(float, Check.ge(0), nullable=True),
        "hour_bef_pm2.5": Column(float, Check.ge(0), nullable=True),
        "count": Column(float, Check.ge(0), required=False),
    },
    coerce=True,
    strict=False,
)

BIKE_SCHEMA = pa.DataFrameSchema(
    {
        "datetime": Column("datetime64[ns]"),
        "season": Column(int, Check.isin([1, 2, 3, 4])),
        "holiday": Column(int, Check.isin([0, 1])),
        "workingday": Column(int, Check.isin([0, 1])),
        "weather": Column(int, Check.isin([1, 2, 3, 4])),
        "temp": Column(float),
        "atemp": Column(float),
        "humidity": Column(float, Check.in_range(0, 100)),
        "windspeed": Column(float, Check.ge(0)),
        "count": Column(float, Check.ge(0), required=False),
    },
    coerce=True,
    strict=False,
)

SCHEMAS: dict[str, pa.DataFrameSchema] = {"ddarung": DDARUNG_SCHEMA, "bike": BIKE_SCHEMA}


def get_schema(dataset: str) -> pa.DataFrameSchema:
    try:
        return SCHEMAS[dataset]
    except KeyError as exc:
        raise ValueError(f"지원하지 않는 데이터셋입니다: {dataset}") from exc
