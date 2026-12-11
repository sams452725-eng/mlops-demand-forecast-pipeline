"""API 요청/응답 스키마 (따릉이 데이터 기준)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class DemandFeatures(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    hour: int = Field(..., ge=0, le=23)
    hour_bef_temperature: float | None = None
    hour_bef_precipitation: float | None = None
    hour_bef_windspeed: float | None = None
    hour_bef_humidity: float | None = None
    hour_bef_visibility: float | None = None
    hour_bef_ozone: float | None = None
    hour_bef_pm10: float | None = None
    hour_bef_pm25: float | None = Field(None, alias="hour_bef_pm2.5")


class PredictRequest(BaseModel):
    instances: list[DemandFeatures] = Field(..., min_length=1, max_length=1000)


class PredictResponse(BaseModel):
    predictions: list[float]
    model_version: str
