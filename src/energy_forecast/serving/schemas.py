"""Pydantic request and response schemas for the forecasting REST API."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field, field_validator


class HistoryPoint(BaseModel):
    utc_timestamp: datetime
    load_mw: float = Field(..., ge=10_000.0, le=120_000.0)
    temperature_c: float = Field(..., ge=-40.0, le=50.0)
    radiation_direct_wm2: float = Field(0.0, ge=0.0, le=1500.0)
    radiation_diffuse_wm2: float = Field(0.0, ge=0.0, le=1500.0)


class WeatherForecastPoint(BaseModel):
    utc_timestamp: datetime
    temperature_c: float = Field(..., ge=-40.0, le=50.0)
    radiation_direct_wm2: float = Field(0.0, ge=0.0, le=1500.0)
    radiation_diffuse_wm2: float = Field(0.0, ge=0.0, le=1500.0)


class PredictRequest(BaseModel):
    """Day-ahead prediction request (up to 24 future hours).

    If `history` is omitted, the service attempts to load the preceding 336+ hours
    from the local processed dataset (useful for backtesting/demo calls).
    """

    weather_forecast: list[WeatherForecastPoint] = Field(..., min_length=1, max_length=24)
    history: list[HistoryPoint] | None = Field(
        default=None,
        description="Optional preceding >=336 hourly records of load & weather.",
    )

    @field_validator("weather_forecast")
    @classmethod
    def check_unique_timestamps(cls, v: list[WeatherForecastPoint]) -> list[WeatherForecastPoint]:
        ts = [p.utc_timestamp for p in v]
        if len(ts) != len(set(ts)):
            raise ValueError("weather_forecast contains duplicate timestamps.")
        return v


class ForecastPointResponse(BaseModel):
    utc_timestamp: datetime
    pred_mw: float
    pred_p10_mw: float
    pred_p50_mw: float
    pred_p90_mw: float


class PredictResponse(BaseModel):
    champion_model: str
    horizon_hours: int
    inference_latency_ms: float
    forecasts: list[ForecastPointResponse]


class HealthResponse(BaseModel):
    status: str
    champion_model: str
    n_features: int
    test_mae_mw: float | None = None
    test_mape_pct: float | None = None


class LiveMonitorSummary(BaseModel):
    window_hours: int
    mae_mw: float
    rmse_mw: float
    mape_pct: float
    bias_mw: float
    coverage_80_pct: float


class LivePredictResponse(BaseModel):
    champion_model: str
    horizon_hours: int
    inference_latency_ms: float
    fetched_at_utc: str
    latest_actual_utc: str
    latest_actual_load_mw: float
    latest_renewable_share_pct: float | None = None
    source_load: str
    source_weather: str
    live_monitor_48h: LiveMonitorSummary | None = None
    forecasts: list[ForecastPointResponse]
