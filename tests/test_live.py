"""Unit tests for live data parsers (Energy-Charts & Open-Meteo) and GET /predict/live."""

from __future__ import annotations

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from energy_forecast.config import FeaturesConfig
from energy_forecast.data.live import (
    LiveForecastInputs,
    parse_energy_charts_payload,
    parse_open_meteo_payload,
)
from energy_forecast.features.engineering import build_features
from energy_forecast.models.predict import ChampionBundle
from energy_forecast.serving.api import create_app


class _ConstantModel:
    def __init__(self, value: float) -> None:
        self.value = value

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), self.value, dtype=float)


def test_parse_energy_charts_resamples_15min_to_hourly() -> None:
    # 8 quarters = 2 full UTC hours
    ts = pd.date_range("2026-12-01T00:00:00Z", periods=8, freq="15min", tz="UTC")
    payload = {
        "unix_seconds": [int(t.timestamp()) for t in ts],
        "production_types": [
            {"name": "Load", "data": [50_000, 52_000, 54_000, 56_000, 60_000, 60_000, 60_000, 60_000]},
            {"name": "Renewable share of load", "data": [40.0] * 8},
        ],
    }
    df = parse_energy_charts_payload(payload)
    assert len(df) == 2
    assert df.index.tz is not None
    assert df.iloc[0]["load_mw"] == 53_000.0
    assert df.iloc[1]["load_mw"] == 60_000.0
    assert df.iloc[0]["renewable_share_pct"] == 40.0


def test_parse_open_meteo_weighted_multi_city() -> None:
    times = ["2026-12-01T00:00", "2026-12-01T01:00"]
    payload = [
        {
            "hourly": {
                "time": times,
                "temperature_2m": [0.0, 2.0],
                "direct_radiation": [100.0, -5.0],
                "diffuse_radiation": [20.0, 10.0],
            }
        },
        {
            "hourly": {
                "time": times,
                "temperature_2m": [10.0, 12.0],
                "direct_radiation": [200.0, 40.0],
                "diffuse_radiation": [40.0, 30.0],
            }
        },
    ]
    df = parse_open_meteo_payload(payload, weights=[0.25, 0.75])
    assert len(df) == 2
    assert np.isclose(df.iloc[0]["temperature_c"], 7.5)
    assert np.isclose(df.iloc[0]["radiation_direct_wm2"], 175.0)
    assert (df["radiation_direct_wm2"] >= 0.0).all()


def test_predict_live_endpoint_with_injected_provider() -> None:
    hist_idx = pd.date_range("2026-11-12T00:00:00Z", periods=420, freq="h", tz="UTC", name="utc_timestamp")
    history_df = pd.DataFrame(
        {
            "load_mw": np.full(420, 62_000.0),
            "temperature_c": np.full(420, 4.0),
            "radiation_direct_wm2": np.full(420, 50.0),
            "radiation_diffuse_wm2": np.full(420, 25.0),
            "renewable_share_pct": np.full(420, 48.0),
        },
        index=hist_idx,
    )
    future_idx = pd.date_range(
        hist_idx.max() + pd.Timedelta(hours=1),
        periods=24,
        freq="h",
        tz="UTC",
        name="utc_timestamp",
    )
    future_weather_df = pd.DataFrame(
        {
            "temperature_c": np.full(24, 3.5),
            "radiation_direct_wm2": np.full(24, 40.0),
            "radiation_diffuse_wm2": np.full(24, 20.0),
        },
        index=future_idx,
    )
    _, feature_cols = build_features(history_df, features_cfg=FeaturesConfig(), forecast_horizon_hours=24)
    bundle = ChampionBundle(
        champion_name="mock_xgb",
        feature_cols=feature_cols,
        point_model=_ConstantModel(63_000.0),
        quantile_models={
            0.1: _ConstantModel(61_000.0),
            0.5: _ConstantModel(63_000.0),
            0.9: _ConstantModel(65_000.0),
        },
        metadata={"champion_name": "mock_xgb"},
        cqr_margin_mw=500.0,
    )

    def _provider(horizon: int, backtest: int) -> LiveForecastInputs:
        return LiveForecastInputs(
            history_df=history_df,
            future_weather_df=future_weather_df.iloc[:horizon],
            backtest_history_df=history_df.iloc[:-backtest],
            backtest_actual_df=history_df.iloc[-backtest:],
            metadata={
                "fetched_at_utc": "2026-12-02T10:00:00+00:00",
                "source_load": "mock-energy-charts",
                "source_weather": "mock-open-meteo",
                "history_hours": len(history_df),
                "latest_actual_utc": hist_idx.max().isoformat(),
                "latest_actual_load_mw": 62_000.0,
                "latest_renewable_share_pct": 48.0,
                "forecast_start_utc": future_idx.min().isoformat(),
                "forecast_end_utc": future_idx.max().isoformat(),
            },
        )

    app = create_app(bundle=bundle, reference_history=history_df, live_inputs_provider=_provider)
    with TestClient(app) as client:
        resp = client.get("/predict/live?horizon_hours=24&backtest_hours=48")
        assert resp.status_code == 200
        body = resp.json()
        assert body["horizon_hours"] == 24
        assert body["latest_renewable_share_pct"] == 48.0
        assert body["live_monitor_48h"]["window_hours"] == 48
        assert len(body["forecasts"]) == 24
        first = body["forecasts"][0]
        assert first["pred_p10_mw"] == 60_500.0
        assert first["pred_p90_mw"] == 65_500.0
