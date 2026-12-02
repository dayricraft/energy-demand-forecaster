"""FastAPI endpoint tests using an injected lightweight bundle fixture."""

from __future__ import annotations

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from energy_forecast.config import FeaturesConfig
from energy_forecast.features.engineering import build_features
from energy_forecast.models.predict import ChampionBundle
from energy_forecast.serving.api import create_app


class _ConstantModel:
    def __init__(self, value: float) -> None:
        self.value = value

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), self.value, dtype=float)


def _make_fixture_history() -> pd.DataFrame:
    idx = pd.date_range("2019-06-01T00:00:00Z", periods=450, freq="h", tz="UTC")
    return pd.DataFrame(
        {
            "load_mw": np.full(450, 52_000.0),
            "tso_forecast_mw": np.full(450, 52_100.0),
            "temperature_c": np.full(450, 19.0),
            "radiation_direct_wm2": np.full(450, 120.0),
            "radiation_diffuse_wm2": np.full(450, 40.0),
        },
        index=idx,
    )


def _make_mock_bundle(feature_cols: list[str]) -> ChampionBundle:
    return ChampionBundle(
        champion_name="mock_lightgbm",
        feature_cols=feature_cols,
        point_model=_ConstantModel(53_000.0),
        quantile_models={
            0.1: _ConstantModel(51_000.0),
            0.5: _ConstantModel(53_000.0),
            0.9: _ConstantModel(55_000.0),
        },
        metadata={
            "champion_name": "mock_lightgbm",
            "n_features": len(feature_cols),
            "test_metrics": {"mae_mw": 950.0, "mape_pct": 1.8},
        },
        cqr_margin_mw=500.0,
    )


def test_health_and_predict_endpoints() -> None:
    history = _make_fixture_history()
    _, feature_cols = build_features(history, features_cfg=FeaturesConfig(), forecast_horizon_hours=24)
    app = create_app(bundle=_make_mock_bundle(feature_cols), reference_history=history)

    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "ok"
        assert health_resp.json()["champion_model"] == "mock_lightgbm"

        next_start = history.index.max() + pd.Timedelta(hours=1)
        payload = {
            "weather_forecast": [
                {
                    "utc_timestamp": (next_start + pd.Timedelta(hours=h)).isoformat(),
                    "temperature_c": 20.0 + 0.2 * h,
                    "radiation_direct_wm2": 100.0,
                    "radiation_diffuse_wm2": 30.0,
                }
                for h in range(24)
            ]
        }
        pred_resp = client.post("/predict", json=payload)
        assert pred_resp.status_code == 200
        body = pred_resp.json()
        assert body["horizon_hours"] == 24
        assert len(body["forecasts"]) == 24
        first = body["forecasts"][0]
        assert first["pred_p10_mw"] == 50_500.0
        assert first["pred_p50_mw"] == 53_000.0
        assert first["pred_p90_mw"] == 55_500.0
        assert first["pred_p10_mw"] <= first["pred_p50_mw"] <= first["pred_p90_mw"]
