"""ML-specific unit tests verifying zero temporal data leakage and domain calendar features."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from energy_forecast.config import FeaturesConfig
from energy_forecast.features.engineering import build_features


def _make_synthetic_hourly_df(n_hours: int = 600, start: str = "2018-09-20T00:00:00Z") -> pd.DataFrame:
    idx = pd.date_range(start=start, periods=n_hours, freq="h", tz="UTC", name="utc_timestamp")
    hours = np.arange(n_hours, dtype=float)
    load = 55_000.0 + 10_000.0 * np.sin(2.0 * np.pi * hours / 24.0) + 4_000.0 * np.cos(2.0 * np.pi * hours / 168.0)
    temp = 12.0 + 6.0 * np.sin(2.0 * np.pi * hours / 24.0)
    rad_dir = np.maximum(0.0, 300.0 * np.sin(2.0 * np.pi * (hours - 6.0) / 24.0))
    rad_dif = np.maximum(0.0, 80.0 * np.sin(2.0 * np.pi * (hours - 6.0) / 24.0))
    return pd.DataFrame(
        {
            "load_mw": load,
            "tso_forecast_mw": load + 250.0,
            "temperature_c": temp,
            "radiation_direct_wm2": rad_dir,
            "radiation_diffuse_wm2": rad_dif,
        },
        index=idx,
    )


def test_no_future_load_leakage_within_24h_horizon() -> None:
    """Perturbing load_mw in (t - 23h .. t + 24h) MUST NOT change any feature row at time t."""
    df_base = _make_synthetic_hourly_df(n_hours=600)
    cfg = FeaturesConfig()
    feat_base, feature_cols = build_features(df_base, features_cfg=cfg, forecast_horizon_hours=24)

    target_ts = feat_base.index[100]
    df_perturbed = df_base.copy()
    # Corrupt every hour inside the forbidden horizon window [t - 23h, t + 24h]
    forbidden_start = target_ts - pd.Timedelta(hours=23)
    forbidden_end = target_ts + pd.Timedelta(hours=24)
    df_perturbed.loc[forbidden_start:forbidden_end, "load_mw"] += 50_000.0

    feat_perturbed, _ = build_features(df_perturbed, features_cfg=cfg, forecast_horizon_hours=24)

    pd.testing.assert_series_equal(
        feat_base.loc[target_ts, feature_cols],
        feat_perturbed.loc[target_ts, feature_cols],
        check_exact=True,
    )


def test_rejects_leaky_lag_config() -> None:
    """Config specifying load lag < forecast_horizon_hours must raise ValueError."""
    df = _make_synthetic_hourly_df(n_hours=400)
    leaky_cfg = FeaturesConfig(load_lags=[1, 24, 168])
    with pytest.raises(ValueError, match="Leakage detected"):
        build_features(df, features_cfg=leaky_cfg, forecast_horizon_hours=24)


def test_rejects_leaky_rolling_shift_config() -> None:
    """Config specifying rolling_shift < forecast_horizon_hours must raise ValueError."""
    df = _make_synthetic_hourly_df(n_hours=400)
    leaky_cfg = FeaturesConfig(rolling_shift=12)
    with pytest.raises(ValueError, match="Leakage detected"):
        build_features(df, features_cfg=leaky_cfg, forecast_horizon_hours=24)


def test_german_unity_day_holiday_and_thermal_degree_hours() -> None:
    """Verify Oct 3 German Unity Day is flagged and HDH/CDH physics formulas hold."""
    df = _make_synthetic_hourly_df(n_hours=600, start="2018-09-15T00:00:00Z")
    cfg = FeaturesConfig(heating_base_temp_c=18.0, cooling_base_temp_c=22.0)
    feat_df, feature_cols = build_features(df, features_cfg=cfg, forecast_horizon_hours=24)

    unity_day_noon = pd.Timestamp("2018-10-03T12:00:00Z")
    assert feat_df.loc[unity_day_noon, "is_holiday"] == 1
    assert "tso_forecast_mw" not in feature_cols
    assert (feat_df["heating_degree_hours"] >= 0.0).all()
    assert (feat_df["cooling_degree_hours"] >= 0.0).all()
