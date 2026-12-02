"""Leak-free temporal, calendar, holiday, and weather feature engineering."""

from __future__ import annotations

import holidays
import numpy as np
import pandas as pd

from energy_forecast.config import FeaturesConfig


def get_german_holidays(years: list[int]) -> set[pd.Timestamp]:
    """Return a set of normalized date objects for German public holidays."""
    de_holidays = holidays.country_holidays("DE", years=years)
    return set(de_holidays.keys())


def build_features(
    df: pd.DataFrame,
    features_cfg: FeaturesConfig,
    timezone: str = "Europe/Berlin",
    forecast_horizon_hours: int = 24,
    dropna_lags: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Build strictly causal day-ahead features from an hourly UTC DataFrame.

    Every load-derived lag and rolling window is shifted by at least
    `forecast_horizon_hours` (default 24h) so row `t` never accesses target
    values after `t - forecast_horizon_hours`.
    """
    if min(features_cfg.load_lags) < forecast_horizon_hours:
        raise ValueError(
            f"Leakage detected in config: min load_lag ({min(features_cfg.load_lags)}h) "
            f"< forecast_horizon_hours ({forecast_horizon_hours}h)."
        )
    if features_cfg.rolling_shift < forecast_horizon_hours:
        raise ValueError(
            f"Leakage detected in config: rolling_shift ({features_cfg.rolling_shift}h) "
            f"< forecast_horizon_hours ({forecast_horizon_hours}h)."
        )

    out = df.copy()
    if not isinstance(out.index, pd.DatetimeIndex) or out.index.tz is None:
        raise ValueError("Input DataFrame must have a timezone-aware UTC DatetimeIndex.")

    # Convert to Germany local time (CET/CEST) for human activity schedules
    local_idx = out.index.tz_convert(timezone)

    out["hour_local"] = local_idx.hour.astype(np.int16)
    out["day_of_week"] = local_idx.dayofweek.astype(np.int16)
    out["day_of_year"] = local_idx.dayofyear.astype(np.int16)
    out["month"] = local_idx.month.astype(np.int16)
    out["is_weekend"] = (local_idx.dayofweek >= 5).astype(np.int8)

    # Cyclical encodings
    out["hour_sin"] = np.sin(2.0 * np.pi * out["hour_local"] / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * out["hour_local"] / 24.0)
    out["dow_sin"] = np.sin(2.0 * np.pi * out["day_of_week"] / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * out["day_of_week"] / 7.0)
    out["doy_sin"] = np.sin(2.0 * np.pi * out["day_of_year"] / 365.25)
    out["doy_cos"] = np.cos(2.0 * np.pi * out["day_of_year"] / 365.25)

    # German public holiday & bridge-day indicators
    years = sorted({int(y) for y in local_idx.year.unique()} | {int(local_idx.year.min()) - 1, int(local_idx.year.max()) + 1})
    holiday_dates = get_german_holidays(years)
    local_dates = pd.Series(local_idx.date, index=out.index)
    prev_dates = pd.Series((local_idx - pd.Timedelta(days=1)).date, index=out.index)
    next_dates = pd.Series((local_idx + pd.Timedelta(days=1)).date, index=out.index)

    out["is_holiday"] = local_dates.isin(holiday_dates).astype(np.int8)
    out["is_holiday_prev_day"] = prev_dates.isin(holiday_dates).astype(np.int8)
    out["is_holiday_next_day"] = next_dates.isin(holiday_dates).astype(np.int8)
    # Bridge day: Friday after Thursday holiday or Monday before Tuesday holiday
    out["is_bridge_day"] = (
        ((out["day_of_week"] == 4) & (out["is_holiday_prev_day"] == 1))
        | ((out["day_of_week"] == 0) & (out["is_holiday_next_day"] == 1))
    ).astype(np.int8)

    # Physics-informed weather features (assuming day-ahead NWP weather forecast)
    out["radiation_total_wm2"] = out["radiation_direct_wm2"] + out["radiation_diffuse_wm2"]
    out["heating_degree_hours"] = np.maximum(0.0, features_cfg.heating_base_temp_c - out["temperature_c"])
    out["cooling_degree_hours"] = np.maximum(0.0, out["temperature_c"] - features_cfg.cooling_base_temp_c)
    out["temp_rolling_mean_24h"] = out["temperature_c"].rolling(window=24, min_periods=24).mean()

    for lag in features_cfg.temperature_lags:
        out[f"temp_lag_{lag}h"] = out["temperature_c"].shift(lag)
    out["temp_diff_24h"] = out["temperature_c"] - out["temperature_c"].shift(24)

    # Strictly causal target lags (>= forecast_horizon_hours)
    for lag in features_cfg.load_lags:
        out[f"load_lag_{lag}h"] = out["load_mw"].shift(lag)

    shifted_load = out["load_mw"].shift(features_cfg.rolling_shift)
    for window in features_cfg.rolling_windows:
        out[f"load_rolling_mean_{window}h"] = shifted_load.rolling(window=window, min_periods=window).mean()
        out[f"load_rolling_std_{window}h"] = shifted_load.rolling(window=window, min_periods=window).std()
    out["load_rolling_min_24h"] = shifted_load.rolling(window=24, min_periods=24).min()
    out["load_rolling_max_24h"] = shifted_load.rolling(window=24, min_periods=24).max()

    if 24 in features_cfg.load_lags and 168 in features_cfg.load_lags:
        out["load_diff_24h_168h"] = out["load_lag_24h"] - out["load_lag_168h"]

    feature_cols = [
        "hour_local",
        "day_of_week",
        "day_of_year",
        "month",
        "is_weekend",
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "doy_sin",
        "doy_cos",
        "is_holiday",
        "is_holiday_prev_day",
        "is_holiday_next_day",
        "is_bridge_day",
        "temperature_c",
        "radiation_direct_wm2",
        "radiation_diffuse_wm2",
        "radiation_total_wm2",
        "heating_degree_hours",
        "cooling_degree_hours",
        "temp_rolling_mean_24h",
        *[f"temp_lag_{lag}h" for lag in features_cfg.temperature_lags],
        "temp_diff_24h",
        *[f"load_lag_{lag}h" for lag in features_cfg.load_lags],
        *[
            col
            for window in features_cfg.rolling_windows
            for col in (f"load_rolling_mean_{window}h", f"load_rolling_std_{window}h")
        ],
        "load_rolling_min_24h",
        "load_rolling_max_24h",
    ]
    if "load_diff_24h_168h" in out.columns:
        feature_cols.append("load_diff_24h_168h")

    if dropna_lags:
        out = out.dropna(subset=feature_cols + ["load_mw"]).copy()

    return out, feature_cols
