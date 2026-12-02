"""Real-time data connector for Germany electricity load (Energy-Charts) and weather (Open-Meteo)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
import requests

ENERGY_CHARTS_URL = "https://api.energy-charts.info/public_power"
OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"

# Five major German population/industrial regions for a representative national weather average
GERMANY_WEATHER_NODES: list[tuple[str, float, float, float]] = [
    ("Berlin", 52.52, 13.405, 0.20),
    ("Munich", 48.1351, 11.582, 0.20),
    ("Hamburg", 53.5511, 9.9937, 0.15),
    ("Cologne", 50.9375, 6.9603, 0.25),
    ("Frankfurt", 50.1109, 8.6821, 0.20),
]


@dataclass(frozen=True)
class LiveForecastInputs:
    history_df: pd.DataFrame
    future_weather_df: pd.DataFrame
    backtest_history_df: pd.DataFrame
    backtest_actual_df: pd.DataFrame
    metadata: dict[str, Any]


def parse_energy_charts_payload(payload: dict[str, Any]) -> pd.DataFrame:
    """Parse Energy-Charts public_power JSON into an hourly UTC DataFrame."""
    unix_sec = payload.get("unix_seconds")
    prod_types = payload.get("production_types", [])
    if not unix_sec or not prod_types:
        raise ValueError("Energy-Charts payload missing 'unix_seconds' or 'production_types'.")

    series_map = {item.get("name"): item.get("data") for item in prod_types}
    if "Load" not in series_map:
        raise ValueError("Energy-Charts payload does not contain 'Load' series.")

    idx = pd.to_datetime(unix_sec, unit="s", utc=True).rename("utc_timestamp")
    raw = pd.DataFrame({"load_mw": pd.to_numeric(series_map["Load"], errors="coerce")}, index=idx)
    if "Renewable share of load" in series_map:
        raw["renewable_share_pct"] = pd.to_numeric(series_map["Renewable share of load"], errors="coerce")

    # Resample 15-minute native observations to hourly means on clean UTC hours
    hourly = raw.resample("h").mean()
    # Keep only hours with valid load (drop trailing incomplete/null hours)
    last_valid = hourly["load_mw"].last_valid_index()
    if last_valid is None:
        raise ValueError("Energy-Charts 'Load' series contains only null values.")
    hourly = hourly.loc[:last_valid].copy()

    # Fill isolated small interior gaps (<= 3h) without touching edges
    hourly["load_mw"] = hourly["load_mw"].interpolate(method="time", limit=3)
    if "renewable_share_pct" in hourly.columns:
        hourly["renewable_share_pct"] = hourly["renewable_share_pct"].interpolate(method="time", limit=3)

    return hourly.dropna(subset=["load_mw"])


def fetch_live_germany_load(days_back: int = 18, timeout: int = 20) -> pd.DataFrame:
    """Fetch recent real-time actual German electricity load from Fraunhofer ISE Energy-Charts."""
    now_utc = datetime.now(UTC)
    start_str = (now_utc - timedelta(days=days_back)).strftime("%Y-%m-%d")
    end_str = (now_utc + timedelta(days=1)).strftime("%Y-%m-%d")
    resp = requests.get(
        ENERGY_CHARTS_URL,
        params={"country": "de", "start": start_str, "end": end_str},
        timeout=timeout,
    )
    resp.raise_for_status()
    return parse_energy_charts_payload(resp.json())


def parse_open_meteo_payload(payload: dict[str, Any] | list[dict[str, Any]], weights: list[float] | None = None) -> pd.DataFrame:
    """Parse single-location or multi-location Open-Meteo hourly JSON into weighted UTC DataFrame."""
    items = payload if isinstance(payload, list) else [payload]
    if not items:
        raise ValueError("Empty Open-Meteo response.")

    if weights is None or len(weights) != len(items):
        norm_weights = np.full(len(items), 1.0 / len(items), dtype=float)
    else:
        w_arr = np.asarray(weights, dtype=float)
        norm_weights = w_arr / w_arr.sum()

    dfs: list[pd.DataFrame] = []
    for item in items:
        hourly = item.get("hourly", {})
        times = hourly.get("time")
        if not times:
            raise ValueError("Open-Meteo item missing 'hourly.time'.")
        idx = pd.to_datetime(times, utc=True).rename("utc_timestamp")
        dfs.append(
            pd.DataFrame(
                {
                    "temperature_c": pd.to_numeric(hourly["temperature_2m"], errors="coerce"),
                    "radiation_direct_wm2": np.maximum(0.0, pd.to_numeric(hourly["direct_radiation"], errors="coerce")),
                    "radiation_diffuse_wm2": np.maximum(0.0, pd.to_numeric(hourly["diffuse_radiation"], errors="coerce")),
                },
                index=idx,
            )
        )

    combined = sum(df * w for df, w in zip(dfs, norm_weights, strict=True))
    combined.index.name = "utc_timestamp"
    return combined.sort_index()


def fetch_live_germany_weather(past_days: int = 18, forecast_days: int = 3, timeout: int = 20) -> pd.DataFrame:
    """Fetch population-weighted German historical + forecasted hourly weather from Open-Meteo."""
    lats = ",".join(str(node[1]) for node in GERMANY_WEATHER_NODES)
    lons = ",".join(str(node[2]) for node in GERMANY_WEATHER_NODES)
    weights = [node[3] for node in GERMANY_WEATHER_NODES]

    resp = requests.get(
        OPEN_METEO_URL,
        params={
            "latitude": lats,
            "longitude": lons,
            "hourly": "temperature_2m,direct_radiation,diffuse_radiation",
            "past_days": past_days,
            "forecast_days": forecast_days,
            "timezone": "UTC",
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    return parse_open_meteo_payload(resp.json(), weights=weights)


def build_live_forecast_inputs(
    horizon_hours: int = 24,
    backtest_hours: int = 48,
    days_back: int = 19,
) -> LiveForecastInputs:
    """Fetch and align live German load + weather inputs for 24h forecast and recent live backtest."""
    load_df = fetch_live_germany_load(days_back=days_back)
    weather_df = fetch_live_germany_weather(past_days=days_back, forecast_days=3)

    # Align observed history up to the latest hour available in BOTH load and weather
    common_end = min(load_df.index.max(), weather_df.index.max())
    common_start = max(load_df.index.min(), weather_df.index.min())
    full_hist_grid = pd.date_range(start=common_start, end=common_end, freq="h", tz="UTC", name="utc_timestamp")

    history_df = pd.DataFrame(index=full_hist_grid).join(load_df, how="left").join(weather_df, how="left")
    for col in ("load_mw", "temperature_c", "radiation_direct_wm2", "radiation_diffuse_wm2"):
        history_df[col] = history_df[col].interpolate(method="time", limit=3)
    history_df = history_df.dropna(subset=["load_mw", "temperature_c", "radiation_direct_wm2", "radiation_diffuse_wm2"])

    if len(history_df) < 340:
        raise ValueError(
            f"Live history too short ({len(history_df)} hours); need at least 340 contiguous hours for 14-day lags."
        )

    latest_actual_utc = history_df.index.max()
    forecast_index = pd.date_range(
        start=latest_actual_utc + pd.Timedelta(hours=1),
        periods=horizon_hours,
        freq="h",
        tz="UTC",
        name="utc_timestamp",
    )
    future_weather_df = weather_df.reindex(forecast_index)[
        ["temperature_c", "radiation_direct_wm2", "radiation_diffuse_wm2"]
    ].copy()
    if future_weather_df.isna().any().any():
        raise ValueError("Open-Meteo weather forecast does not fully cover the next 24 hours.")

    # Prepare recent rolling live backtest window (up to `backtest_hours` ending at latest_actual_utc)
    max_bt = max(0, min(backtest_hours, len(history_df) - 340))
    if max_bt >= 24:
        bt_actual = history_df.iloc[-max_bt:].copy()
        bt_hist = history_df.iloc[: -max_bt].copy()
    else:
        bt_actual = history_df.iloc[0:0].copy()
        bt_hist = history_df.copy()

    latest_ren = (
        round(float(history_df["renewable_share_pct"].dropna().iloc[-1]), 1)
        if "renewable_share_pct" in history_df.columns and history_df["renewable_share_pct"].notna().any()
        else None
    )

    metadata = {
        "fetched_at_utc": datetime.now(UTC).isoformat(),
        "source_load": "Fraunhofer ISE Energy-Charts (Germany public_power)",
        "source_weather": "Open-Meteo Forecast API (5-city German weighted mean)",
        "history_hours": int(len(history_df)),
        "latest_actual_utc": latest_actual_utc.isoformat(),
        "latest_actual_load_mw": round(float(history_df.loc[latest_actual_utc, "load_mw"]), 1),
        "latest_renewable_share_pct": latest_ren,
        "forecast_start_utc": forecast_index.min().isoformat(),
        "forecast_end_utc": forecast_index.max().isoformat(),
    }

    return LiveForecastInputs(
        history_df=history_df,
        future_weather_df=future_weather_df,
        backtest_history_df=bt_hist,
        backtest_actual_df=bt_actual,
        metadata=metadata,
    )
