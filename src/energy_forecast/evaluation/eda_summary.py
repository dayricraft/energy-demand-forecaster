"""Compute quantitative EDA, seasonality, and stationarity diagnostics on processed OPSD data."""

from __future__ import annotations

import json
import logging

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.tsa.stattools import adfuller

from energy_forecast.config import get_project_root, load_config

matplotlib.use("Agg")
sns.set_theme(style="whitegrid", context="talk", palette="deep")

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def run_eda_diagnostics() -> dict:
    """Compute summary statistics, ADF stationarity tests, and EDA overview chart."""
    root = get_project_root()
    cfg = load_config()
    df = pd.read_parquet(root / cfg.data.processed_path)
    local_idx = df.index.tz_convert(cfg.project.timezone)
    df_local = df.copy()
    df_local["hour_local"] = local_idx.hour
    df_local["day_of_week"] = local_idx.dayofweek
    df_local["month"] = local_idx.month
    df_local["is_weekend"] = (local_idx.dayofweek >= 5).astype(int)

    # Augmented Dickey-Fuller test on daily-mean load (fast & statistically crisp) and hourly subsample
    daily_load = df["load_mw"].resample("D").mean().dropna()
    adf_daily = adfuller(daily_load, autolag="AIC")
    adf_diff7 = adfuller(daily_load.diff(7).dropna(), autolag="AIC")

    weekday_mean = float(df_local.loc[df_local["is_weekend"] == 0, "load_mw"].mean())
    weekend_mean = float(df_local.loc[df_local["is_weekend"] == 1, "load_mw"].mean())
    winter_mean = float(df_local.loc[df_local["month"].isin([12, 1, 2]), "load_mw"].mean())
    summer_mean = float(df_local.loc[df_local["month"].isin([6, 7, 8]), "load_mw"].mean())
    hourly_profile = df_local.groupby("hour_local")["load_mw"].mean()

    stats = {
        "n_hours": int(len(df)),
        "start_utc": str(df.index.min()),
        "end_utc": str(df.index.max()),
        "load_mw_summary": {
            "mean": round(float(df["load_mw"].mean()), 1),
            "std": round(float(df["load_mw"].std()), 1),
            "min": round(float(df["load_mw"].min()), 1),
            "median": round(float(df["load_mw"].median()), 1),
            "max": round(float(df["load_mw"].max()), 1),
        },
        "temperature_c_summary": {
            "mean": round(float(df["temperature_c"].mean()), 2),
            "min": round(float(df["temperature_c"].min()), 2),
            "max": round(float(df["temperature_c"].max()), 2),
        },
        "seasonality": {
            "weekday_mean_mw": round(weekday_mean, 1),
            "weekend_mean_mw": round(weekend_mean, 1),
            "weekend_drop_pct": round((1.0 - weekend_mean / weekday_mean) * 100.0, 2),
            "winter_mean_mw": round(winter_mean, 1),
            "summer_mean_mw": round(summer_mean, 1),
            "winter_vs_summer_lift_pct": round((winter_mean / summer_mean - 1.0) * 100.0, 2),
            "peak_hour_local": int(hourly_profile.idxmax()),
            "peak_hour_mean_mw": round(float(hourly_profile.max()), 1),
            "trough_hour_local": int(hourly_profile.idxmin()),
            "trough_hour_mean_mw": round(float(hourly_profile.min()), 1),
        },
        "stationarity_adf_daily_load": {
            "adf_statistic": round(float(adf_daily[0]), 4),
            "p_value": round(float(adf_daily[1]), 6),
            "critical_5pct": round(float(adf_daily[4]["5%"]), 4),
            "is_stationary_5pct": bool(adf_daily[1] < 0.05),
        },
        "stationarity_adf_daily_diff7": {
            "adf_statistic": round(float(adf_diff7[0]), 4),
            "p_value": round(float(adf_diff7[1]), 6),
            "critical_5pct": round(float(adf_diff7[4]["5%"]), 4),
            "is_stationary_5pct": bool(adf_diff7[1] < 0.05),
        },
        "temp_load_pearson_corr": round(float(df["temperature_c"].corr(df["load_mw"])), 4),
    }

    reports_dir = root / cfg.artifacts.reports_dir
    figures_dir = root / cfg.artifacts.figures_dir
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    with (reports_dir / "eda_stats.json").open("w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)

    # Save 3-panel EDA overview figure
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))

    # Panel 1: Weekly-mean load + chronological splits
    weekly = df["load_mw"].resample("W").mean()
    axes[0].plot(weekly.index, weekly.values, color="#1f77b4", linewidth=1.8)
    axes[0].axvline(pd.Timestamp(cfg.splits.val_start), color="#ff7f0e", linestyle="--", linewidth=1.8, label="Val Start (2018)")
    axes[0].axvline(pd.Timestamp(cfg.splits.test_start), color="#d62728", linestyle="--", linewidth=1.8, label="Test Start (2019)")
    axes[0].set_title("Weekly Mean Load & Chronological Splits", fontweight="bold")
    axes[0].set_ylabel("Load (MW)")
    axes[0].legend(fontsize=9)

    # Panel 2: Diurnal profile Weekday vs Weekend
    prof = df_local.groupby(["hour_local", "is_weekend"])["load_mw"].mean().unstack()
    axes[1].plot(prof.index, prof[0], marker="o", linewidth=2.2, label="Weekday", color="#1f77b4")
    axes[1].plot(prof.index, prof[1], marker="s", linewidth=2.2, label="Weekend", color="#ff7f0e")
    axes[1].set_title("Average Diurnal Demand Profile (CET/CEST)", fontweight="bold")
    axes[1].set_xlabel("Local Hour of Day")
    axes[1].set_ylabel("Mean Load (MW)")
    axes[1].set_xticks(range(0, 24, 3))
    axes[1].legend(fontsize=10)

    # Panel 3: Temperature vs Load non-linear curve (weekday midday hours to isolate thermal effect)
    midday = df_local[(df_local["is_weekend"] == 0) & (df_local["hour_local"].between(10, 15))]
    axes[2].scatter(midday["temperature_c"], midday["load_mw"], alpha=0.12, s=10, color="#4c78a8")
    bins = pd.cut(midday["temperature_c"], bins=np.linspace(-10, 34, 23))
    binned = midday.groupby(bins, observed=True).agg(temp=("temperature_c", "mean"), load=("load_mw", "mean"))
    axes[2].plot(binned["temp"], binned["load"], color="#d62728", linewidth=2.5, marker="o", label="Binned Mean")
    axes[2].set_title("Weekday Midday Load vs. Temperature", fontweight="bold")
    axes[2].set_xlabel("Germany Temperature (°C)")
    axes[2].set_ylabel("Load (MW)")
    axes[2].legend(fontsize=10)

    fig.suptitle("Germany Electricity Demand (OPSD 2015–2019): Exploratory Overview", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(figures_dir / "eda_overview.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    logger.info("Saved EDA stats and overview figure to %s", figures_dir / "eda_overview.png")
    return stats


if __name__ == "__main__":
    print(json.dumps(run_eda_diagnostics(), indent=2))
