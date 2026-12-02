"""Reproducible ingestion pipeline for Open Power System Data (OPSD) Germany load & weather."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd
import requests

from energy_forecast.config import AppConfig, get_project_root, load_config
from energy_forecast.data.validation import validate_hourly_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

TIME_SERIES_COLUMN_MAP = {
    "utc_timestamp": "utc_timestamp",
    "DE_load_actual_entsoe_transparency": "load_mw",
    "DE_load_forecast_entsoe_transparency": "tso_forecast_mw",
    "DE_solar_generation_actual": "solar_generation_mw",
    "DE_wind_generation_actual": "wind_generation_mw",
}

WEATHER_COLUMN_MAP = {
    "utc_timestamp": "utc_timestamp",
    "DE_temperature": "temperature_c",
    "DE_radiation_direct_horizontal": "radiation_direct_wm2",
    "DE_radiation_diffuse_horizontal": "radiation_diffuse_wm2",
}


def download_file(url: str, destination: Path, force: bool = False) -> Path:
    """Stream-download a file with caching unless force=True."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0 and not force:
        logger.info("Using cached raw file: %s (%.1f MB)", destination.name, destination.stat().st_size / 1e6)
        return destination

    logger.info("Downloading %s -> %s", url, destination)
    tmp_path = destination.with_suffix(destination.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        total_bytes = int(response.headers.get("Content-Length", 0))
        downloaded = 0
        next_log_mb = 25
        with tmp_path.open("wb") as fh:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                fh.write(chunk)
                downloaded += len(chunk)
                if downloaded / 1e6 >= next_log_mb:
                    if total_bytes:
                        pct = 100.0 * downloaded / total_bytes
                        logger.info("  %s: %.1f / %.1f MB (%.0f%%)", destination.name, downloaded / 1e6, total_bytes / 1e6, pct)
                    next_log_mb += 25
    tmp_path.replace(destination)
    logger.info("Saved %s (%.1f MB)", destination.name, destination.stat().st_size / 1e6)
    return destination


def load_and_merge_opsd(
    time_series_csv: Path,
    weather_csv: Path,
    start_date: str,
    end_date: str,
) -> tuple[pd.DataFrame, dict]:
    """Load Germany columns from OPSD CSVs, align on hourly UTC grid, and audit cleaning."""
    logger.info("Reading Germany load & generation columns from %s", time_series_csv.name)
    ts_df = pd.read_csv(
        time_series_csv,
        usecols=list(TIME_SERIES_COLUMN_MAP.keys()),
    ).rename(columns=TIME_SERIES_COLUMN_MAP)
    ts_df["utc_timestamp"] = pd.to_datetime(ts_df["utc_timestamp"], utc=True)
    ts_df = ts_df.set_index("utc_timestamp").sort_index()

    logger.info("Reading Germany weather columns from %s", weather_csv.name)
    weather_df = pd.read_csv(
        weather_csv,
        usecols=list(WEATHER_COLUMN_MAP.keys()),
    ).rename(columns=WEATHER_COLUMN_MAP)
    weather_df["utc_timestamp"] = pd.to_datetime(weather_df["utc_timestamp"], utc=True)
    weather_df = weather_df.set_index("utc_timestamp").sort_index()

    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)
    full_grid = pd.date_range(start=start_ts, end=end_ts, freq="h", tz="UTC", name="utc_timestamp")

    merged = pd.DataFrame(index=full_grid).join(ts_df, how="left").join(weather_df, how="left")

    raw_missing = {col: int(merged[col].isna().sum()) for col in merged.columns}
    missing_load_timestamps = [str(ts) for ts in merged.index[merged["load_mw"].isna()]]
    logger.info("Raw missing values within [%s, %s]: %s", start_date, end_date, raw_missing)

    # Drop leading rows where target has not started yet (e.g., 2015-01-01T00:00Z if unavailable)
    first_valid_load = merged["load_mw"].first_valid_index()
    last_valid_load = merged["load_mw"].last_valid_index()
    trimmed_leading = int((merged.index < first_valid_load).sum()) if first_valid_load is not None else 0
    trimmed_trailing = int((merged.index > last_valid_load).sum()) if last_valid_load is not None else 0
    merged = merged.loc[first_valid_load:last_valid_load].copy()

    # Interpolate isolated interior gaps (<= 6h) for continuous physical series
    interpolated_counts: dict[str, int] = {}
    for col in ("load_mw", "tso_forecast_mw", "temperature_c", "radiation_direct_wm2", "radiation_diffuse_wm2"):
        before = int(merged[col].isna().sum())
        if before > 0:
            merged[col] = merged[col].interpolate(method="time", limit=6)
        after = int(merged[col].isna().sum())
        interpolated_counts[col] = before - after

    # Retain EDA renewable columns with safe small-gap interpolation
    for col in ("solar_generation_mw", "wind_generation_mw"):
        before = int(merged[col].isna().sum())
        if before > 0:
            merged[col] = merged[col].interpolate(method="time", limit=6)
        interpolated_counts[col] = before - int(merged[col].isna().sum())

    # Physical clipping for radiation after interpolation
    for rad_col in ("radiation_direct_wm2", "radiation_diffuse_wm2"):
        merged[rad_col] = merged[rad_col].clip(lower=0.0)

    audit = {
        "requested_start_utc": start_date,
        "requested_end_utc": end_date,
        "actual_start_utc": str(merged.index.min()),
        "actual_end_utc": str(merged.index.max()),
        "n_rows": len(merged),
        "trimmed_leading_rows": trimmed_leading,
        "trimmed_trailing_rows": trimmed_trailing,
        "raw_missing_counts": raw_missing,
        "raw_missing_load_timestamps": missing_load_timestamps[:20],
        "interpolated_counts": interpolated_counts,
        "remaining_missing_counts": {col: int(merged[col].isna().sum()) for col in merged.columns},
    }
    return merged, audit


def run_ingestion(config: AppConfig, force_download: bool = False) -> Path:
    """Execute full download, merge, validation, and Parquet export."""
    root = get_project_root()
    raw_dir = root / config.data.raw_dir
    processed_path = root / config.data.processed_path
    report_path = root / config.artifacts.reports_dir / "data_quality.json"

    ts_csv = download_file(
        config.data.opsd_time_series_url,
        raw_dir / "time_series_60min_singleindex.csv",
        force=force_download,
    )
    weather_csv = download_file(
        config.data.opsd_weather_url,
        raw_dir / "weather_data.csv",
        force=force_download,
    )

    df, audit = load_and_merge_opsd(
        time_series_csv=ts_csv,
        weather_csv=weather_csv,
        start_date=config.data.start_date,
        end_date=config.data.end_date,
    )

    report = validate_hourly_dataset(df)
    audit["validation_passed"] = report.passed
    audit["validation_issues"] = report.issues

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(audit, fh, indent=2)

    if not report.passed:
        raise ValueError(f"Dataset validation failed: {report.issues}")

    processed_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(processed_path, engine="pyarrow")
    logger.info(
        "Validated and saved %d hourly rows (%s -> %s) to %s (%.2f MB)",
        len(df),
        df.index.min(),
        df.index.max(),
        processed_path,
        processed_path.stat().st_size / 1e6,
    )
    return processed_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest OPSD Germany load and weather data.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument("--force", action="store_true", help="Force re-downloading raw CSV files.")
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_ingestion(cfg, force_download=args.force)


if __name__ == "__main__":
    main()
