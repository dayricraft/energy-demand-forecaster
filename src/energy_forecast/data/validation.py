"""Schema and domain validation checks for hourly energy & weather data."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

REQUIRED_COLUMNS = (
    "load_mw",
    "tso_forecast_mw",
    "temperature_c",
    "radiation_direct_wm2",
    "radiation_diffuse_wm2",
)


@dataclass(frozen=True)
class ValidationReport:
    n_rows: int
    start_utc: str
    end_utc: str
    missing_counts: dict[str, int]
    passed: bool
    issues: list[str]


def validate_hourly_dataset(df: pd.DataFrame) -> ValidationReport:
    """Validate schema, temporal continuity, nulls, and physical bounds."""
    issues: list[str] = []

    if not isinstance(df.index, pd.DatetimeIndex):
        issues.append("Index must be a pandas DatetimeIndex.")
    else:
        if df.index.tz is None:
            issues.append("DatetimeIndex must be timezone-aware (UTC).")
        if not df.index.is_monotonic_increasing:
            issues.append("DatetimeIndex must be strictly monotonically increasing.")
        if df.index.has_duplicates:
            issues.append(f"DatetimeIndex contains {int(df.index.duplicated().sum())} duplicates.")
        diffs = df.index.to_series().diff().dropna()
        non_hourly = int((diffs != pd.Timedelta(hours=1)).sum())
        if non_hourly > 0:
            issues.append(f"Found {non_hourly} non-hourly timestamp gaps.")

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        issues.append(f"Missing required columns: {missing_cols}")

    missing_counts = {col: int(df[col].isna().sum()) for col in df.columns}
    for col in ("load_mw", "temperature_c", "radiation_direct_wm2", "radiation_diffuse_wm2"):
        if col in df.columns and missing_counts[col] > 0:
            issues.append(f"Column '{col}' contains {missing_counts[col]} missing values.")

    if "load_mw" in df.columns and not df["load_mw"].isna().all():
        min_load, max_load = float(df["load_mw"].min()), float(df["load_mw"].max())
        if min_load < 15_000.0 or max_load > 100_000.0:
            issues.append(
                f"load_mw out of expected German grid bounds [15000, 100000]: "
                f"min={min_load:.1f}, max={max_load:.1f}"
            )

    if "temperature_c" in df.columns and not df["temperature_c"].isna().all():
        min_t, max_t = float(df["temperature_c"].min()), float(df["temperature_c"].max())
        if min_t < -35.0 or max_t > 45.0:
            issues.append(
                f"temperature_c out of plausible bounds [-35, 45]: min={min_t:.1f}, max={max_t:.1f}"
            )

    for rad_col in ("radiation_direct_wm2", "radiation_diffuse_wm2"):
        if rad_col in df.columns and float(df[rad_col].min()) < 0.0:
            issues.append(f"{rad_col} contains negative values.")

    return ValidationReport(
        n_rows=len(df),
        start_utc=str(df.index.min()) if len(df) else "",
        end_utc=str(df.index.max()) if len(df) else "",
        missing_counts=missing_counts,
        passed=len(issues) == 0,
        issues=issues,
    )
