"""Evaluation metrics, walk-forward splits, bootstrap confidence intervals, and slice analysis."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def mape(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> float:
    """Mean Absolute Percentage Error in percent (%)."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs((yt - yp) / np.clip(np.abs(yt), 1e-6, None))) * 100.0)


def smape(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> float:
    """Symmetric Mean Absolute Percentage Error in percent (%)."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    denom = np.clip((np.abs(yt) + np.abs(yp)) / 2.0, 1e-6, None)
    return float(np.mean(np.abs(yt - yp) / denom) * 100.0)


def pinball_loss(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series, quantile: float) -> float:
    """Pinball (quantile) loss for a given quantile q in (0, 1)."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    diff = yt - yp
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1.0) * diff)))


def regression_metrics(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> dict[str, float]:
    """Compute core point-forecast regression metrics."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    return {
        "mae_mw": float(mean_absolute_error(yt, yp)),
        "rmse_mw": float(root_mean_squared_error(yt, yp)),
        "mape_pct": mape(yt, yp),
        "smape_pct": smape(yt, yp),
        "r2": float(r2_score(yt, yp)),
        "bias_mw": float(np.mean(yp - yt)),
    }


def quantile_interval_metrics(
    y_true: np.ndarray | pd.Series,
    y_p10: np.ndarray | pd.Series,
    y_p50: np.ndarray | pd.Series,
    y_p90: np.ndarray | pd.Series,
) -> dict[str, float]:
    """Evaluate 80% prediction interval (P10-P90) calibration, sharpness, and pinball losses."""
    yt = np.asarray(y_true, dtype=float)
    p10 = np.asarray(y_p10, dtype=float)
    p50 = np.asarray(y_p50, dtype=float)
    p90 = np.asarray(y_p90, dtype=float)
    coverage = float(np.mean((yt >= p10) & (yt <= p90)) * 100.0)
    width = float(np.mean(p90 - p10))
    return {
        "coverage_80_pct": coverage,
        "mean_interval_width_mw": width,
        "pinball_p10_mw": pinball_loss(yt, p10, 0.1),
        "pinball_p50_mw": pinball_loss(yt, p50, 0.5),
        "pinball_p90_mw": pinball_loss(yt, p90, 0.9),
        "mean_pinball_mw": float(
            np.mean([pinball_loss(yt, p10, 0.1), pinball_loss(yt, p50, 0.5), pinball_loss(yt, p90, 0.9)])
        ),
    }


def bootstrap_metric_ci(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_bootstrap: int = 400,
    block_size: int = 24,
    seed: int = 42,
) -> dict[str, float]:
    """Block-bootstrap 95% confidence interval preserving daily autocorrelation."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    n = len(yt)
    n_blocks = max(1, int(np.ceil(n / block_size)))
    max_start = max(1, n - block_size + 1)

    rng = np.random.default_rng(seed)
    samples = np.empty(n_bootstrap, dtype=float)
    for i in range(n_bootstrap):
        starts = rng.integers(0, max_start, size=n_blocks)
        idx = np.concatenate([np.arange(s, min(s + block_size, n)) for s in starts])[:n]
        samples[i] = metric_fn(yt[idx], yp[idx])

    return {
        "point": float(metric_fn(yt, yp)),
        "ci95_low": float(np.percentile(samples, 2.5)),
        "ci95_high": float(np.percentile(samples, 97.5)),
    }


def generate_walk_forward_splits(
    n_samples: int,
    n_splits: int = 5,
    val_size: int = 720,
    min_train_size: int = 8760,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate expanding-window chronological train/validation index splits."""
    total_val = n_splits * val_size
    if n_samples < min_train_size + total_val:
        raise ValueError(
            f"Not enough samples ({n_samples}) for min_train_size={min_train_size} "
            f"and {n_splits} folds of {val_size} hours."
        )
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    first_val_start = n_samples - total_val
    for fold in range(n_splits):
        val_start = first_val_start + fold * val_size
        val_end = val_start + val_size
        train_idx = np.arange(0, val_start)
        val_idx = np.arange(val_start, val_end)
        splits.append((train_idx, val_idx))
    return splits


def _assign_period_of_day(hour: int) -> str:
    if 0 <= hour <= 5:
        return "00-05 Night"
    if 6 <= hour <= 10:
        return "06-10 Morning Ramp"
    if 11 <= hour <= 16:
        return "11-16 Midday"
    if 17 <= hour <= 21:
        return "17-21 Evening Peak"
    return "22-23 Late Evening"


def _assign_season(month: int) -> str:
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Spring"
    if month in (6, 7, 8):
        return "Summer"
    return "Autumn"


def slice_error_analysis(eval_df: pd.DataFrame) -> dict[str, list[dict]]:
    """Compute slice-based MAE, RMSE, MAPE across operational segments."""
    df = eval_df.copy()
    df["day_type"] = np.where(df["is_weekend"] == 1, "Weekend", "Weekday")
    df["holiday_type"] = np.where(df["is_holiday"] == 1, "German Holiday", "Regular Day")
    df["period_of_day"] = df["hour_local"].map(_assign_period_of_day)
    df["season"] = df["month"].map(_assign_season)

    slices: dict[str, list[dict]] = {}
    for group_col in ("day_type", "holiday_type", "period_of_day", "season"):
        rows: list[dict] = []
        for group_name, grp in df.groupby(group_col, sort=True):
            m = regression_metrics(grp["load_mw"], grp["pred_mw"])
            rows.append(
                {
                    "slice": str(group_name),
                    "n_hours": int(len(grp)),
                    **{k: round(v, 3) for k, v in m.items()},
                }
            )
        slices[group_col] = rows
    return slices
