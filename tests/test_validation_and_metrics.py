"""Unit tests for data validation, walk-forward CV ordering, and evaluation metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from energy_forecast.data.validation import validate_hourly_dataset
from energy_forecast.evaluation.metrics import (
    bootstrap_metric_ci,
    generate_walk_forward_splits,
    pinball_loss,
    quantile_interval_metrics,
    regression_metrics,
)


def _valid_df(n: int = 100) -> pd.DataFrame:
    idx = pd.date_range("2019-01-01T00:00:00Z", periods=n, freq="h", tz="UTC")
    return pd.DataFrame(
        {
            "load_mw": np.full(n, 55_000.0),
            "tso_forecast_mw": np.full(n, 55_100.0),
            "temperature_c": np.full(n, 5.0),
            "radiation_direct_wm2": np.full(n, 50.0),
            "radiation_diffuse_wm2": np.full(n, 20.0),
        },
        index=idx,
    )


def test_validation_passes_on_clean_data() -> None:
    report = validate_hourly_dataset(_valid_df())
    assert report.passed is True
    assert report.issues == []


def test_validation_detects_gap_and_out_of_bounds_load() -> None:
    df = _valid_df(50).drop(index=pd.Timestamp("2019-01-01T10:00:00Z"))
    df.iloc[0, df.columns.get_loc("load_mw")] = 500.0
    report = validate_hourly_dataset(df)
    assert report.passed is False
    assert any("non-hourly" in msg for msg in report.issues)
    assert any("bounds" in msg for msg in report.issues)


def test_walk_forward_splits_are_strictly_chronological() -> None:
    splits = generate_walk_forward_splits(n_samples=15_000, n_splits=5, val_size=720, min_train_size=8760)
    assert len(splits) == 5
    prev_val_end = -1
    for tr_idx, va_idx in splits:
        assert tr_idx.max() < va_idx.min()
        assert len(va_idx) == 720
        assert va_idx.min() >= prev_val_end
        prev_val_end = int(va_idx.max())


def test_quantile_and_bootstrap_metrics() -> None:
    y_true = np.array([100.0, 200.0, 300.0, 400.0] * 25)
    p10 = y_true - 20.0
    p50 = y_true.copy()
    p90 = y_true + 20.0

    qm = quantile_interval_metrics(y_true, p10, p50, p90)
    assert qm["coverage_80_pct"] == 100.0
    assert qm["mean_interval_width_mw"] == 40.0
    assert pinball_loss(y_true, p50, 0.5) == 0.0

    rm = regression_metrics(y_true, p50)
    assert rm["mae_mw"] == 0.0
    assert rm["r2"] == 1.0

    ci = bootstrap_metric_ci(y_true, y_true + 10.0, lambda a, b: float(np.mean(np.abs(a - b))), n_bootstrap=50)
    assert ci["ci95_low"] <= ci["point"] <= ci["ci95_high"]
