"""Simple transparent baseline forecasters for rigorous benchmarking."""

from __future__ import annotations

import numpy as np
import pandas as pd


class SeasonalNaiveForecaster:
    """Predicts load at hour t using actual load from hour (t - lag_hours)."""

    def __init__(self, lag_hours: int = 168) -> None:
        self.lag_hours = lag_hours
        self.lag_col = f"load_lag_{lag_hours}h"

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> SeasonalNaiveForecaster:
        if self.lag_col not in X.columns:
            raise KeyError(f"Expected column '{self.lag_col}' for SeasonalNaiveForecaster.")
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X[self.lag_col].to_numpy(dtype=float)
