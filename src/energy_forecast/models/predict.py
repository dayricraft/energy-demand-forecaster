"""Inference loader and prediction helpers for the serialized champion bundle."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from energy_forecast.config import AppConfig, get_project_root, load_config
from energy_forecast.features.engineering import build_features


@dataclass
class ChampionBundle:
    champion_name: str
    feature_cols: list[str]
    point_model: Any
    quantile_models: dict[float, Any]
    metadata: dict[str, Any]
    cqr_margin_mw: float = 0.0

    def predict_frame(self, X: pd.DataFrame) -> pd.DataFrame:
        """Predict point forecast and CQR-calibrated monotone P10/P50/P90 quantiles."""
        X_ordered = X[self.feature_cols]
        point = np.asarray(self.point_model.predict(X_ordered), dtype=float)
        q10 = np.asarray(self.quantile_models[0.1].predict(X_ordered), dtype=float)
        q50 = np.asarray(self.quantile_models[0.5].predict(X_ordered), dtype=float)
        q90 = np.asarray(self.quantile_models[0.9].predict(X_ordered), dtype=float)

        # Enforce raw quantile monotonicity first, then apply symmetric CQR calibration margin
        stacked = np.sort(np.vstack([q10, q50, q90]), axis=0)
        p10_cal = np.minimum(stacked[0] - self.cqr_margin_mw, stacked[1])
        p90_cal = np.maximum(stacked[2] + self.cqr_margin_mw, stacked[1])
        return pd.DataFrame(
            {
                "pred_mw": point,
                "pred_p10_mw": p10_cal,
                "pred_p50_mw": stacked[1],
                "pred_p90_mw": p90_cal,
            },
            index=X.index,
        )


def load_champion_bundle(bundle_path: str | Path | None = None) -> ChampionBundle:
    """Load the serialized champion model bundle from disk."""
    path = (
        Path(bundle_path)
        if bundle_path
        else get_project_root() / "artifacts" / "models" / "champion_bundle.joblib"
    )
    if not path.exists():
        raise FileNotFoundError(
            f"Champion bundle not found at {path}. Run `python -m energy_forecast.models.train` first."
        )
    payload = joblib.load(path)
    return ChampionBundle(
        champion_name=payload["champion_name"],
        feature_cols=payload["feature_cols"],
        point_model=payload["point_model"],
        quantile_models=payload["quantile_models"],
        metadata=payload["metadata"],
        cqr_margin_mw=float(payload.get("cqr_margin_mw", 0.0)),
    )


def forecast_from_history(
    history_df: pd.DataFrame,
    target_timestamps: pd.DatetimeIndex,
    weather_forecast: pd.DataFrame,
    bundle: ChampionBundle,
    config: AppConfig | None = None,
) -> pd.DataFrame:
    """Generate day-ahead forecasts for up to 24 target hours given recent history and weather.

    Args:
        history_df: Hourly UTC DataFrame with at least 336 hours of historical `load_mw`
            and `temperature_c` immediately preceding `target_timestamps[0]`.
        target_timestamps: Up to 24 future UTC hourly timestamps to predict.
        weather_forecast: DataFrame indexed by `target_timestamps` containing
            `temperature_c`, `radiation_direct_wm2`, `radiation_diffuse_wm2`.
        bundle: Loaded ChampionBundle.
        config: Optional AppConfig.
    """
    cfg = config or load_config()
    if len(target_timestamps) > cfg.project.forecast_horizon_hours:
        raise ValueError(
            f"Direct day-ahead model supports at most {cfg.project.forecast_horizon_hours} hours "
            f"per call (got {len(target_timestamps)})."
        )

    future_df = weather_forecast.reindex(target_timestamps).copy()
    future_df["load_mw"] = np.nan

    required_hist_cols = ["load_mw", "temperature_c", "radiation_direct_wm2", "radiation_diffuse_wm2"]
    combined = pd.concat([history_df[required_hist_cols], future_df[required_hist_cols]]).sort_index()
    combined = combined[~combined.index.duplicated(keep="last")]

    feat_df, _ = build_features(
        combined,
        features_cfg=cfg.features,
        timezone=cfg.project.timezone,
        forecast_horizon_hours=cfg.project.forecast_horizon_hours,
        dropna_lags=False,
    )
    target_features = feat_df.loc[target_timestamps, bundle.feature_cols]
    if target_features.isna().any().any():
        missing_cols = target_features.columns[target_features.isna().any()].tolist()
        raise ValueError(
            f"Insufficient historical context to compute lag/rolling features: missing in {missing_cols}. "
            "Provide at least 336 contiguous hours of history."
        )
    return bundle.predict_frame(target_features)
