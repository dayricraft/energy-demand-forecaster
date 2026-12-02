"""Inference loader and prediction helpers for the serialized champion bundle."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from energy_forecast.config import AppConfig, get_project_root, load_config
from energy_forecast.data.live import LiveForecastInputs, build_live_forecast_inputs
from energy_forecast.evaluation.metrics import quantile_interval_metrics, regression_metrics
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


def run_live_forecast_and_monitor(
    bundle: ChampionBundle,
    config: AppConfig | None = None,
    horizon_hours: int = 24,
    backtest_hours: int = 48,
    live_inputs: LiveForecastInputs | None = None,
) -> dict[str, Any]:
    """Run live 24h day-ahead forecast and rolling recent live backtest using real-time APIs."""
    cfg = config or load_config()
    live = live_inputs or build_live_forecast_inputs(
        horizon_hours=horizon_hours,
        backtest_hours=backtest_hours,
    )

    forecasts = forecast_from_history(
        history_df=live.history_df,
        target_timestamps=live.future_weather_df.index,
        weather_forecast=live.future_weather_df,
        bundle=bundle,
        config=cfg,
    )

    # Strictly causal rolling day-ahead monitoring over the most recent observed hours
    feat_hist, _ = build_features(
        live.history_df,
        features_cfg=cfg.features,
        timezone=cfg.project.timezone,
        forecast_horizon_hours=cfg.project.forecast_horizon_hours,
        dropna_lags=True,
    )
    recent_actual = feat_hist.tail(backtest_hours)
    recent_eval_df = pd.DataFrame()
    live_monitor_metrics: dict[str, float] | None = None

    if len(recent_actual) >= 12:
        bt_preds = bundle.predict_frame(recent_actual)
        reg_m = regression_metrics(recent_actual["load_mw"], bt_preds["pred_mw"])
        q_m = quantile_interval_metrics(
            recent_actual["load_mw"],
            bt_preds["pred_p10_mw"],
            bt_preds["pred_p50_mw"],
            bt_preds["pred_p90_mw"],
        )
        live_monitor_metrics = {
            "window_hours": int(len(recent_actual)),
            "mae_mw": round(reg_m["mae_mw"], 2),
            "rmse_mw": round(reg_m["rmse_mw"], 2),
            "mape_pct": round(reg_m["mape_pct"], 2),
            "bias_mw": round(reg_m["bias_mw"], 2),
            "coverage_80_pct": round(q_m["coverage_80_pct"], 2),
        }
        recent_eval_df = pd.concat(
            [recent_actual[["load_mw", "temperature_c"]], bt_preds],
            axis=1,
        )

    return {
        "metadata": live.metadata,
        "forecasts": forecasts,
        "future_weather": live.future_weather_df,
        "recent_eval": recent_eval_df,
        "live_monitor_metrics": live_monitor_metrics,
    }

