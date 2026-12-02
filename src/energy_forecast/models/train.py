"""End-to-end training, walk-forward CV, MLflow tracking, quantile modeling, and evaluation."""

from __future__ import annotations

import argparse
import io
import json
import logging
import time
from typing import Any

import joblib
import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from energy_forecast.config import AppConfig, get_project_root, load_config
from energy_forecast.evaluation.metrics import (
    bootstrap_metric_ci,
    generate_walk_forward_splits,
    mape,
    quantile_interval_metrics,
    regression_metrics,
    slice_error_analysis,
)
from energy_forecast.evaluation.plots import (
    plot_benchmark_comparison,
    plot_residual_and_slice_analysis,
    plot_shap_importance,
    plot_test_forecast_windows,
)
from energy_forecast.features.engineering import build_features
from energy_forecast.models.baselines import SeasonalNaiveForecaster

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def _measure_inference_and_size(model: Any, X_sample: pd.DataFrame) -> dict[str, float]:
    """Measure inference latency (ms per 1000 rows) and serialized model size (MB)."""
    n_rows = min(len(X_sample), 2000)
    X_sub = X_sample.iloc[:n_rows]
    # Warm-up
    _ = model.predict(X_sub.iloc[: min(64, n_rows)])

    start = time.perf_counter()
    for _ in range(5):
        _ = model.predict(X_sub)
    elapsed_ms = (time.perf_counter() - start) * 1000.0 / 5.0
    latency_ms_per_1k = elapsed_ms * (1000.0 / n_rows)

    buf = io.BytesIO()
    joblib.dump(model, buf, compress=3)
    size_mb = buf.getbuffer().nbytes / (1024 * 1024)

    return {
        "inference_ms_per_1k": round(latency_ms_per_1k, 3),
        "model_size_mb": round(size_mb, 3),
    }


def _build_point_estimator(model_name: str, cfg: AppConfig, n_estimators_override: int | None = None) -> Any:
    seed = cfg.project.random_seed
    if model_name == "ridge_regression":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=float(cfg.models.ridge.get("alpha", 10.0)))),
            ]
        )
    if model_name == "lightgbm":
        params = dict(cfg.models.lightgbm)
        if n_estimators_override is not None:
            params["n_estimators"] = n_estimators_override
        return lgb.LGBMRegressor(
            objective="regression",
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
            **params,
        )
    if model_name == "xgboost":
        params = dict(cfg.models.xgboost)
        if n_estimators_override is not None:
            params["n_estimators"] = n_estimators_override
        return xgb.XGBRegressor(
            objective="reg:squarederror",
            tree_method="hist",
            random_state=seed,
            n_jobs=-1,
            verbosity=0,
            **params,
        )
    raise ValueError(f"Unsupported model name: {model_name}")


def _build_quantile_estimator(
    model_name: str,
    quantile: float,
    cfg: AppConfig,
    n_estimators_override: int | None = None,
) -> Any:
    seed = cfg.project.random_seed
    if model_name == "xgboost":
        params = dict(cfg.models.xgboost)
        if n_estimators_override is not None:
            params["n_estimators"] = n_estimators_override
        return xgb.XGBRegressor(
            objective="reg:quantileerror",
            quantile_alpha=quantile,
            tree_method="hist",
            random_state=seed,
            n_jobs=-1,
            verbosity=0,
            **params,
        )
    # Default to LightGBM quantile regression (also used if Ridge were ever selected)
    params = dict(cfg.models.lightgbm)
    if n_estimators_override is not None:
        params["n_estimators"] = n_estimators_override
    return lgb.LGBMRegressor(
        objective="quantile",
        alpha=quantile,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
        **params,
    )


def _walk_forward_cv(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cfg: AppConfig,
) -> tuple[dict[str, float], int | None]:
    """Run expanding-window chronological CV and return mean metrics + optimal tree count."""
    splits = generate_walk_forward_splits(
        n_samples=len(X_train),
        n_splits=cfg.splits.cv_n_splits,
        val_size=cfg.splits.cv_val_hours,
    )
    fold_maes: list[float] = []
    fold_rmses: list[float] = []
    best_iters: list[int] = []

    for tr_idx, va_idx in splits:
        X_tr, y_tr = X_train.iloc[tr_idx], y_train.iloc[tr_idx]
        X_va, y_va = X_train.iloc[va_idx], y_train.iloc[va_idx]
        est = _build_point_estimator(model_name, cfg)

        if model_name == "lightgbm":
            est.fit(
                X_tr,
                y_tr,
                eval_set=[(X_va, y_va)],
                callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
            )
            best_iters.append(int(est.best_iteration_ or cfg.models.lightgbm["n_estimators"]))
        elif model_name == "xgboost":
            est.set_params(early_stopping_rounds=50)
            est.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
            best_iters.append(int((est.best_iteration or (cfg.models.xgboost["n_estimators"] - 1)) + 1))
        else:
            est.fit(X_tr, y_tr)

        preds = est.predict(X_va)
        m = regression_metrics(y_va, preds)
        fold_maes.append(m["mae_mw"])
        fold_rmses.append(m["rmse_mw"])

    optimal_trees = int(np.median(best_iters)) if best_iters else None
    summary = {
        "cv_mae_mean_mw": round(float(np.mean(fold_maes)), 3),
        "cv_mae_std_mw": round(float(np.std(fold_maes)), 3),
        "cv_rmse_mean_mw": round(float(np.mean(fold_rmses)), 3),
    }
    return summary, optimal_trees


def _compute_shap_importance(model: Any, X_test: pd.DataFrame, seed: int = 42) -> list[dict]:
    """Compute global SHAP feature importance on a deterministic test subset."""
    sample_n = min(1500, len(X_test))
    X_sample = X_test.sample(n=sample_n, random_state=seed)
    explainer = shap.TreeExplainer(model)
    shap_values = np.asarray(explainer.shap_values(X_sample))
    mean_abs = np.mean(np.abs(shap_values), axis=0)
    items = [
        {"feature": col, "mean_abs_shap_mw": round(float(val), 3)}
        for col, val in zip(X_sample.columns, mean_abs, strict=True)
    ]
    items.sort(key=lambda item: item["mean_abs_shap_mw"], reverse=True)
    return items


def run_training_pipeline(cfg: AppConfig) -> dict[str, Any]:
    """Execute full benchmark, model selection, final retraining, and artifact export."""
    root = get_project_root()
    processed_path = root / cfg.data.processed_path
    if not processed_path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {processed_path}. Run `python -m energy_forecast.data.ingest` first."
        )

    logger.info("Loading processed dataset from %s", processed_path)
    raw_df = pd.read_parquet(processed_path)
    feat_df, feature_cols = build_features(
        raw_df,
        features_cfg=cfg.features,
        timezone=cfg.project.timezone,
        forecast_horizon_hours=cfg.project.forecast_horizon_hours,
        dropna_lags=True,
    )

    train_df = feat_df.loc[: cfg.splits.train_end]
    val_df = feat_df.loc[cfg.splits.val_start : cfg.splits.val_end]
    test_df = feat_df.loc[cfg.splits.test_start : cfg.splits.test_end]
    train_val_df = feat_df.loc[: cfg.splits.val_end]

    logger.info(
        "Chronological splits | Train: %d | Val: %d | Test: %d | Features: %d",
        len(train_df),
        len(val_df),
        len(test_df),
        len(feature_cols),
    )

    target_col = cfg.data.target_col
    X_train, y_train = train_df[feature_cols], train_df[target_col]
    X_val, y_val = val_df[feature_cols], val_df[target_col]
    X_test, y_test = test_df[feature_cols], test_df[target_col]
    X_train_val, y_train_val = train_val_df[feature_cols], train_val_df[target_col]

    tracking_dir = (root / "mlruns").resolve()
    mlflow.set_tracking_uri(tracking_dir.as_uri())
    mlflow.set_experiment(cfg.mlflow.experiment_name)

    val_results: list[dict[str, Any]] = []
    optimal_trees_map: dict[str, int | None] = {}

    # 1. Transparent Baselines + Official ENTSO-E TSO Reference Benchmark
    for lag_h in (24, 168):
        name = f"seasonal_naive_{lag_h}h"
        baseline = SeasonalNaiveForecaster(lag_hours=lag_h).fit(X_train, y_train)
        preds = baseline.predict(X_val)
        metrics = regression_metrics(y_val, preds)
        ops = _measure_inference_and_size(baseline, X_val)
        record = {"model": name, "category": "baseline", **metrics, **ops}
        val_results.append(record)
        with mlflow.start_run(run_name=name):
            mlflow.log_params({"model": name, "lag_hours": lag_h})
            mlflow.log_metrics({f"val_{k}": v for k, v in metrics.items()})

    tso_val_mask = val_df[cfg.data.tso_benchmark_col].notna()
    tso_val_metrics = regression_metrics(
        y_val.loc[tso_val_mask],
        val_df.loc[tso_val_mask, cfg.data.tso_benchmark_col],
    )
    val_results.append(
        {
            "model": "entsoe_tso_official",
            "category": "industry_benchmark",
            **tso_val_metrics,
            "inference_ms_per_1k": 0.0,
            "model_size_mb": 0.0,
        }
    )

    # 2. Candidate ML Models with Walk-Forward CV -> Leak-Free Validation Benchmark
    candidate_models = ("ridge_regression", "lightgbm", "xgboost")
    for model_name in candidate_models:
        logger.info("Running %d-fold walk-forward CV for %s...", cfg.splits.cv_n_splits, model_name)
        cv_summary, optimal_trees = _walk_forward_cv(model_name, X_train, y_train, cfg)
        optimal_trees_map[model_name] = optimal_trees

        t0 = time.perf_counter()
        est = _build_point_estimator(model_name, cfg, n_estimators_override=optimal_trees)
        est.fit(X_train, y_train)
        train_sec = round(time.perf_counter() - t0, 2)

        val_preds = est.predict(X_val)
        val_metrics = regression_metrics(y_val, val_preds)
        ops = _measure_inference_and_size(est, X_val)

        record = {
            "model": model_name,
            "category": "ml_candidate",
            **val_metrics,
            **cv_summary,
            "optimal_trees": optimal_trees,
            "train_time_sec": train_sec,
            **ops,
        }
        val_results.append(record)
        logger.info(
            "  %s | CV MAE: %.1f MW | Val MAE: %.1f MW | Val MAPE: %.2f%% | Latency: %.2f ms/1k",
            model_name,
            cv_summary["cv_mae_mean_mw"],
            val_metrics["mae_mw"],
            val_metrics["mape_pct"],
            ops["inference_ms_per_1k"],
        )

        with mlflow.start_run(run_name=f"val_{model_name}"):
            mlflow.log_params(
                {
                    "model": model_name,
                    "n_features": len(feature_cols),
                    "optimal_trees": optimal_trees or -1,
                }
            )
            mlflow.log_metrics(
                {
                    **{f"val_{k}": v for k, v in val_metrics.items()},
                    **cv_summary,
                    "train_time_sec": train_sec,
                    **ops,
                }
            )

    # 3. Select Champion Model by lowest Validation MAE among ML candidates
    ml_candidates = [r for r in val_results if r["category"] == "ml_candidate"]
    champion_rec = min(ml_candidates, key=lambda r: r["mae_mw"])
    champion_name = champion_rec["model"]
    champion_trees = optimal_trees_map[champion_name]
    logger.info("Selected champion model: %s (Val MAE=%.1f MW)", champion_name, champion_rec["mae_mw"])

    # 4. Calibrate Split Conformalized Quantile Regression (CQR) margin on Validation (2018)
    logger.info("Calibrating Split Conformalized Quantile Regression (CQR) margin on 2018 validation set...")
    val_q10_model = _build_quantile_estimator(champion_name, 0.1, cfg, n_estimators_override=champion_trees)
    val_q90_model = _build_quantile_estimator(champion_name, 0.9, cfg, n_estimators_override=champion_trees)
    val_q10_model.fit(X_train, y_train)
    val_q90_model.fit(X_train, y_train)
    val_p10 = np.asarray(val_q10_model.predict(X_val), dtype=float)
    val_p90 = np.asarray(val_q90_model.predict(X_val), dtype=float)
    cqr_scores = np.maximum(val_p10 - y_val.to_numpy(dtype=float), y_val.to_numpy(dtype=float) - val_p90)
    alpha = 0.20  # Target 80% prediction interval coverage (P10 - P90)
    n_cal = len(cqr_scores)
    q_level = min(1.0, float(np.ceil((1.0 - alpha) * (n_cal + 1)) / n_cal))
    cqr_margin_mw = round(float(np.quantile(cqr_scores, q_level, method="higher")), 3)
    logger.info("Computed CQR conformal margin on 2018 calibration set: %.1f MW", cqr_margin_mw)

    # 5. Retrain Champion Point + Quantile Models (P10/P50/P90) on Train+Val (2015-2018)
    logger.info("Retraining %s point + quantile models on Train+Val (2015-2018)...", champion_name)
    point_model = _build_point_estimator(champion_name, cfg, n_estimators_override=champion_trees)
    point_model.fit(X_train_val, y_train_val)

    quantile_models: dict[float, Any] = {}
    for q in cfg.models.quantiles:
        q_model = _build_quantile_estimator(champion_name, q, cfg, n_estimators_override=champion_trees)
        q_model.fit(X_train_val, y_train_val)
        quantile_models[q] = q_model

    # 6. Final Unbiased Evaluation on Held-Out Test Set (2019)
    test_point_preds = np.asarray(point_model.predict(X_test), dtype=float)
    raw_quantiles = {
        q: np.asarray(q_model.predict(X_test), dtype=float)
        for q, q_model in quantile_models.items()
    }
    sorted_q = np.sort(np.vstack([raw_quantiles[0.1], raw_quantiles[0.5], raw_quantiles[0.9]]), axis=0)
    raw_p10, pred_p50, raw_p90 = sorted_q[0], sorted_q[1], sorted_q[2]
    pred_p10 = np.minimum(raw_p10 - cqr_margin_mw, pred_p50)
    pred_p90 = np.maximum(raw_p90 + cqr_margin_mw, pred_p50)

    test_metrics = regression_metrics(y_test, test_point_preds)
    test_raw_quantile_metrics = quantile_interval_metrics(y_test, raw_p10, pred_p50, raw_p90)
    test_quantile_metrics = quantile_interval_metrics(y_test, pred_p10, pred_p50, pred_p90)
    tso_test_mask = test_df[cfg.data.tso_benchmark_col].notna()
    tso_test_metrics = regression_metrics(
        y_test.loc[tso_test_mask],
        test_df.loc[tso_test_mask, cfg.data.tso_benchmark_col],
    )
    naive168_test_metrics = regression_metrics(y_test, test_df["load_lag_168h"])

    # 95% Block-Bootstrap Confidence Intervals (24h blocks)
    bootstrap_ci = {
        "champion_mae_mw": bootstrap_metric_ci(
            y_test, test_point_preds, lambda yt, yp: float(np.mean(np.abs(yt - yp))), seed=cfg.project.random_seed
        ),
        "champion_mape_pct": bootstrap_metric_ci(y_test, test_point_preds, mape, seed=cfg.project.random_seed),
        "tso_mae_mw": bootstrap_metric_ci(
            y_test.loc[tso_test_mask],
            test_df.loc[tso_test_mask, cfg.data.tso_benchmark_col],
            lambda yt, yp: float(np.mean(np.abs(yt - yp))),
            seed=cfg.project.random_seed,
        ),
        "naive168_mae_mw": bootstrap_metric_ci(
            y_test, test_df["load_lag_168h"], lambda yt, yp: float(np.mean(np.abs(yt - yp))), seed=cfg.project.random_seed
        ),
    }

    test_eval_df = test_df[
        ["load_mw", cfg.data.tso_benchmark_col, "temperature_c", "hour_local", "day_of_week", "month", "is_weekend", "is_holiday"]
    ].copy()
    test_eval_df["pred_mw"] = test_point_preds
    test_eval_df["pred_p10_mw"] = pred_p10
    test_eval_df["pred_p50_mw"] = pred_p50
    test_eval_df["pred_p90_mw"] = pred_p90

    slices = slice_error_analysis(test_eval_df)
    shap_items = _compute_shap_importance(point_model, X_test, seed=cfg.project.random_seed) if champion_name in ("lightgbm", "xgboost") else []
    champion_ops = _measure_inference_and_size(point_model, X_test)

    logger.info(
        "HELD-OUT 2019 TEST | Champion (%s) MAE: %.1f MW (MAPE %.2f%%) | "
        "P10-P90 Coverage: Raw %.1f%% -> CQR %.1f%% | ENTSO-E TSO MAE: %.1f MW | Naive-168h MAE: %.1f MW",
        champion_name,
        test_metrics["mae_mw"],
        test_metrics["mape_pct"],
        test_raw_quantile_metrics["coverage_80_pct"],
        test_quantile_metrics["coverage_80_pct"],
        tso_test_metrics["mae_mw"],
        naive168_test_metrics["mae_mw"],
    )

    # 7. Persist Artifacts, Reports, Figures, and Champion MLflow Run
    models_dir = root / cfg.artifacts.models_dir
    reports_dir = root / cfg.artifacts.reports_dir
    figures_dir = root / cfg.artifacts.figures_dir
    for d in (models_dir, reports_dir, figures_dir):
        d.mkdir(parents=True, exist_ok=True)

    metadata = {
        "champion_name": champion_name,
        "optimal_trees": champion_trees,
        "feature_cols": feature_cols,
        "n_features": len(feature_cols),
        "cqr_margin_mw": cqr_margin_mw,
        "train_period": f"{train_val_df.index.min()} -> {train_val_df.index.max()}",
        "test_period": f"{test_df.index.min()} -> {test_df.index.max()}",
        "test_metrics": {k: round(v, 3) for k, v in test_metrics.items()},
        "test_raw_quantile_metrics": {k: round(v, 3) for k, v in test_raw_quantile_metrics.items()},
        "test_quantile_metrics": {k: round(v, 3) for k, v in test_quantile_metrics.items()},
        "operational_metrics": champion_ops,
    }

    bundle_path = models_dir / "champion_bundle.joblib"
    joblib.dump(
        {
            "champion_name": champion_name,
            "feature_cols": feature_cols,
            "point_model": point_model,
            "quantile_models": quantile_models,
            "cqr_margin_mw": cqr_margin_mw,
            "metadata": metadata,
        },
        bundle_path,
        compress=3,
    )

    with (models_dir / "model_metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    benchmark_report = {
        "splits": {
            "train_rows": len(train_df),
            "val_rows": len(val_df),
            "test_rows": len(test_df),
            "train_range": [str(train_df.index.min()), str(train_df.index.max())],
            "val_range": [str(val_df.index.min()), str(val_df.index.max())],
            "test_range": [str(test_df.index.min()), str(test_df.index.max())],
        },
        "validation_benchmark": val_results,
        "champion_model": champion_name,
        "cqr_margin_mw": cqr_margin_mw,
        "test_evaluation": {
            "champion": {k: round(v, 3) for k, v in test_metrics.items()},
            "champion_quantiles_raw": {k: round(v, 3) for k, v in test_raw_quantile_metrics.items()},
            "champion_quantiles": {k: round(v, 3) for k, v in test_quantile_metrics.items()},
            "entsoe_tso_official": {k: round(v, 3) for k, v in tso_test_metrics.items()},
            "seasonal_naive_168h": {k: round(v, 3) for k, v in naive168_test_metrics.items()},
            "bootstrap_95_ci": bootstrap_ci,
            "slice_analysis": slices,
        },
    }
    with (reports_dir / "benchmark_results.json").open("w", encoding="utf-8") as fh:
        json.dump(benchmark_report, fh, indent=2)

    with (reports_dir / "shap_importance.json").open("w", encoding="utf-8") as fh:
        json.dump(shap_items, fh, indent=2)

    test_eval_df.to_parquet(reports_dir / "test_predictions.parquet", engine="pyarrow")

    # Generate figures
    plot_benchmark_comparison(val_results, figures_dir / "model_benchmark_comparison.png")
    plot_test_forecast_windows(test_eval_df, figures_dir / "test_forecast_sample_weeks.png")
    plot_residual_and_slice_analysis(test_eval_df, figures_dir / "residual_and_slice_analysis.png")
    if shap_items:
        plot_shap_importance(shap_items, figures_dir / "shap_feature_importance.png")

    with mlflow.start_run(run_name=f"champion_final_{champion_name}"):
        mlflow.log_params({"champion_model": champion_name, "optimal_trees": champion_trees or -1, "n_features": len(feature_cols)})
        mlflow.log_metrics(
            {
                **{f"test_{k}": v for k, v in test_metrics.items()},
                **{f"test_{k}": v for k, v in test_quantile_metrics.items()},
                **champion_ops,
            }
        )
        mlflow.log_artifact(str(reports_dir / "benchmark_results.json"))
        mlflow.log_artifact(str(figures_dir / "model_benchmark_comparison.png"))
        mlflow.log_artifact(str(figures_dir / "test_forecast_sample_weeks.png"))

    logger.info("Saved champion bundle to %s and evaluation artifacts to %s", bundle_path, reports_dir)
    return benchmark_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate energy demand forecasting models.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_training_pipeline(cfg)


if __name__ == "__main__":
    main()
