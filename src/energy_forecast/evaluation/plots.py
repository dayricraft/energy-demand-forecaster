"""Publication-quality visualization generators for evaluation reports and README."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")
sns.set_theme(style="whitegrid", context="talk", palette="deep")


def plot_benchmark_comparison(val_results: list[dict], out_path: Path) -> None:
    """Plot Validation MAE and MAPE across baselines, ML models, and ENTSO-E benchmark."""
    df = pd.DataFrame(val_results).sort_values("mae_mw", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    colors = [
        "#1f77b4" if name in ("lightgbm", "xgboost", "ridge_regression")
        else ("#2ca02c" if name == "entsoe_tso_official" else "#7f7f7f")
        for name in df["model"]
    ]

    axes[0].barh(df["model"], df["mae_mw"], color=colors)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, df["mae_mw"].max() * 1.25)
    axes[0].set_title("Validation MAE (MW) — Lower is Better", fontweight="bold")
    axes[0].set_xlabel("MAE (MW)")
    for idx, val in enumerate(df["mae_mw"]):
        axes[0].text(val + df["mae_mw"].max() * 0.015, idx, f"{val:,.0f} MW", va="center", fontsize=10)

    axes[1].barh(df["model"], df["mape_pct"], color=colors)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, df["mape_pct"].max() * 1.22)
    axes[1].set_title("Validation MAPE (%) — Lower is Better", fontweight="bold")
    axes[1].set_xlabel("MAPE (%)")
    for idx, val in enumerate(df["mape_pct"]):
        axes[1].text(val + df["mape_pct"].max() * 0.015, idx, f"{val:.2f}%", va="center", fontsize=10)

    fig.suptitle("Day-Ahead Electricity Load Forecasting Benchmark (2018 Validation)", fontsize=15, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_test_forecast_windows(test_preds: pd.DataFrame, out_path: Path) -> None:
    """Plot actual load, champion forecast, P10-P90 interval, and TSO benchmark for winter & summer weeks."""
    fig, axes = plt.subplots(2, 1, figsize=(15, 9), sharey=True)
    windows = [
        ("Winter Peak Week (Jan 14 – Jan 21, 2019)", "2019-01-14", "2019-01-21"),
        ("Summer Week (Jul 15 – Jul 22, 2019)", "2019-07-15", "2019-07-22"),
    ]
    for ax, (title, start, end) in zip(axes, windows, strict=True):
        sub = test_preds.loc[start:end]
        ax.fill_between(
            sub.index,
            sub["pred_p10_mw"],
            sub["pred_p90_mw"],
            color="#4c78a8",
            alpha=0.22,
            label="P10–P90 Interval (80%)",
        )
        ax.plot(sub.index, sub["load_mw"], color="#111111", linewidth=2.0, label="Actual Load (MW)")
        ax.plot(sub.index, sub["pred_mw"], color="#1f77b4", linewidth=1.8, linestyle="--", label="Champion Forecast")
        if "tso_forecast_mw" in sub.columns:
            ax.plot(
                sub.index,
                sub["tso_forecast_mw"],
                color="#2ca02c",
                linewidth=1.3,
                linestyle=":",
                alpha=0.9,
                label="ENTSO-E Official TSO Forecast",
            )
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("Load (MW)")
        ax.legend(loc="upper right", ncol=2, fontsize=10)

    fig.suptitle("Held-Out 2019 Test Set: Actual vs. Probabilistic Day-Ahead Forecast", fontsize=15, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_residual_and_slice_analysis(test_preds: pd.DataFrame, out_path: Path) -> None:
    """Plot residual distribution, MAE by local hour of day, and MAE by month."""
    df = test_preds.copy()
    df["residual_mw"] = df["pred_mw"] - df["load_mw"]
    df["abs_err_mw"] = df["residual_mw"].abs()

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))

    sns.histplot(df["residual_mw"], bins=60, kde=True, ax=axes[0], color="#4c78a8")
    axes[0].axvline(0.0, color="#d62728", linestyle="--", linewidth=1.5)
    axes[0].set_title("Test Residual Distribution (Pred - Actual)", fontweight="bold")
    axes[0].set_xlabel("Error (MW)")

    hourly_mae = df.groupby("hour_local")["abs_err_mw"].mean()
    axes[1].plot(hourly_mae.index, hourly_mae.values, marker="o", linewidth=2, color="#ff7f0e")
    axes[1].set_title("MAE by Local Hour of Day (CET/CEST)", fontweight="bold")
    axes[1].set_xlabel("Hour of Day")
    axes[1].set_ylabel("MAE (MW)")
    axes[1].set_xticks(range(0, 24, 3))

    monthly_mae = df.groupby("month")["abs_err_mw"].mean()
    axes[2].bar(monthly_mae.index, monthly_mae.values, color="#2ca02c", alpha=0.85)
    axes[2].set_title("MAE by Calendar Month (2019)", fontweight="bold")
    axes[2].set_xlabel("Month")
    axes[2].set_ylabel("MAE (MW)")
    axes[2].set_xticks(range(1, 13))

    fig.suptitle("Held-Out 2019 Error Diagnostics & Operational Slicing", fontsize=15, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_shap_importance(shap_items: list[dict], out_path: Path, top_k: int = 15) -> None:
    """Horizontal bar plot of top-K features by mean absolute SHAP value."""
    df = pd.DataFrame(shap_items).head(top_k)
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.barh(df["feature"], df["mean_abs_shap_mw"], color="#4c78a8")
    ax.invert_yaxis()
    ax.set_xlim(0, df["mean_abs_shap_mw"].max() * 1.16)
    ax.set_title(f"Top {top_k} Features by Mean |SHAP| Impact (MW)", fontweight="bold")
    ax.set_xlabel("Mean |SHAP Value| (MW)")
    for idx, val in enumerate(df["mean_abs_shap_mw"]):
        ax.text(val + max(df["mean_abs_shap_mw"]) * 0.015, idx, f"{val:,.0f}", va="center", fontsize=10)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
