"""FastAPI serving application for Germany hourly electricity demand forecasting."""

from __future__ import annotations

import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
import requests
from fastapi import FastAPI, HTTPException, Query

from energy_forecast.config import AppConfig, get_project_root, load_config
from energy_forecast.data.live import LiveForecastInputs
from energy_forecast.models.predict import (
    ChampionBundle,
    forecast_from_history,
    load_champion_bundle,
    run_live_forecast_and_monitor,
)
from energy_forecast.serving.schemas import (
    ForecastPointResponse,
    HealthResponse,
    LiveMonitorSummary,
    LivePredictResponse,
    PredictRequest,
    PredictResponse,
)


def create_app(
    bundle: ChampionBundle | None = None,
    reference_history: pd.DataFrame | None = None,
    config: AppConfig | None = None,
    live_inputs_provider: Callable[[int, int], LiveForecastInputs] | None = None,
) -> FastAPI:
    """Create FastAPI app with optional injected bundle/history for clean unit testing."""
    cfg = config or load_config()
    state: dict[str, Any] = {
        "bundle": bundle,
        "history": reference_history,
        "config": cfg,
    }

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if state["bundle"] is None:
            state["bundle"] = load_champion_bundle()
        if state["history"] is None:
            processed_path = get_project_root() / cfg.data.processed_path
            if processed_path.exists():
                state["history"] = pd.read_parquet(processed_path)
        yield

    app = FastAPI(
        title="Germany Energy Demand Forecaster API",
        description=(
            "Day-ahead (24h) probabilistic hourly electricity load forecasting API "
            "with P10/P50/P90 uncertainty intervals."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        b: ChampionBundle | None = state["bundle"]
        if b is None:
            raise HTTPException(status_code=503, detail="Model bundle not loaded.")
        test_m = b.metadata.get("test_metrics", {})
        return HealthResponse(
            status="ok",
            champion_model=b.champion_name,
            n_features=len(b.feature_cols),
            test_mae_mw=test_m.get("mae_mw"),
            test_mape_pct=test_m.get("mape_pct"),
        )

    @app.get("/model/info", tags=["system"])
    def model_info() -> dict[str, Any]:
        b: ChampionBundle | None = state["bundle"]
        if b is None:
            raise HTTPException(status_code=503, detail="Model bundle not loaded.")
        return b.metadata

    @app.post("/predict", response_model=PredictResponse, tags=["forecasting"])
    def predict(request: PredictRequest) -> PredictResponse:
        b: ChampionBundle | None = state["bundle"]
        if b is None:
            raise HTTPException(status_code=503, detail="Model bundle not loaded.")

        t0 = time.perf_counter()

        wf_rows = [p.model_dump() for p in request.weather_forecast]
        wf_df = pd.DataFrame(wf_rows)
        wf_df["utc_timestamp"] = pd.to_datetime(wf_df["utc_timestamp"], utc=True)
        wf_df = wf_df.set_index("utc_timestamp").sort_index()
        target_index = wf_df.index

        if request.history is not None:
            hist_df = pd.DataFrame([p.model_dump() for p in request.history])
            hist_df["utc_timestamp"] = pd.to_datetime(hist_df["utc_timestamp"], utc=True)
            hist_df = hist_df.set_index("utc_timestamp").sort_index()
        else:
            ref_hist: pd.DataFrame | None = state["history"]
            if ref_hist is None:
                raise HTTPException(
                    status_code=400,
                    detail="No `history` provided and no local reference dataset available.",
                )
            cutoff = target_index.min() - pd.Timedelta(hours=1)
            start_hist = target_index.min() - pd.Timedelta(hours=400)
            hist_df = ref_hist.loc[start_hist:cutoff]

        try:
            preds = forecast_from_history(
                history_df=hist_df,
                target_timestamps=target_index,
                weather_forecast=wf_df,
                bundle=b,
                config=state["config"],
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        items = [
            ForecastPointResponse(
                utc_timestamp=ts.to_pydatetime(),
                pred_mw=round(float(row["pred_mw"]), 2),
                pred_p10_mw=round(float(row["pred_p10_mw"]), 2),
                pred_p50_mw=round(float(row["pred_p50_mw"]), 2),
                pred_p90_mw=round(float(row["pred_p90_mw"]), 2),
            )
            for ts, row in preds.iterrows()
        ]
        return PredictResponse(
            champion_model=b.champion_name,
            horizon_hours=len(items),
            inference_latency_ms=elapsed_ms,
            forecasts=items,
        )

    @app.get("/predict/live", response_model=LivePredictResponse, tags=["forecasting"])
    def predict_live(
        horizon_hours: int = Query(default=24, ge=1, le=24, description="Forecast horizon in hours (1-24)."),
        backtest_hours: int = Query(default=48, ge=12, le=168, description="Recent live monitoring window in hours."),
    ) -> LivePredictResponse:
        b: ChampionBundle | None = state["bundle"]
        if b is None:
            raise HTTPException(status_code=503, detail="Model bundle not loaded.")

        t0 = time.perf_counter()
        try:
            injected_live = (
                live_inputs_provider(horizon_hours, backtest_hours)
                if live_inputs_provider is not None
                else None
            )
            result = run_live_forecast_and_monitor(
                bundle=b,
                config=state["config"],
                horizon_hours=horizon_hours,
                backtest_hours=backtest_hours,
                live_inputs=injected_live,
            )
        except requests.RequestException as exc:
            raise HTTPException(status_code=502, detail=f"Upstream live data API error: {exc}") from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        meta = result["metadata"]
        preds = result["forecasts"]
        items = [
            ForecastPointResponse(
                utc_timestamp=ts.to_pydatetime(),
                pred_mw=round(float(row["pred_mw"]), 2),
                pred_p10_mw=round(float(row["pred_p10_mw"]), 2),
                pred_p50_mw=round(float(row["pred_p50_mw"]), 2),
                pred_p90_mw=round(float(row["pred_p90_mw"]), 2),
            )
            for ts, row in preds.iterrows()
        ]
        monitor = (
            LiveMonitorSummary(**result["live_monitor_metrics"])
            if result["live_monitor_metrics"] is not None
            else None
        )
        return LivePredictResponse(
            champion_model=b.champion_name,
            horizon_hours=len(items),
            inference_latency_ms=elapsed_ms,
            fetched_at_utc=meta["fetched_at_utc"],
            latest_actual_utc=meta["latest_actual_utc"],
            latest_actual_load_mw=meta["latest_actual_load_mw"],
            latest_renewable_share_pct=meta["latest_renewable_share_pct"],
            source_load=meta["source_load"],
            source_weather=meta["source_weather"],
            live_monitor_48h=monitor,
            forecasts=items,
        )

    return app


app = create_app()
