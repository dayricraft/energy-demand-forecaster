"""Typed configuration loader for the energy demand forecasting pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class ProjectConfig(BaseModel):
    name: str
    country_code: str = "DE"
    timezone: str = "Europe/Berlin"
    random_seed: int = 42
    forecast_horizon_hours: int = 24


class DataConfig(BaseModel):
    opsd_time_series_url: str
    opsd_weather_url: str
    start_date: str
    end_date: str
    raw_dir: str = "data/raw"
    processed_path: str = "data/processed/de_energy_weather_hourly.parquet"
    target_col: str = "load_mw"
    tso_benchmark_col: str = "tso_forecast_mw"


class SplitsConfig(BaseModel):
    train_end: str
    val_start: str
    val_end: str
    test_start: str
    test_end: str
    cv_n_splits: int = 5
    cv_val_hours: int = 720


class FeaturesConfig(BaseModel):
    load_lags: list[int] = Field(default_factory=lambda: [24, 48, 72, 168, 336])
    rolling_windows: list[int] = Field(default_factory=lambda: [24, 168])
    rolling_shift: int = 24
    temperature_lags: list[int] = Field(default_factory=lambda: [24, 168])
    heating_base_temp_c: float = 18.0
    cooling_base_temp_c: float = 22.0


class ModelsConfig(BaseModel):
    quantiles: list[float] = Field(default_factory=lambda: [0.1, 0.5, 0.9])
    ridge: dict[str, Any] = Field(default_factory=dict)
    lightgbm: dict[str, Any] = Field(default_factory=dict)
    xgboost: dict[str, Any] = Field(default_factory=dict)


class MLflowConfig(BaseModel):
    tracking_uri: str = "file:./mlruns"
    experiment_name: str = "de-energy-demand-forecasting"


class ArtifactsConfig(BaseModel):
    models_dir: str = "artifacts/models"
    figures_dir: str = "artifacts/figures"
    reports_dir: str = "artifacts/reports"


class AppConfig(BaseModel):
    project: ProjectConfig
    data: DataConfig
    splits: SplitsConfig
    features: FeaturesConfig
    models: ModelsConfig
    mlflow: MLflowConfig
    artifacts: ArtifactsConfig


def get_project_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parents[2]


def load_config(config_path: str | Path | None = None) -> AppConfig:
    """Load and validate YAML configuration into a typed AppConfig."""
    path = Path(config_path) if config_path else get_project_root() / "configs" / "config.yaml"
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return AppConfig(**raw)
