# ⚡ Germany Hourly Electricity Demand Forecaster

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/Champion-XGBoost-FF6600)](https://xgboost.readthedocs.io/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![MLflow](https://img.shields.io/badge/Tracking-MLflow-0194E2?logo=mlflow&logoColor=white)](https://mlflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end, production-structured **day-ahead (24-hour) probabilistic electricity demand forecasting system** for Germany's national power grid using [Open Power System Data (OPSD)](https://open-power-system-data.org/) (`2015–2019`, 43,824 hourly observations).

Designed to demonstrate both **Data Science rigor** (stationarity testing, strict anti-leakage chronological validation, Conformalized Quantile Regression, block-bootstrap confidence intervals, operational slicing, TreeSHAP) and **ML Engineering craft** (modular Python package, typed YAML configs, MLflow experiment tracking, automated leakage unit tests, FastAPI REST service, interactive Streamlit What-If simulator, Docker Compose, and GitHub Actions CI).

---

## 🎯 Business Problem & Key Results

Grid operators and energy trading desks must forecast hourly electricity load **24 hours ahead** to schedule dispatchable reserves and manage imbalance penalties. Point forecasts alone hide tail risk during cold snaps and peak ramps — operators need calibrated uncertainty bounds (`P10–P90`).

### Held-Out 2019 Test Set Highlights (8,760 Unseen Hours)

| Metric | Seasonal Naive (168h) | ENTSO-E Official TSO* | Champion (**XGBoost**) | Improvement vs. Naive |
| :--- | :---: | :---: | :---: | :---: |
| **MAE (MW)** | 2,558.1 | 1,989.2 | **1,006.2** *(95% CI: 936.5 – 1,074.4)* | **-60.7%** |
| **RMSE (MW)** | 4,465.0 | 2,489.4 | **1,427.9** | **-68.0%** |
| **MAPE (%)** | 4.74% | 3.52% | **1.85%** *(95% CI: 1.72% – 1.97%)* | **-60.9%** |
| **R²** | 0.796 | 0.937 | **0.979** | +0.183 |
| **Bias (MW)** | +51.5 | -1,333.5 | **+90.3** | Well-centered |

> **Methodological Transparency Note on ENTSO-E Benchmark (`*`):** The ENTSO-E official day-ahead forecast is included as an external reference. Two domain factors explain the gap: (1) OPSD's `DE_temperature` and solar irradiance are historical reanalysis weather observations rather than noisy day-ahead Numerical Weather Prediction (NWP) forecasts, and (2) ENTSO-E's published Transparency Platform forecast exhibited a `-1,333.5 MW` systematic under-prediction bias in 2019.

### Probabilistic Calibration Upgrade: Conformalized Quantile Regression (CQR)

Raw tree-based quantile regression (`reg:quantileerror`) tends to overfit in-sample conditional intervals, producing overly narrow bounds on future years. Applying **Split Conformalized Quantile Regression (Romano et al., NeurIPS 2019)** calibrated on the `2018` validation set (`margin = 671.0 MW`) simultaneously fixed empirical coverage and improved Pinball Loss on the held-out `2019` test set:

| Quantile Strategy (Target 80% Coverage) | Empirical P10–P90 Coverage | Mean Interval Width | Mean Pinball Loss (MW) |
| :--- | :---: | :---: | :---: |
| Raw XGBoost Quantiles | 59.6% *(under-covering)* | 2,468 MW | 358.0 MW |
| **CQR-Calibrated XGBoost Quantiles** | **83.5%** *(meets ≥ 80% target)* | **3,810 MW** | **341.4 MW (-4.6%)** |

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    A["OPSD Public CSVs<br/>Load + Weather (2015–2019)"] --> B["Ingestion & Validation<br/>43,824h UTC Parquet"]
    B --> C["Leak-Free Feature Pipeline<br/>Lags >= 24h, Europe/Berlin, Holidays, HDH/CDH"]
    C --> D["5-Fold Walk-Forward CV<br/>2015–2017 Train -> 2018 Val"]
    D --> E["MLflow Tracking &<br/>Champion Selection (XGBoost)"]
    E --> F["CQR Calibration (2018)<br/>+ Retrain Point & P10/P50/P90"]
    F --> G["Held-Out 2019 Test<br/>Bootstrap CI, Slicing, TreeSHAP"]
    F --> H["Champion Bundle (.joblib)"]
    H --> I["FastAPI REST API<br/>/health, /predict, /predict/live"]
    H --> J["Streamlit Dashboard<br/>Live 24h Forecast & What-If Simulator"]
    K["Live APIs (No Key)<br/>Energy-Charts + Open-Meteo"] --> I
    K --> J
```

---

## 🔴 Live Real-Time Forecasting & Drift Monitoring

Beyond reproducible offline evaluation on `2019`, the system supports **real-time day-ahead inference** on current German grid conditions with zero API keys required:

* **Live Actual Load:** Pulls the latest 18 days of 15-minute German electricity load (`Load` in MW) & renewable share (%) from **Fraunhofer ISE Energy-Charts API** and resamples cleanly to hourly UTC.
* **Live Forecast Weather:** Pulls historical + 24–48h forecasted temperature & solar irradiance across 5 major German population/industrial hubs (Berlin, Munich, Hamburg, Cologne, Frankfurt) via **Open-Meteo Forecast API**.
* **Automatic 48-Hour Live Drift Monitor:** Evaluates strictly causal day-ahead predictions over the last 48 live hours and flags distribution shift (bias / CQR coverage drift) when periodic retraining or conformal recalibration is needed.
* **Endpoints & UI:** Available via **`GET /predict/live`** in FastAPI and the **🔴 Prediksi Real-Time (Live 24 Jam)** tab in Streamlit (with CSV export).

---

## 📊 Exploratory Data Analysis & Evaluation Diagnostics

### 1. Multi-Scale Seasonality & Non-Linear Thermal Sensitivity
Germany's grid demand (`mean = 55,859 MW`, range `31,307 – 77,549 MW`) exhibits a **+20.6 GW** diurnal swing (02:00 trough → 11:00 peak CET/CEST), an **-18.35%** weekend industrial drop, and a **+9.70%** winter heating lift. While raw hourly correlation with temperature is near zero (`r = -0.027`) due to diurnal confounding, controlling for weekday midday hours exposes a clear U-shaped thermal regime below `18°C` and above `22°C`:

![EDA Overview](artifacts/figures/eda_overview.png)

### 2. 2018 Validation Model Benchmark & Operational Trade-Offs

| Model | Category | 5-Fold CV MAE (MW) | Val MAE (MW) | Val RMSE (MW) | Val MAPE (%) | Inference Latency (ms / 1k rows) | Serialized Size |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** *(Champion)* | ML Candidate | 944.6 | **1,096.7** | **1,526.0** | **1.95%** | **11.0 ms** | **1.40 MB** |
| LightGBM | ML Candidate | 933.8 | 1,105.5 | 1,534.1 | 1.96% | 17.5 ms | 1.64 MB |
| ENTSO-E Official TSO | Industry Ref | — | 1,577.8 | 1,999.6 | 2.78% | — | — |
| Ridge Regression | ML Candidate | 1,811.7 | 1,835.3 | 2,550.6 | 3.31% | 0.7 ms | 0.002 MB |
| Seasonal Naive (168h) | Baseline | — | 2,555.6 | 4,364.1 | 4.60% | <0.1 ms | 0.0 MB |
| Seasonal Naive (24h) | Baseline | — | 4,607.9 | 7,017.4 | 8.27% | <0.1 ms | 0.0 MB |

![Validation Benchmark](artifacts/figures/model_benchmark_comparison.png)

### 3. Held-Out 2019 Probabilistic Forecast (Winter Peak vs. Summer Week)
The CQR-calibrated `P10–P90` uncertainty band cleanly brackets actual load across both `75 GW` winter peaks and weekend industrial dips:

![Test Forecast Windows](artifacts/figures/test_forecast_sample_weeks.png)

### 4. Operational Error Slicing & TreeSHAP Interpretability

![Residual and Slice Analysis](artifacts/figures/residual_and_slice_analysis.png)

![SHAP Feature Importance](artifacts/figures/shap_feature_importance.png)

**Actionable Diagnostic Takeaways:**
* **Top Demand Drivers (TreeSHAP):** `load_lag_168h` (`4,285 MW`), `load_lag_336h` (`2,079 MW`), `load_lag_24h` (`1,198 MW`), `day_of_week` (`982 MW`), `is_holiday` (`442 MW`), `hour_local` (`398 MW`), and `radiation_direct_wm2` (`252 MW`, capturing behind-the-meter rooftop solar PV self-consumption reducing net grid load).
* **Primary Failure Mode Identified via Slicing:** German public holidays have higher MAE (`1,367.7 MW`, `3.08% MAPE`, `+647 MW` bias) than regular days (`997.1 MW`, `1.82% MAPE`) because Germany has several **regional state holidays** (e.g., Bavaria, Baden-Württemberg, NRW) not captured by a single national boolean flag. Incorporating population-weighted state holiday indices is the clearest next lever for improvement.

---

## 📁 Repository Structure

```text
energy-demand-forecaster/
├── .github/workflows/ci.yml        # Automated Ruff lint + Pytest CI pipeline
├── app/
│   └── streamlit_app.py            # Interactive 24h forecast & temperature What-If dashboard
├── artifacts/
│   ├── figures/                    # Publication-ready EDA, benchmark, forecast & SHAP PNGs
│   ├── models/                     # Serialized champion bundle & metadata (gitignored binary)
│   └── reports/                    # Data quality audit, EDA stats, benchmark & SHAP JSONs
├── configs/
│   └── config.yaml                 # Centralized typed configuration (splits, features, models)
├── notebooks/
│   └── 01_eda_and_stationarity.ipynb  # Narrative EDA, seasonality, ADF stationarity & thermal analysis
├── src/energy_forecast/
│   ├── config.py                   # Pydantic config schema
│   ├── data/
│   │   ├── ingest.py               # Reproducible OPSD downloader, merger & Parquet exporter
│   │   ├── live.py                 # Real-time Fraunhofer ISE Energy-Charts + Open-Meteo connector
│   │   └── validation.py           # Schema, temporal continuity & physical bounds checks
│   ├── features/
│   │   └── engineering.py          # Strictly causal (>=24h) lag, calendar, holiday & HDH/CDH features
│   ├── evaluation/
│   │   ├── eda_summary.py          # Quantitative EDA & ADF stationarity diagnostics
│   │   ├── metrics.py              # MAE/RMSE/MAPE, Pinball, walk-forward CV, block bootstrap, slicing
│   │   └── plots.py                # Matplotlib/Seaborn report figure generators
│   ├── models/
│   │   ├── baselines.py            # Seasonal Naive baseline
│   │   ├── train.py                # Walk-forward CV, MLflow tracking, CQR calibration & retraining
│   │   └── predict.py              # ChampionBundle inference & CQR monotone quantile helper
│   └── serving/
│       ├── api.py                  # FastAPI REST service (/health, /model/info, /predict)
│       └── schemas.py              # Pydantic request/response contracts
├── tests/
│   ├── test_features_leakage.py    # Automated perturbation test guaranteeing 0 future leakage
│   ├── test_validation_and_metrics.py
│   └── test_api.py                 # FastAPI TestClient contract & CQR monotonicity tests
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── requirements.txt
```

---

## 🚀 Quickstart

### 1. Setup Environment
```bash
git clone <your-repo-url>
cd energy-demand-forecaster

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -e ".[dev]"
```

### 2. Run Data Ingestion, EDA Diagnostics & Model Training
```bash
# Download OPSD load + weather data, validate schema, and export compact Parquet
python -m energy_forecast.data.ingest

# Generate quantitative EDA & ADF stationarity diagnostics
python -m energy_forecast.evaluation.eda_summary

# Run 5-fold walk-forward CV, MLflow tracking, CQR calibration, 2019 test evaluation & plots
python -m energy_forecast.models.train
```

### 3. Launch MLflow UI, FastAPI Service, or Streamlit Dashboard
```bash
# Inspect all experiment runs locally
mlflow ui --backend-store-uri ./mlruns --port 5000

# Start FastAPI prediction server (docs at http://localhost:8000/docs)
uvicorn energy_forecast.serving.api:app --host 0.0.0.0 --port 8000

# Launch interactive Streamlit dashboard (http://localhost:8501)
streamlit run app/streamlit_app.py
```

### 4. Run via Docker Compose
```bash
docker compose up --build
# FastAPI docs:        http://localhost:8000/docs
# Streamlit dashboard: http://localhost:8501
```

### 5. Run Linting & Automated Tests (Including Anti-Leakage Suite)
```bash
ruff check src app tests
pytest -v
```
