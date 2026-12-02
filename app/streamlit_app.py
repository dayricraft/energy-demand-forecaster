"""Dashboard Streamlit interaktif (Bahasa Indonesia) untuk Peramalan Permintaan Listrik Jerman."""

from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from energy_forecast.config import get_project_root, load_config
from energy_forecast.models.predict import forecast_from_history, load_champion_bundle

st.set_page_config(
    page_title="Prediksi Permintaan Listrik Jerman",
    page_icon="",
    layout="wide",
)

HARI_ID = {
    "Monday": "Senin",
    "Tuesday": "Selasa",
    "Wednesday": "Rabu",
    "Thursday": "Kamis",
    "Friday": "Jumat",
    "Saturday": "Sabtu",
    "Sunday": "Minggu",
}

KATEGORI_ID = {
    "baseline": "Baseline Sederhana",
    "ml_candidate": "Model Machine Learning",
    "industry_benchmark": "Referensi Resmi Industri (TSO)",
}

SLICE_LABEL_ID = {
    "Weekday": "Hari Kerja",
    "Weekend": "Akhir Pekan",
    "German Holiday": "Hari Libur Nasional Jerman",
    "Regular Day": "Hari Biasa",
    "00-05 Night": "00–05 Dini Hari",
    "06-10 Morning Ramp": "06–10 Pagi (Kenaikan Beban)",
    "11-16 Midday": "11–16 Siang (Puncak Industri)",
    "17-21 Evening Peak": "17–21 Sore–Malam (Puncak Rumah Tangga)",
    "22-23 Late Evening": "22–23 Malam",
    "Winter": "Musim Dingin",
    "Spring": "Musim Semi",
    "Summer": "Musim Panas",
    "Autumn": "Musim Gugur",
}

CI_METRIC_ID = {
    "champion_mae_mw": "MAE Model Terbaik (MW)",
    "champion_mape_pct": "MAPE Model Terbaik (%)",
    "tso_mae_mw": "MAE Referensi Resmi ENTSO-E TSO (MW)",
    "naive168_mae_mw": "MAE Baseline Mingguan / Naive-168 Jam (MW)",
}


def _format_tanggal_id(ts: pd.Timestamp) -> str:
    hari = HARI_ID.get(ts.strftime("%A"), ts.strftime("%A"))
    return f"{ts.strftime('%Y-%m-%d')} ({hari})"


def _rename_slice_df(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows).copy()
    df["slice"] = df["slice"].map(lambda x: SLICE_LABEL_ID.get(x, x))
    return df.rename(
        columns={
            "slice": "Segmen",
            "n_hours": "Jumlah Jam",
            "mae_mw": "MAE (MW)",
            "rmse_mw": "RMSE (MW)",
            "mape_pct": "MAPE (%)",
            "smape_pct": "sMAPE (%)",
            "r2": "R²",
            "bias_mw": "Bias (MW)",
        }
    )


@st.cache_resource
def load_assets():
    root = get_project_root()
    cfg = load_config()
    bundle = load_champion_bundle(root / cfg.artifacts.models_dir / "champion_bundle.joblib")
    raw_df = pd.read_parquet(root / cfg.data.processed_path)
    test_preds = pd.read_parquet(root / cfg.artifacts.reports_dir / "test_predictions.parquet")
    with (root / cfg.artifacts.reports_dir / "benchmark_results.json").open("r", encoding="utf-8") as fh:
        benchmark = json.load(fh)
    shap_path = root / cfg.artifacts.reports_dir / "shap_importance.json"
    shap_items = json.loads(shap_path.read_text(encoding="utf-8")) if shap_path.exists() else []
    return cfg, bundle, raw_df, test_preds, benchmark, shap_items


def main() -> None:
    st.title(" Prediksi Permintaan Listrik Per Jam — Jerman (OPSD)")
    st.caption(
        "Sistem prediksi beban listrik probabilistik 24 jam ke depan berbasis Open Power System Data (OPSD) "
        "dengan rentang ketidakpastian P10–P90 terkalibrasi (CQR), validasi walk-forward, dan pembanding resmi ENTSO-E TSO."
    )

    try:
        cfg, bundle, raw_df, test_preds, benchmark, shap_items = load_assets()
    except FileNotFoundError as exc:
        st.error(
            f"Artefak model belum ditemukan: {exc}\n\n"
            "Jalankan dulu `python -m energy_forecast.data.ingest` dan `python -m energy_forecast.models.train`."
        )
        return

    with st.sidebar:
        st.header("ℹ️ Panduan Singkat")
        st.markdown(
            """
            Dashboard ini menampilkan hasil model **Machine Learning** untuk memprediksi konsumsi listrik Jerman **24 jam ke depan**.

            **Istilah Utama:**
            * **MW (Megawatt):** Satuan beban/daya listrik nasional.
            * **MAE:** Rata-rata selisih absolut prediksi vs aktual (makin kecil makin akurat).
            * **MAPE (%):** Rata-rata persentase error prediksi.
            * **Interval P10–P90 (80%):** Rentang batas bawah & batas atas risiko beban listrik yang sudah dikalibrasi dengan *Conformalized Quantile Regression (CQR)*.
            * **ENTSO-E TSO:** Prakiraan resmi dari operator jaringan listrik Eropa sebagai pembanding industri.
            """
        )
        st.divider()
        st.caption(f"Data Latih + Validasi: 2015–2018\n\nData Uji Murni: 2019 (8.760 jam)\n\nJumlah Fitur: {len(bundle.feature_cols)} fitur")

    test_eval = benchmark["test_evaluation"]
    champ_m = test_eval["champion"]
    quant_m = test_eval["champion_quantiles"]
    tso_m = test_eval["entsoe_tso_official"]
    naive_m = test_eval["seasonal_naive_168h"]

    # Baris Ringkasan KPI
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Model Terbaik", bundle.champion_name.upper())
    c2.metric(
        "MAE Data Uji 2019",
        f"{champ_m['mae_mw']:,.0f} MW",
        delta=f"{champ_m['mae_mw'] - naive_m['mae_mw']:,.0f} MW vs Baseline 168j",
        delta_color="inverse",
        help="Rata-rata kesalahan absolut pada data uji 2019 (semakin rendah semakin baik).",
    )
    c3.metric(
        "MAPE Data Uji 2019",
        f"{champ_m['mape_pct']:.2f}%",
        delta=f"Ref. TSO: {tso_m['mape_pct']:.2f}%",
        delta_color="off",
        help="Persentase rata-rata kesalahan relatif terhadap beban aktual.",
    )
    raw_cov = test_eval.get("champion_quantiles_raw", {}).get("coverage_80_pct")
    cov_delta = f"Kalibrasi CQR (mentah {raw_cov:.1f}%)" if raw_cov is not None else "Target: 80,0%"
    c4.metric(
        "Cakupan P10–P90",
        f"{quant_m['coverage_80_pct']:.1f}%",
        delta=cov_delta,
        delta_color="off",
        help="Persentase jam aktual yang jatuh di dalam pita ketidakpastian P10–P90 (target >= 80%).",
    )
    c5.metric(
        "Kecepatan Prediksi",
        f"{bundle.metadata['operational_metrics']['inference_ms_per_1k']:.1f} ms / 1rb baris",
        help="Waktu inferensi CPU lokal untuk memprediksi 1.000 jam sekaligus.",
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            " Simulasi Prediksi 24 Jam & Uji Suhu",
            " Perbandingan Model & Trade-Off",
            " Analisis Error per Segmen",
            " Faktor Penggerak (SHAP)",
        ]
    )

    with tab1:
        st.subheader("Simulasi Prediksi 24 Jam ke Depan & Skenario Perubahan Suhu (What-If)")
        st.write(
            "Pilih tanggal pada data uji 2019 yang belum pernah dilihat model saat pelatihan, "
            "lalu geser slider suhu untuk melihat respons beban listrik terhadap cuaca ekstrem."
        )
        col_ctrl1, col_ctrl2 = st.columns([1, 1])
        available_dates = sorted(test_preds.index.normalize().unique())
        default_idx = min(15, len(available_dates) - 1)
        selected_date = col_ctrl1.selectbox(
            "Pilih Tanggal Target Peramalan (Data Uji 2019)",
            options=available_dates,
            index=default_idx,
            format_func=_format_tanggal_id,
        )
        temp_delta = col_ctrl2.slider(
            "Simulasi Perubahan Suhu (°C)",
            min_value=-10.0,
            max_value=10.0,
            value=0.0,
            step=0.5,
            help="Geser suhu prakiraan per jam untuk melihat sensitivitas non-linear permintaan listrik (pemanas saat dingin / AC saat panas).",
        )

        target_ts = pd.date_range(start=selected_date, periods=24, freq="h", tz="UTC")
        hist_start = target_ts.min() - pd.Timedelta(hours=400)
        hist_end = target_ts.min() - pd.Timedelta(hours=1)
        history_slice = raw_df.loc[hist_start:hist_end]

        wf = raw_df.loc[target_ts, ["temperature_c", "radiation_direct_wm2", "radiation_diffuse_wm2"]].copy()
        wf["temperature_c"] = wf["temperature_c"] + temp_delta

        sim_preds = forecast_from_history(
            history_df=history_slice,
            target_timestamps=target_ts,
            weather_forecast=wf,
            bundle=bundle,
            config=cfg,
        )
        actual_slice = raw_df.loc[target_ts]

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=sim_preds.index,
                y=sim_preds["pred_p90_mw"],
                mode="lines",
                line={"width": 0},
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=sim_preds.index,
                y=sim_preds["pred_p10_mw"],
                mode="lines",
                line={"width": 0},
                fill="tonexty",
                fillcolor="rgba(31, 119, 180, 0.22)",
                name="Rentang Ketidakpastian P10–P90 (80%)",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=actual_slice.index,
                y=actual_slice["load_mw"],
                mode="lines+markers",
                name="Beban Aktual (MW)",
                line={"color": "#111111", "width": 2.5},
            )
        )
        fig.add_trace(
            go.Scatter(
                x=sim_preds.index,
                y=sim_preds["pred_mw"],
                mode="lines+markers",
                name=f"Prediksi Model Terbaik (ΔSuhu={temp_delta:+.1f}°C)",
                line={"color": "#1f77b4", "width": 2.5, "dash": "dash"},
            )
        )
        fig.add_trace(
            go.Scatter(
                x=actual_slice.index,
                y=actual_slice["tso_forecast_mw"],
                mode="lines",
                name="Prakiraan Resmi ENTSO-E TSO",
                line={"color": "#2ca02c", "width": 1.8, "dash": "dot"},
            )
        )
        fig.update_layout(
            height=460,
            xaxis_title="Waktu (UTC)",
            yaxis_title="Beban Listrik (MW)",
            hovermode="x unified",
            legend={"orientation": "h", "y": 1.10},
        )
        st.plotly_chart(fig, use_container_width=True)

        day_mae = float((sim_preds["pred_mw"] - actual_slice["load_mw"]).abs().mean())
        st.info(
            f"Prediksi Beban Puncak Harian: **{sim_preds['pred_mw'].max():,.0f} MW** "
            f"(Batas atas risiko P90: **{sim_preds['pred_p90_mw'].max():,.0f} MW**) | "
            f"Rata-rata Suhu Simulasi: **{wf['temperature_c'].mean():.1f}°C** | "
            f"MAE 24 Jam vs Aktual: **{day_mae:,.0f} MW**"
        )

    with tab2:
        st.subheader("Perbandingan Model pada Validasi 2018 (Baseline vs ML vs ENTSO-E TSO)")
        val_df = pd.DataFrame(benchmark["validation_benchmark"]).sort_values("mae_mw").copy()
        val_df["kategori_id"] = val_df["category"].map(lambda c: KATEGORI_ID.get(c, c))
        display_val = val_df[
            [
                "model",
                "kategori_id",
                "mae_mw",
                "rmse_mw",
                "mape_pct",
                "r2",
                "inference_ms_per_1k",
                "model_size_mb",
            ]
        ].rename(
            columns={
                "model": "Model",
                "kategori_id": "Kategori",
                "mae_mw": "MAE (MW)",
                "rmse_mw": "RMSE (MW)",
                "mape_pct": "MAPE (%)",
                "r2": "R²",
                "inference_ms_per_1k": "Latensi (ms / 1rb baris)",
                "model_size_mb": "Ukuran Model (MB)",
            }
        )
        st.dataframe(display_val, use_container_width=True, hide_index=True)

        fig_bench = px.bar(
            display_val,
            x="MAE (MW)",
            y="Model",
            color="Kategori",
            orientation="h",
            text_auto=".0f",
            title="Perbandingan MAE Validasi 2018 (MW) — Semakin Kecil Semakin Baik",
        )
        fig_bench.update_layout(yaxis={"categoryorder": "total descending"}, height=380)
        st.plotly_chart(fig_bench, use_container_width=True)

        st.subheader("Data Uji Murni 2019 — Interval Kepercayaan 95% (Block-Bootstrap)")
        st.caption(
            "Interval kepercayaan dihitung dengan block-bootstrap 24 jam untuk menjaga autokorelasi harian "
            "dan memastikan keunggulan model signifikan secara statistik."
        )
        ci_rows = [
            {
                "Metrik": CI_METRIC_ID.get(k, k),
                "Estimasi Titik": round(v["point"], 2),
                "Batas Bawah 95% CI": round(v["ci95_low"], 2),
                "Batas Atas 95% CI": round(v["ci95_high"], 2),
            }
            for k, v in test_eval["bootstrap_95_ci"].items()
        ]
        st.dataframe(pd.DataFrame(ci_rows), use_container_width=True, hide_index=True)

    with tab3:
        st.subheader("Analisis Error Operasional per Segmen (Data Uji 2019)")
        st.write(
            "Evaluasi tidak berhenti di angka rata-rata global — kita membedah kapan model paling akurat "
            "dan kapan error meningkat (misalnya saat hari libur nasional atau musim dingin)."
        )
        slices = test_eval["slice_analysis"]
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            st.markdown("**Berdasarkan Waktu dalam Sehari (CET/CEST)**")
            st.dataframe(_rename_slice_df(slices["period_of_day"]), use_container_width=True, hide_index=True)
            st.markdown("**Berdasarkan Jenis Hari (Hari Kerja vs Akhir Pekan)**")
            st.dataframe(_rename_slice_df(slices["day_type"]), use_container_width=True, hide_index=True)
        with col_s2:
            st.markdown("**Berdasarkan Musim**")
            st.dataframe(_rename_slice_df(slices["season"]), use_container_width=True, hide_index=True)
            st.markdown("**Berdasarkan Status Hari Libur**")
            st.dataframe(_rename_slice_df(slices["holiday_type"]), use_container_width=True, hide_index=True)

        res_df = test_preds.copy()
        res_df["Selisih Error (MW)"] = res_df["pred_mw"] - res_df["load_mw"]
        fig_res = px.histogram(
            res_df,
            x="Selisih Error (MW)",
            nbins=70,
            title="Distribusi Residual Data Uji 2019 (Prediksi − Aktual dalam MW)",
            labels={"count": "Jumlah Jam"},
        )
        fig_res.update_layout(yaxis_title="Jumlah Jam")
        st.plotly_chart(fig_res, use_container_width=True)

    with tab4:
        st.subheader("Pengaruh Fitur Global (TreeSHAP pada Data Uji 2019)")
        st.write(
            "Grafik di bawah menunjukkan seberapa besar rata-rata kontribusi absolut setiap fitur (dalam MW) "
            "terhadap keputusan prediksi model champion."
        )
        if shap_items:
            shap_df = pd.DataFrame(shap_items).head(15).rename(
                columns={
                    "feature": "Fitur",
                    "mean_abs_shap_mw": "Rata-rata |SHAP| (MW)",
                }
            )
            fig_shap = px.bar(
                shap_df,
                x="Rata-rata |SHAP| (MW)",
                y="Fitur",
                orientation="h",
                text_auto=".0f",
                title="15 Fitur Paling Berpengaruh terhadap Permintaan Listrik (MW)",
            )
            fig_shap.update_layout(yaxis={"categoryorder": "total ascending"}, height=520)
            st.plotly_chart(fig_shap, use_container_width=True)

            st.info(
                "**Interpretasi Utama:** Beban listrik di jam yang sama **1 minggu lalu (`load_lag_168h`)**, "
                "**2 minggu lalu (`load_lag_336h`)**, dan **kemarin (`load_lag_24h`)** menjadi sinyal terkuat, "
                "diikuti pola hari (`day_of_week`), hari libur (`is_holiday`), jam lokal (`hour_local`), serta "
                "radiasi matahari (`radiation_direct_wm2`) yang mencerminkan efek panel surya atap rumah tangga."
            )
        else:
            st.info("Analisis SHAP hanya tersedia untuk model berbasis pohon keputusan (LightGBM / XGBoost).")


if __name__ == "__main__":
    main()
