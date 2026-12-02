"""Dashboard Streamlit interaktif (Bahasa Indonesia) untuk Peramalan Permintaan Listrik Jerman."""

from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

from energy_forecast.config import get_project_root, load_config
from energy_forecast.models.predict import (
    forecast_from_history,
    load_champion_bundle,
    run_live_forecast_and_monitor,
)

st.set_page_config(
    page_title="Peramalan Permintaan Listrik Jerman",
    page_icon="⚡",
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


@st.cache_data(ttl=900, show_spinner="Mengambil data beban listrik & prakiraan cuaca Jerman secara real-time...")
def fetch_live_prediction_cached(horizon_hours: int = 24, backtest_hours: int = 48) -> dict:
    cfg, bundle, *_ = load_assets()
    return run_live_forecast_and_monitor(
        bundle=bundle,
        config=cfg,
        horizon_hours=horizon_hours,
        backtest_hours=backtest_hours,
    )


def main() -> None:
    st.title("⚡ Peramalan Permintaan Listrik Per Jam — Jerman (Live & OPSD)")
    st.caption(
        "Sistem peramalan beban listrik probabilistik 24 jam ke depan dengan inferensi real-time "
        "(Fraunhofer ISE Energy-Charts + Open-Meteo), interval P10–P90 terkalibrasi (CQR), dan benchmark OPSD 2015–2019."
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
            Dashboard ini mendukung **dua mode**:
            1. **Mode Real-Time (Live):** Mengambil beban listrik aktual Jerman terkini dari *Energy-Charts* + prakiraan cuaca 24 jam dari *Open-Meteo* untuk memprediksi 24 jam ke depan secara langsung.
            2. **Mode Evaluasi Offline (2019):** Pengujian ulang ketat pada data uji OPSD 2019 + simulasi perubahan suhu (*What-If*).

            **Istilah Utama:**
            * **MW (Megawatt):** Satuan beban/daya listrik nasional.
            * **MAE / MAPE (%):** Rata-rata error absolut & persentase (makin kecil makin akurat).
            * **Interval P10–P90 (80%):** Batas bawah–atas risiko beban listrik hasil kalibrasi *Conformalized Quantile Regression (CQR)*.
            * **ENTSO-E TSO:** Prakiraan resmi operator jaringan listrik Eropa.
            """
        )
        st.divider()
        st.caption(
            f"Model Champion: {bundle.champion_name.upper()}\n\n"
            f"Data Latih + Validasi: OPSD 2015–2018\n\n"
            f"Data Uji Offline: OPSD 2019 (8.760 jam)\n\n"
            f"Jumlah Fitur: {len(bundle.feature_cols)} fitur"
        )

    test_eval = benchmark["test_evaluation"]
    champ_m = test_eval["champion"]
    quant_m = test_eval["champion_quantiles"]
    tso_m = test_eval["entsoe_tso_official"]
    naive_m = test_eval["seasonal_naive_168h"]

    # Baris Ringkasan KPI Offline Benchmark
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Model Terbaik", bundle.champion_name.upper())
    c2.metric(
        "MAE Data Uji 2019",
        f"{champ_m['mae_mw']:,.0f} MW",
        delta=f"{champ_m['mae_mw'] - naive_m['mae_mw']:,.0f} MW vs Baseline 168j",
        delta_color="inverse",
        help="Rata-rata kesalahan absolut pada data uji offline 2019 (semakin rendah semakin baik).",
    )
    c3.metric(
        "MAPE Data Uji 2019",
        f"{champ_m['mape_pct']:.2f}%",
        delta=f"Ref. TSO: {tso_m['mape_pct']:.2f}%",
        delta_color="off",
        help="Persentase rata-rata kesalahan relatif terhadap beban aktual 2019.",
    )
    raw_cov = test_eval.get("champion_quantiles_raw", {}).get("coverage_80_pct")
    cov_delta = f"Kalibrasi CQR (mentah {raw_cov:.1f}%)" if raw_cov is not None else "Target: 80,0%"
    c4.metric(
        "Cakupan P10–P90 (2019)",
        f"{quant_m['coverage_80_pct']:.1f}%",
        delta=cov_delta,
        delta_color="off",
        help="Persentase jam aktual 2019 yang berada dalam pita ketidakpastian P10–P90 (target >= 80%).",
    )
    c5.metric(
        "Kecepatan Prediksi",
        f"{bundle.metadata['operational_metrics']['inference_ms_per_1k']:.1f} ms / 1rb baris",
        help="Waktu inferensi CPU lokal untuk memprediksi 1.000 jam sekaligus.",
    )

    tab_live, tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🔴 Prediksi Real-Time (Live 24 Jam)",
            "🧪 Simulasi Uji 2019 & What-If Suhu",
            "🏆 Perbandingan Model & Trade-Off",
            "🔍 Analisis Error per Segmen",
            "🧠 Faktor Penggerak (SHAP)",
        ]
    )

    with tab_live:
        col_head, col_btn = st.columns([4, 1])
        with col_head:
            st.subheader("Peramalan Real-Time 24 Jam ke Depan & Monitor Akurasi Live 48 Jam")
            st.write(
                "Data beban listrik aktual Jerman ditarik langsung dari **Fraunhofer ISE Energy-Charts API** "
                "dan digabungkan dengan prakiraan cuaca 5 kota utama Jerman dari **Open-Meteo API** (cache otomatis 15 menit)."
            )
        with col_btn:
            st.write("")
            if st.button("🔄 Ambil Data Terbaru", use_container_width=True):
                fetch_live_prediction_cached.clear()
                st.rerun()

        try:
            live_res = fetch_live_prediction_cached(horizon_hours=24, backtest_hours=48)
        except (requests.RequestException, ValueError) as exc:
            st.error(
                f"Gagal mengambil data live dari API publik: {exc}\n\n"
                "Pastikan koneksi internet aktif lalu klik **Ambil Data Terbaru**."
            )
        else:
            meta = live_res["metadata"]
            live_fc = live_res["forecasts"]
            live_wf = live_res["future_weather"]
            recent_eval = live_res["recent_eval"]
            monitor = live_res["live_monitor_metrics"]

            latest_utc = pd.Timestamp(meta["latest_actual_utc"])
            latest_wib = latest_utc.tz_convert("Asia/Jakarta")

            lc1, lc2, lc3, lc4 = st.columns(4)
            lc1.metric(
                "Beban Aktual Terakhir",
                f"{meta['latest_actual_load_mw']:,.0f} MW",
                delta=f"Update: {latest_wib.strftime('%d %b %H:%M')} WIB",
                delta_color="off",
            )
            lc2.metric(
                "Puncak Prediksi 24 Jam",
                f"{live_fc['pred_mw'].max():,.0f} MW",
                delta=f"Batas Risiko P90: {live_fc['pred_p90_mw'].max():,.0f} MW",
                delta_color="off",
            )
            ren_val = f"{meta['latest_renewable_share_pct']:.1f}%" if meta["latest_renewable_share_pct"] is not None else "N/A"
            lc3.metric(
                "Porsi Energi Terbarukan",
                ren_val,
                delta="Jaringan Listrik Jerman",
                delta_color="off",
            )
            if monitor is not None:
                lc4.metric(
                    "MAPE Live 48 Jam Terakhir",
                    f"{monitor['mape_pct']:.2f}%",
                    delta=f"MAE {monitor['mae_mw']:,.0f} MW | Cakupan {monitor['coverage_80_pct']:.0f}%",
                    delta_color="off",
                )

            # Gabungkan 48 jam terakhir (backtest live) + 24 jam ke depan (forecast live) dalam 1 grafik
            combined_preds = (
                pd.concat(
                    [recent_eval[["pred_mw", "pred_p10_mw", "pred_p50_mw", "pred_p90_mw"]], live_fc]
                )
                if not recent_eval.empty
                else live_fc
            )

            fig_live = go.Figure()
            fig_live.add_trace(
                go.Scatter(
                    x=combined_preds.index,
                    y=combined_preds["pred_p90_mw"],
                    mode="lines",
                    line={"width": 0},
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
            fig_live.add_trace(
                go.Scatter(
                    x=combined_preds.index,
                    y=combined_preds["pred_p10_mw"],
                    mode="lines",
                    line={"width": 0},
                    fill="tonexty",
                    fillcolor="rgba(31, 119, 180, 0.22)",
                    name="Rentang Ketidakpastian P10–P90 (CQR)",
                )
            )
            if not recent_eval.empty:
                fig_live.add_trace(
                    go.Scatter(
                        x=recent_eval.index,
                        y=recent_eval["load_mw"],
                        mode="lines+markers",
                        name="Beban Aktual Live (48 Jam Terakhir)",
                        line={"color": "#111111", "width": 2.5},
                        marker={"size": 4},
                    )
                )
            fig_live.add_trace(
                go.Scatter(
                    x=combined_preds.index,
                    y=combined_preds["pred_mw"],
                    mode="lines+markers",
                    name="Prediksi Model Champion (Live)",
                    line={"color": "#1f77b4", "width": 2.4, "dash": "dash"},
                    marker={"size": 4},
                )
            )
            fig_live.add_vline(
                x=latest_utc.timestamp() * 1000,
                line_width=2,
                line_dash="dot",
                line_color="#d62728",
                annotation_text="Batas Aktual → Prediksi 24 Jam",
                annotation_position="top right",
            )
            fig_live.update_layout(
                height=480,
                xaxis_title="Waktu (UTC)",
                yaxis_title="Beban Listrik Jerman (MW)",
                hovermode="x unified",
                legend={"orientation": "h", "y": 1.10},
            )
            st.plotly_chart(fig_live, use_container_width=True)

            if monitor is not None and (monitor["coverage_80_pct"] < 65.0 or abs(monitor["bias_mw"]) > 750.0):
                st.warning(
                    f"**Sinyal Monitoring Drift (MLOps):** Pada 48 jam live terakhir, rata-rata error masih baik "
                    f"(**MAPE {monitor['mape_pct']:.2f}%**, MAE **{monitor['mae_mw']:,.0f} MW**), namun terdeteksi "
                    f"pergeseran bias (**{monitor['bias_mw']:+,.0f} MW**) dan cakupan interval **{monitor['coverage_80_pct']:.1f}%**. "
                    f"Hal ini wajar karena model dilatih pada data historis OPSD 2015–2018 sementara beban jaringan tahun terkini "
                    f"mengalami *concept drift* (elektrifikasi/heat-pump & perbedaan sumber cuaca) — sinyal ini berguna di produksi "
                    f"untuk memicu *retraining* & rekalibrasi CQR berkala."
                )

            st.markdown("#### 📋 Tabel Prakiraan Beban Listrik 24 Jam ke Depan")
            table_df = pd.DataFrame(
                {
                    "Waktu Berlin (CET/CEST)": live_fc.index.tz_convert("Europe/Berlin").strftime("%Y-%m-%d %H:%M"),
                    "Waktu Indonesia (WIB)": live_fc.index.tz_convert("Asia/Jakarta").strftime("%Y-%m-%d %H:%M"),
                    "Prakiraan Suhu (°C)": live_wf["temperature_c"].round(1).values,
                    "Radiasi Matahari (W/m²)": (live_wf["radiation_direct_wm2"] + live_wf["radiation_diffuse_wm2"]).round(0).values,
                    "Prediksi Beban (MW)": live_fc["pred_mw"].round(0).values,
                    "Batas Bawah P10 (MW)": live_fc["pred_p10_mw"].round(0).values,
                    "Batas Atas P90 (MW)": live_fc["pred_p90_mw"].round(0).values,
                }
            )
            st.dataframe(table_df, use_container_width=True, hide_index=True)

            csv_bytes = table_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Unduh Prakiraan 24 Jam (CSV)",
                data=csv_bytes,
                file_name=f"prakiraan_listrik_jerman_{latest_utc.strftime('%Y%m%d_%H%M')}UTC.csv",
                mime="text/csv",
            )

    with tab1:
        st.subheader("Simulasi Peramalan 24 Jam & Skenario Perubahan Suhu (Data Uji Offline 2019)")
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
