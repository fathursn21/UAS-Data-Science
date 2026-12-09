"""
Aplikasi Web Streamlit — Sistem Peringatan Dini (Early-Warning) Risiko Alih Fungsi Lahan
Pasca-Karhutla Menjadi Perkebunan Kelapa Sawit (SDG 15 — Target 15.1 & 15.2).

Menjalankan lokal:
    streamlit run app.py
"""
from __future__ import annotations

import inspect
from pathlib import Path
from typing import Dict, Any

import numpy as np
import pandas as pd
import streamlit as st

from src.predictor import ModelHub, assign_risk_category
from src.preprocessing import (
    PROVINCE_CENTROIDS,
    PROVINCES,
    compute_vpd_kpa,
    format_province_id,
    transform_for_models,
)

try:
    import pydeck as pdk
    HAS_PYDECK = True
except ImportError:
    HAS_PYDECK = False


# ==============================================================================
# KONFIGURASI HALAMAN & STYLE
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts"
REPORT_DIR = BASE_DIR / "reports"

st.set_page_config(
    page_title="Early-Warning Konversi Lahan Pasca-Karhutla (SDG 15)",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .risk-card {
        padding: 1.15rem 1.35rem;
        border-radius: 12px;
        border-left: 6px solid;
        background-color: rgba(128, 128, 128, 0.08);
        margin-bottom: 1rem;
    }
    .risk-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        color: #ffffff;
        font-weight: 700;
        font-size: 0.85rem;
        letter-spacing: 0.04em;
    }
    .small-muted {
        font-size: 0.86rem;
        opacity: 0.82;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Memuat model & preprocessor ke memori...")
def get_model_hub() -> ModelHub:
    return ModelHub(BASE_DIR)


def _stretch_kw(widget_fn) -> Dict[str, Any]:
    """Argumen lebar penuh yang aman lintas versi Streamlit (width='stretch' di v1.50+/2026, fallback lama)."""
    try:
        params = inspect.signature(widget_fn).parameters
    except (TypeError, ValueError):
        return {}
    parts = st.__version__.split(".")
    ver = (int(parts[0]), int(parts[1])) if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit() else (1, 50)
    if "width" in params and (ver >= (1, 50) or "use_container_width" not in params):
        return {"width": "stretch"}
    if "use_container_width" in params:
        return {"use_container_width": True}
    return {}


# ==============================================================================
# PRESET SKENARIO DEMO 1-KLIK (TAB 1)
# ==============================================================================
PRESETS: Dict[str, Dict[str, Any]] = {
    "high_riau": {
        "province": "Riau",
        "latitude": -0.1555,
        "longitude": 101.7854,
        "fire_year": 2012,
        "fire_month": 8,
        "dist_to_palm_km": 0.15,
        "dist_to_recent_palm_km": 0.25,
        "palm_frac_3km": 0.28,
        "recent_palm_frac_3km": 0.14,
        "dist_to_major_road_km": 1.2,
        "in_protected_area": False,
        "frp": 32.0,
        "n_hotspots_cell": 5,
        "n_fire_days_cell": 3,
        "rainfall_30d_mm": 42.0,
        "temp_max_c": 33.2,
        "rh_avg_pct": 76.0,
        "confidence": "high",
    },
    "high_kalteng": {
        "province": "Kalimantan Tengah",
        "latitude": -2.0898,
        "longitude": 112.0666,
        "fire_year": 2012,
        "fire_month": 6,
        "dist_to_palm_km": 0.20,
        "dist_to_recent_palm_km": 0.30,
        "palm_frac_3km": 0.22,
        "recent_palm_frac_3km": 0.11,
        "dist_to_major_road_km": 1.8,
        "in_protected_area": False,
        "frp": 24.0,
        "n_hotspots_cell": 4,
        "n_fire_days_cell": 2,
        "rainfall_30d_mm": 65.0,
        "temp_max_c": 32.5,
        "rh_avg_pct": 80.0,
        "confidence": "nominal",
    },
    "med_sumsel": {
        "province": "Sumatera Selatan",
        "latitude": -2.8500,
        "longitude": 104.7200,
        "fire_year": 2014,
        "fire_month": 9,
        "dist_to_palm_km": 1.20,
        "dist_to_recent_palm_km": 1.60,
        "palm_frac_3km": 0.08,
        "recent_palm_frac_3km": 0.03,
        "dist_to_major_road_km": 3.5,
        "in_protected_area": False,
        "frp": 18.0,
        "n_hotspots_cell": 3,
        "n_fire_days_cell": 2,
        "rainfall_30d_mm": 38.0,
        "temp_max_c": 33.0,
        "rh_avg_pct": 77.0,
        "confidence": "nominal",
    },
    "low_protected": {
        "province": "Kalimantan Barat",
        "latitude": -0.4142,
        "longitude": 110.9671,
        "fire_year": 2017,
        "fire_month": 7,
        "dist_to_palm_km": 11.50,
        "dist_to_recent_palm_km": 13.00,
        "palm_frac_3km": 0.00,
        "recent_palm_frac_3km": 0.00,
        "dist_to_major_road_km": 14.0,
        "in_protected_area": True,
        "frp": 8.0,
        "n_hotspots_cell": 1,
        "n_fire_days_cell": 1,
        "rainfall_30d_mm": 145.0,
        "temp_max_c": 30.2,
        "rh_avg_pct": 87.0,
        "confidence": "nominal",
    },
}


WIDGET_KEYS = [
    "province",
    "latitude",
    "longitude",
    "fire_year",
    "fire_month",
    "dist_to_palm_km",
    "dist_to_recent_palm_km",
    "palm_frac_3km",
    "recent_palm_frac_3km",
    "dist_to_major_road_km",
    "in_protected_area",
    "frp",
    "n_hotspots_cell",
    "n_fire_days_cell",
    "rainfall_30d_mm",
    "temp_max_c",
    "rh_avg_pct",
    "confidence",
]


def init_sim_state() -> None:
    default_preset = PRESETS["high_riau"]
    for k in WIDGET_KEYS:
        wk = f"w_{k}"
        if wk not in st.session_state:
            st.session_state[wk] = default_preset[k]
    if st.session_state.get("w_province") not in PROVINCES:
        st.session_state["w_province"] = format_province_id(st.session_state.get("w_province", "Riau"))


def apply_preset(preset_key: str) -> None:
    p = PRESETS[preset_key]
    for k in WIDGET_KEYS:
        st.session_state[f"w_{k}"] = p[k]


def render_risk_map(df_map: pd.DataFrame, zoom: float = 5.2) -> None:
    """Merender peta titik risiko berwarna (Merah = Tinggi, Oranye = Sedang, Hijau = Rendah)."""
    if df_map.empty or "latitude" not in df_map.columns or "longitude" not in df_map.columns:
        return

    plot_df = df_map.copy()
    plot_df["lat"] = plot_df["latitude"].astype(float)
    plot_df["lon"] = plot_df["longitude"].astype(float)

    color_lookup = {
        "TINGGI": [214, 39, 40, 220],
        "SEDANG": [255, 127, 14, 210],
        "RENDAH": [44, 160, 44, 195],
    }
    plot_df["color"] = plot_df["kategori_risiko"].map(lambda x: color_lookup.get(x, [31, 119, 180, 200]))
    plot_df["prob_pct"] = (plot_df["prob_konversi"] * 100.0).round(2)

    if HAS_PYDECK:
        records = []
        for _, row in plot_df.iterrows():
            dist_val = row.get("dist_to_palm_km", "-")
            dist_str = f"{float(dist_val):.2f}" if isinstance(dist_val, (int, float, np.number)) and not pd.isna(dist_val) else "-"
            records.append({
                "lat": float(row["lat"]),
                "lon": float(row["lon"]),
                "color": list(row["color"]),
                "province": format_province_id(row.get("province", row.get("provinsi", "-"))),
                "fire_year": str(row.get("fire_year", "-")),
                "prob_pct": float(row["prob_pct"]),
                "kategori_risiko": str(row["kategori_risiko"]),
                "dist_to_palm_km": dist_str,
            })
        view = pdk.ViewState(
            latitude=float(plot_df["lat"].mean()),
            longitude=float(plot_df["lon"].mean()),
            zoom=zoom,
            pitch=0,
        )
        layer = pdk.Layer(
            "ScatterplotLayer",
            data=records,
            get_position="[lon, lat]",
            get_fill_color="color",
            get_radius=12000 if zoom < 7 else 4500,
            radius_min_pixels=7,
            radius_max_pixels=22,
            pickable=True,
            stroked=True,
            get_line_color=[255, 255, 255, 200],
            line_width_min_pixels=1.5,
        )
        tooltip = {
            "html": (
                "<b>{province}</b> ({fire_year})<br/>"
                "Probabilitas: <b>{prob_pct}%</b><br/>"
                "Kategori Risiko: <b>{kategori_risiko}</b><br/>"
                "Jarak Sawit: {dist_to_palm_km} km"
            ),
            "style": {"backgroundColor": "#1e293b", "color": "white", "fontSize": "12px"},
        }
        st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view, tooltip=tooltip), **_stretch_kw(st.pydeck_chart))
    else:
        st.map(plot_df[["lat", "lon"]])


def render_missing_artifacts_notice(hub: ModelHub) -> None:
    if hub.prep_bundle is None:
        if "preprocessor" in hub.load_errors:
            st.error(
                "**File `prepared_splits.joblib` tidak terbaca** "
                "(kemungkinan karena perbedaan versi `pandas` / `scikit-learn` / `numpy`). "
                "Pastikan file portabel **`artifacts/preprocessor_params.json`** tersedia di folder `artifacts/`."
            )
        else:
            st.error(
                "**File preprocessor (`preprocessor_params.json` / `prepared_splits.joblib`) tidak ditemukan atau tidak terbaca** "
                "di folder `artifacts/`."
            )

    st.warning(
        """
        **Artefak model / preprocessor belum lengkap di folder `artifacts/`.**

        Agar Tab 1 & Tab 2 (Simulasi & Prediksi Massal) aktif sepenuhnya, pastikan file berikut tersedia
        di dalam folder **`artifacts/`**:
        1. `preprocessor_params.json` *(21 KB, format JSON portabel pengganti `prepared_splits.joblib`)* → **Wajib**
        2. `dl_spatial_bag_5fold.pt` *(3,3 MB — Model Deep Learning Terbaik: TabularResMLP 5-Fold)* → **Direkomendasikan**
        3. `logreg_baseline.joblib` *(2 KB)* & `xgboost_best.json` *(2,6 MB)* → *Opsional untuk pembanding 3 model*

        *(Sementara itu, **Tab 3 — Evaluasi Model & Visualisasi** sudah dapat langsung Anda buka sekarang!)*
        """
    )
    if hub.load_errors:
        with st.expander("Detail diagnosa pemuatan artefak"):
            for k, msg in hub.load_errors.items():
                st.code(f"{k}: {msg}")


# ==============================================================================
# HEADER UTAMA (TAMPIL INSTAN SEBELUM LOAD MODEL) & SIDEBAR
# ==============================================================================
init_sim_state()

st.title("🌿 Sistem Early-Warning Risiko Konversi Lahan Pasca-Karhutla")
st.caption(
    "Prediksi Probabilitas Alih Fungsi Lahan Bekas Kebakaran Menjadi Perkebunan Kelapa Sawit (1–3 Tahun Pasca-Karhutla) "
    "| **SDG 15 — Target 15.1 & 15.2** | 4 Provinsi Prioritas: Riau, Sumatera Selatan, Kalimantan Tengah, Kalimantan Barat"
)

hub = get_model_hub()

with st.sidebar:
    st.header("Pengaturan Prediksi")

    if hub.is_ready():
        model_names = list(hub.models.keys())
        selected_model = st.selectbox(
            "Model Aktif",
            options=model_names,
            index=0,
            help="Default: Model 3 Deep Learning (TabularResMLP 5-Fold Spatial Bag), pemenang ROC-AUC & ketahanan generalisasi Test Set.",
        )
        policy_mode = st.selectbox(
            "Kebijakan Operasional (Threshold OOF)",
            options=[
                "Optimal F1 (Seimbang)",
                "Target Recall 70% (Proaktif)",
                "Target Recall 80% (Perlindungan Maksimal)",
            ],
            index=0,
            help="Ambang batas dipilih murni dari Out-of-Fold Train tanpa leakage.",
        )
        thr_hi, thr_md = hub.get_thresholds(selected_model, policy_mode)
        st.info(
            f"**Ambang Risiko Aktif:**\n"
            f"- 🔴 Risiko Tinggi: `≥ {thr_hi * 100:.2f}%`\n"
            f"- 🟠 Risiko Sedang: `{thr_md * 100:.2f}% – {thr_hi * 100:.2f}%`\n"
            f"- 🟢 Risiko Rendah: `< {thr_md * 100:.2f}%`"
        )
    else:
        selected_model = None
        policy_mode = "Optimal F1 (Seimbang)"
        thr_hi, thr_md = 0.1912, 0.0279

    st.divider()
    st.subheader("Status Artefak")
    if hub.prep_bundle is not None:
        prep_label = hub.prep_path.name if hub.prep_path is not None else "preprocessor_params.json"
        st.write(f"✅ Preprocessor (`{prep_label}`)")
    elif "preprocessor" in hub.load_errors:
        st.write("⚠️ File `prepared_splits.joblib` tidak terbaca")
    else:
        st.write("⚠️ Preprocessor tidak ditemukan / tidak terbaca")
    if hub.models:
        for mk in hub.models:
            st.write(f"✅ {hub.models[mk]['short_name']}")
    else:
        st.write("⚠️ Belum ada file model di `artifacts/`")
    if hub.load_errors:
        with st.expander("⚠️ Detail Error Artefak"):
            for k, msg in hub.load_errors.items():
                st.code(f"{k}: {msg}")

    st.divider()
    st.caption(
        "**Catatan Etika:** Output model adalah *estimasi probabilitas risiko ekologis* untuk prioritas "
        "restorasi dan pencegahan dini KLHK/BRGM, **bukan** bukti hukum pidana tanpa verifikasi lapangan."
    )


# ==============================================================================
# TIGA TAB UTAMA
# ==============================================================================
tab1, tab2, tab3 = st.tabs([
    "🎯 1. Simulasi Risiko Titik (What-If)",
    "🗺️ 2. Peta Prioritas & Prediksi Massal (CSV)",
    "📊 3. Evaluasi Model & Visualisasi",
])


# ------------------------------------------------------------------------------
# TAB 1 — SIMULASI RISIKO TITIK KARHUTLA
# ------------------------------------------------------------------------------
with tab1:
    st.subheader("Simulasi Interaktif Titik Bekas Karhutla (Burn-Cell 500 m × 500 m)")
    st.markdown(
        "Ubah faktor geospasial, intensitas api, dan iklim di bawah — atau klik salah satu **preset skenario cepat** "
        "untuk melihat skor probabilitas risiko terkalibrasi secara langsung."
    )

    # Tombol preset cepat (callback langsung mengubah widget state secara instan)
    pcol1, pcol2, pcol3, pcol4 = st.columns(4)
    _btn_kw = _stretch_kw(st.button)
    pcol1.button("🔴 Risiko Tinggi (Riau)", on_click=apply_preset, args=("high_riau",), **_btn_kw)
    pcol2.button("🔴 Risiko Tinggi (Kalimantan Tengah)", on_click=apply_preset, args=("high_kalteng",), **_btn_kw)
    pcol3.button("🟠 Risiko Sedang (Sumatera Selatan)", on_click=apply_preset, args=("med_sumsel",), **_btn_kw)
    pcol4.button("🟢 Kawasan Lindung (Kalimantan Barat)", on_click=apply_preset, args=("low_protected",), **_btn_kw)

    c_loc, c_palm, c_fire = st.columns(3)
    with c_loc:
        st.markdown("**1. Lokasi & Waktu Kebakaran**")
        province = st.selectbox("Provinsi", PROVINCES, key="w_province")
        def_lat, def_lon = PROVINCE_CENTROIDS[province]
        lat = st.number_input("Latitude (WGS84)", min_value=-5.5, max_value=3.0, step=0.05, format="%.4f", key="w_latitude")
        lon = st.number_input("Longitude (WGS84)", min_value=99.5, max_value=116.5, step=0.05, format="%.4f", key="w_longitude")
        fire_year = st.slider(
            "Tahun Kebakaran (kalibrasi historis 2012–2018)",
            min_value=2012,
            max_value=2018,
            key="w_fire_year",
        )
        fire_month = st.slider("Bulan Kebakaran (1–12)", min_value=1, max_value=12, key="w_fire_month")

    with c_palm:
        st.markdown("**2. Faktor Sawit & Tata Ruang *(Terkuat)***")
        dist_palm = st.slider("Jarak ke Sawit Eksisting (km)", 0.0, 25.0, step=0.05, key="w_dist_to_palm_km")
        if st.session_state["w_dist_to_recent_palm_km"] < dist_palm:
            st.session_state["w_dist_to_recent_palm_km"] = dist_palm
        dist_recent = st.slider(
            "Jarak ke Sawit Baru 3 Thn Terakhir (km)",
            min_value=0.0,
            max_value=25.0,
            step=0.05,
            key="w_dist_to_recent_palm_km",
        )
        palm_frac_3km = st.slider("Fraksi Tutupan Sawit Radius 3 km", 0.0, 0.80, step=0.01, key="w_palm_frac_3km")
        if st.session_state["w_recent_palm_frac_3km"] > palm_frac_3km:
            st.session_state["w_recent_palm_frac_3km"] = palm_frac_3km
        recent_frac_3km = st.slider(
            "Fraksi Ekspansi Sawit Baru Radius 3 km",
            min_value=0.0,
            max_value=0.80,
            step=0.01,
            key="w_recent_palm_frac_3km",
        )
        dist_road = st.slider("Jarak ke Jalan Utama OSM (km)", 0.0, 22.0, step=0.1, key="w_dist_to_major_road_km")
        in_protected = st.checkbox("Berada di Dalam Kawasan Lindung / Taman Nasional", key="w_in_protected_area")

    with c_fire:
        st.markdown("**3. Intensitas Api & Kondisi Iklim**")
        frp = st.slider("Fire Radiative Power — FRP Puncak (MW)", 1.0, 120.0, step=1.0, key="w_frp")
        n_hotspots = st.slider("Jumlah Deteksi Hotspot dalam Sel 500 m", 1, 20, key="w_n_hotspots_cell")
        n_fire_days = st.slider("Jumlah Hari Aktif Terbakar", 1, 15, key="w_n_fire_days_cell")
        confidence = st.selectbox("Confidence Sensor VIIRS", ["nominal", "high"], key="w_confidence")
        rain_30d = st.slider("Curah Hujan 30 Hari (mm)", 0.0, 350.0, step=5.0, key="w_rainfall_30d_mm")
        temp_max = st.slider("Suhu Maksimum (°C)", 27.0, 37.0, step=0.1, key="w_temp_max_c")
        rh_avg = st.slider("Kelembapan Relatif (%)", 55.0, 98.0, step=0.5, key="w_rh_avg_pct")
        vpd_val = compute_vpd_kpa(temp_max, rh_avg)
        st.caption(f"VPD terhitung otomatis (Tetens): **{vpd_val:.3f} kPa** | Default centroid {province}: ({def_lat:.2f}, {def_lon:.2f})")

    st.divider()

    if not hub.is_ready():
        render_missing_artifacts_notice(hub)
    else:
        raw_row = pd.DataFrame([{
            "province": province,
            "latitude": lat,
            "longitude": lon,
            "fire_year": fire_year,
            "fire_month": fire_month,
            "dist_to_palm_km": dist_palm,
            "dist_to_recent_palm_km": dist_recent,
            "palm_frac_3km": palm_frac_3km,
            "recent_palm_frac_3km": recent_frac_3km,
            "dist_to_major_road_km": dist_road,
            "in_protected_area": int(in_protected),
            "dist_to_protected_km": 0.0 if in_protected else 28.0,
            "frp": frp,
            "n_hotspots_cell": n_hotspots,
            "n_fire_days_cell": n_fire_days,
            "fire_span_days": max(n_fire_days, int(n_fire_days * 1.5)),
            "confidence": confidence,
            "rainfall_30d_mm": rain_30d,
            "temp_max_c": temp_max,
            "rh_avg_pct": rh_avg,
            "vpd_kpa": vpd_val,
        }])

        X_one = transform_for_models(raw_row, hub.prep_bundle)
        prob_main = float(hub.predict_proba(selected_model, X_one)[0])
        risk_lbl, risk_col, risk_rec = assign_risk_category(prob_main, thr_hi, thr_md)

        res_left, res_right = st.columns([1.25, 1.0])
        with res_left:
            st.markdown(
                f"""
                <div class="risk-card" style="border-left-color: {risk_col};">
                    <span class="risk-badge" style="background-color: {risk_col};">RISIKO {risk_lbl}</span>
                    <h2 style="margin: 0.5rem 0 0.25rem 0;">Probabilitas Konversi Sawit: {prob_main * 100:.2f}%</h2>
                    <div class="small-muted">Model aktif: <b>{selected_model}</b> | Kebijakan: {policy_mode} (thr Tinggi ≥ {thr_hi * 100:.2f}%)</div>
                    <hr style="margin: 0.7rem 0; opacity: 0.25;"/>
                    <div><b>Rekomendasi Aksi SDG 15 (KLHK/BRGM):</b><br/>{risk_rec}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(min(max(prob_main, 0.0), 1.0))

            # Perbandingan lintas model yang tersedia pada titik simulasi ini
            comp_rows = []
            for mk in hub.models:
                pm = float(hub.predict_proba(mk, X_one)[0])
                th_m, tm_m = hub.get_thresholds(mk, policy_mode)
                rl_m, _, _ = assign_risk_category(pm, th_m, tm_m)
                comp_rows.append({
                    "Model": hub.models[mk]["short_name"],
                    "Probabilitas (%)": round(pm * 100.0, 2),
                    "Threshold Tinggi (%)": round(th_m * 100.0, 2),
                    "Kategori Risiko": rl_m,
                })
            comp_df = pd.DataFrame(comp_rows)
            st.markdown("**Perbandingan Prediksi Lintas Model pada Titik Ini:**")
            st.dataframe(comp_df, hide_index=True, **_stretch_kw(st.dataframe))

        with res_right:
            st.markdown("**Peta Lokasi Titik Simulasi:**")
            pt_df = raw_row[["province", "fire_year", "latitude", "longitude", "dist_to_palm_km"]].copy()
            pt_df["prob_konversi"] = prob_main
            pt_df["kategori_risiko"] = risk_lbl
            render_risk_map(pt_df, zoom=7.5)


# ------------------------------------------------------------------------------
# TAB 2 — PETA PRIORITAS & PREDIKSI MASSAL (CSV BATCH)
# ------------------------------------------------------------------------------
with tab2:
    st.subheader("Prediksi Massal Titik Karhutla & Pemetaan Prioritas Pengawasan")
    st.markdown(
        "Unggah file `.csv` berisi titik-titik bekas karhutla untuk mendapatkan peringkat probabilitas risiko terkalibrasi "
        "dan peta prioritas pengawasan, **atau klik tombol contoh data nyata** di bawah untuk langsung mencoba."
    )

    sample_path = ARTIFACT_DIR / "sample_input.csv"
    bcol1, bcol2, bcol3 = st.columns([1.4, 1.0, 1.0])
    uploaded_csv = bcol1.file_uploader("Upload file CSV titik karhutla", type=["csv"])
    use_sample = bcol2.button("📂 Gunakan Contoh Data Nyata (12 Titik)", **_stretch_kw(st.button))
    if sample_path.exists():
        bcol3.download_button(
            "⬇️ Download Template CSV",
            data=sample_path.read_bytes(),
            file_name="template_karhutla_input.csv",
            mime="text/csv",
            **_stretch_kw(st.download_button),
        )

    if use_sample:
        st.session_state["batch_use_sample"] = True
    if uploaded_csv is not None:
        st.session_state["batch_use_sample"] = False

    if not hub.is_ready():
        render_missing_artifacts_notice(hub)
    else:
        df_batch = None
        if uploaded_csv is not None:
            df_batch = pd.read_csv(uploaded_csv)
            st.success(f"Berhasil memuat `{uploaded_csv.name}` ({len(df_batch):,} baris).")
        elif st.session_state.get("batch_use_sample", False) and sample_path.exists():
            df_batch = pd.read_csv(sample_path)
            st.info(f"Menampilkan hasil prediksi pada contoh data bawaan (`artifacts/sample_input.csv`, {len(df_batch)} titik lintas 4 provinsi).")

        if df_batch is not None and len(df_batch) > 0:
            X_batch = transform_for_models(df_batch, hub.prep_bundle)
            probs = hub.predict_proba(selected_model, X_batch)

            out_df = df_batch.copy()
            if "province" in out_df.columns:
                out_df["province"] = out_df["province"].map(format_province_id)
            elif "provinsi" in out_df.columns:
                out_df["provinsi"] = out_df["provinsi"].map(format_province_id)
            out_df["prob_konversi"] = probs
            out_df["probabilitas_%"] = np.round(probs * 100.0, 2)
            cats, recs = [], []
            for pr in probs:
                rl, _, rec = assign_risk_category(float(pr), thr_hi, thr_md)
                cats.append(rl)
                recs.append(rec)
            out_df["kategori_risiko"] = cats
            out_df["rekomendasi_aksi"] = recs

            n_tot = len(out_df)
            n_hi = int((out_df["kategori_risiko"] == "TINGGI").sum())
            n_md = int((out_df["kategori_risiko"] == "SEDANG").sum())
            avg_p = float(np.mean(probs) * 100.0)

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Total Titik Dianalisis", f"{n_tot:,}")
            k2.metric("🔴 Risiko Tinggi", f"{n_hi:,}", f"{n_hi / n_tot * 100:.1f}% area")
            k3.metric("🟠 Risiko Sedang", f"{n_md:,}", f"{n_md / n_tot * 100:.1f}% area")
            k4.metric("Rata-rata Probabilitas", f"{avg_p:.2f}%")

            if {"latitude", "longitude"}.issubset(out_df.columns):
                st.markdown("**Peta Sebaran Titik Risiko (Merah = Tinggi | Oranye = Sedang | Hijau = Rendah):**")
                render_risk_map(out_df, zoom=4.8)

            filter_tier = st.multiselect(
                "Filter Kategori Risiko:",
                options=["TINGGI", "SEDANG", "RENDAH"],
                default=["TINGGI", "SEDANG", "RENDAH"],
            )
            filtered = out_df[out_df["kategori_risiko"].isin(filter_tier)].sort_values("prob_konversi", ascending=False)

            show_cols = [
                c
                for c in [
                    "lokasi_label",
                    "provinsi",
                    "province",
                    "fire_year",
                    "fire_month",
                    "dist_to_palm_km",
                    "dist_to_recent_palm_km",
                    "in_protected_area",
                    "probabilitas_%",
                    "kategori_risiko",
                    "rekomendasi_aksi",
                ]
                if c in filtered.columns
            ]
            st.markdown("**Daftar Peringkat Prioritas Lokasi Pengawasan & Restorasi:**")
            st.dataframe(
                filtered[show_cols].rename(columns={"province": "provinsi"}),
                hide_index=True,
                **_stretch_kw(st.dataframe),
            )

            st.download_button(
                "⬇️ Download Hasil Prediksi Lengkap (.csv)",
                data=out_df.sort_values("prob_konversi", ascending=False).to_csv(index=False).encode("utf-8"),
                file_name="hasil_prediksi_risiko_karhutla.csv",
                mime="text/csv",
            )


# ------------------------------------------------------------------------------
# TAB 3 — DASHBOARD EVALUASI MODEL & VISUALISASI
# ------------------------------------------------------------------------------
with tab3:
    st.subheader("Evaluasi Model & Visualisasi Analisis")
    sub1, sub2, sub3 = st.tabs([
        "🏆 Evaluasi Held-Out Test Set",
        "🧠 Optimasi Deep Learning",
        "🔍 EDA & Interpretabilitas",
    ])

    with sub1:
        test_csv = REPORT_DIR / "final_eval" / "test_comparison_3models.csv"
        gap_csv = REPORT_DIR / "final_eval" / "val_vs_test_gap.csv"
        op_csv = REPORT_DIR / "final_eval" / "operating_points_test_3models.csv"
        slice_csv = REPORT_DIR / "final_eval" / "slice_province_test_3models.csv"
        comp_png = REPORT_DIR / "final_eval" / "comparison_3models_test.png"
        cm_png = REPORT_DIR / "final_eval" / "confusion_matrix_3models_test.png"

        _df_kw = _stretch_kw(st.dataframe)
        _img_kw = _stretch_kw(st.image)
        if test_csv.exists():
            st.markdown("**Perbandingan Final 3 Model pada Held-Out Test Set (`62.394` sel, `148` blok spasial baru):**")
            st.dataframe(pd.read_csv(test_csv).round(4), hide_index=True, **_df_kw)

        if comp_png.exists():
            st.image(str(comp_png), caption="Perbandingan Kurva PR, ROC, Kalibrasi, & Ringkasan Metrik 3 Model (Test Set)", **_img_kw)
        if cm_png.exists():
            st.image(str(cm_png), caption="Confusion Matrix 3 Model pada Held-Out Test Set", **_img_kw)

        g1, g2 = st.columns(2)
        with g1:
            if gap_csv.exists():
                st.markdown("**Generalization Gap (Validation vs Test Set):**")
                st.dataframe(pd.read_csv(gap_csv).round(4), hide_index=True, **_df_kw)
        with g2:
            if op_csv.exists():
                st.markdown("**Operating Points Test Set (Kebijakan Target Recall):**")
                st.dataframe(pd.read_csv(op_csv).round(4), hide_index=True, **_df_kw)

        if slice_csv.exists():
            st.markdown("**Slice Error Analysis per Provinsi (Test Set):**")
            slice_df = pd.read_csv(slice_csv).round(4)
            if "Province" in slice_df.columns:
                slice_df["Province"] = slice_df["Province"].map(format_province_id)
                slice_df = slice_df.rename(columns={"Province": "Provinsi"})
            st.dataframe(slice_df, hide_index=True, **_df_kw)

    with sub2:
        dl_exp_csv = REPORT_DIR / "deep_learning" / "dl_experiments_val.csv"
        dl_ba_csv = REPORT_DIR / "deep_learning" / "dl_before_after_val.csv"
        if dl_exp_csv.exists():
            st.markdown("**Tabel Eksperimen Optimasi Deep Learning (Sebelum Tuning vs Exp-1 s/d Exp-4):**")
            st.dataframe(pd.read_csv(dl_exp_csv).round(4), hide_index=True, **_df_kw)
        if dl_ba_csv.exists():
            st.markdown("**Perbandingan Lengkap Deep Learning: Sebelum Tuning vs Sesudah Tuning:**")
            st.dataframe(pd.read_csv(dl_ba_csv).round(4), hide_index=True, **_df_kw)

        for fname, cap in [
            ("dl_training_monitoring_dashboard.png", "Dashboard Monitoring 6-Panel — Model Final Exp-4 TabularResMLP"),
            ("dl_before_after_learning_curves.png", "Kurva Belajar & Kontrol Overfitting: Sebelum vs Sesudah Tuning"),
            ("dl_before_after_bar.png", "Ringkasan Dampak Tuning & Penyusutan Overfitting Gap (+0.461 → +0.025)"),
            ("dl_permutation_importance_val.png", "Top 15 Permutation Feature Importance — TabularResMLP"),
        ]:
            p = REPORT_DIR / "deep_learning" / fname
            if p.exists():
                st.image(str(p), caption=cap, **_img_kw)

    with sub3:
        st.markdown("**Visualisasi Exploratory Data Analysis (EDA):**")
        e1, e2 = st.columns(2)
        eda_items = [
            ("eda_01_dist_palm_boxplot_kde.png", "1. Distribusi Jarak ke Sawit Eksisting (Median 0,36 km vs 2,01 km)"),
            ("eda_02_province_year_stacked_bar.png", "2. Laju Konversi per Provinsi & Tahun Kebakaran"),
            ("eda_03_correlation_heatmap.png", "3. Matriks Korelasi Peringkat Spearman"),
            ("eda_04_conversion_risk_curves.png", "4. Kurva Risiko Non-Linear Konversi Lahan"),
        ]
        for idx, (fn, cap) in enumerate(eda_items):
            p = REPORT_DIR / "figures" / fn
            if p.exists():
                (e1 if idx % 2 == 0 else e2).image(str(p), caption=cap, **_img_kw)

        st.markdown("**Interpretabilitas Fitur Model 1 (Koefisien LR) & Model 2 (Feature Importance XGBoost):**")
        m1, m2 = st.columns(2)
        p_lr = REPORT_DIR / "logreg" / "koefisien_val.png"
        p_xgb = REPORT_DIR / "xgboost_cv" / "feature_importance_val.png"
        if p_lr.exists():
            m1.image(str(p_lr), caption="Top 15 Koefisien Logistic Regression", **_img_kw)
        if p_xgb.exists():
            m2.image(str(p_xgb), caption="Top 15 Feature Importance XGBoost (Gain)", **_img_kw)
