"""
Pipeline preprocessing & feature engineering yang identik dengan 02_data_preparation.ipynb.
Menjamin konsistensi 100% antara data latih Google Colab dan inferensi data baru di Streamlit.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List

import numpy as np
import pandas as pd

PROVINCES = [
    "Riau",
    "Sumatera Selatan",
    "Kalimantan Tengah",
    "Kalimantan Barat",
]

# Mapping tampilan Bahasa Indonesia <-> nama kanonis internal model (hasil latih Colab)
PROVINCE_ID_TO_MODEL = {
    "Riau": "Riau",
    "Sumatera Selatan": "South Sumatra",
    "Kalimantan Tengah": "Central Kalimantan",
    "Kalimantan Barat": "West Kalimantan",
}
PROVINCE_MODEL_TO_ID = {v: k for k, v in PROVINCE_ID_TO_MODEL.items()}

_PROVINCE_NORMALIZE_LOOKUP = {
    "riau": "Riau",
    "sumatera selatan": "South Sumatra",
    "sumatra selatan": "South Sumatra",
    "sumsel": "South Sumatra",
    "south sumatra": "South Sumatra",
    "kalimantan tengah": "Central Kalimantan",
    "kalteng": "Central Kalimantan",
    "central kalimantan": "Central Kalimantan",
    "kalimantan barat": "West Kalimantan",
    "kalbar": "West Kalimantan",
    "west kalimantan": "West Kalimantan",
}

PROVINCE_CENTROIDS = {
    "Riau": (0.45, 101.75),
    "Sumatera Selatan": (-3.05, 104.60),
    "Kalimantan Tengah": (-1.85, 113.45),
    "Kalimantan Barat": (-0.35, 110.55),
}


def normalize_province_for_model(name: Any) -> str:
    """Memetakan nama provinsi (Bahasa Indonesia / Inggris / singkatan) ke kunci internal model."""
    key = str(name).strip().lower()
    return _PROVINCE_NORMALIZE_LOOKUP.get(key, str(name).strip())


def format_province_id(name: Any) -> str:
    """Memetakan nama provinsi ke tampilan Bahasa Indonesia baku untuk UI Streamlit."""
    canonical = normalize_province_for_model(name)
    return PROVINCE_MODEL_TO_ID.get(canonical, str(name).strip())

# Kolom yang diimputasi dengan median per provinsi (fit pada Train di notebook 02)
IMPUTE_COLS = [
    "rainfall_30d_mm",
    "rainfall_90d_mm",
    "temp_max_c",
    "rh_avg_pct",
    "vpd_kpa",
    "monthly_prov_hotspots",
    "monthly_prov_high_conf",
    "monthly_prov_frp_sum",
    "trase_prov_palm_ha_prev",
    "trase_prov_palm_growth_1yr",
]

# Kolom miring ke kanan yang di-winsorize P99 lalu ditransformasi log1p (identik notebook 02)
SKEW_COLS = [
    "frp",
    "frp_mean",
    "frp_sum",
    "n_hotspots_cell",
    "n_fire_days_cell",
    "fire_span_days",
    "event_n_cells_1km",
    "event_frp_sum_1km",
    "event_n_cells_3km",
    "event_frp_mean_3km",
    "dist_to_palm_km",
    "dist_to_recent_palm_km",
    "dist_to_major_road_km",
    "dist_to_river_km",
    "dist_to_settlement_km",
    "dist_to_protected_km",
    "monthly_prov_hotspots",
    "monthly_prov_frp_sum",
    "trase_prov_palm_ha_prev",
]

# Nilai default wajar (median historis) untuk kolom pelengkap yang tidak diisi manual di form
FALLBACK_DEFAULTS: Dict[str, Any] = {
    "province": "Riau",
    "latitude": 0.45,
    "longitude": 101.75,
    "fire_year": 2015,
    "fire_month": 8,
    "confidence": "nominal",
    "n_hotspots_cell": 2,
    "n_fire_days_cell": 2,
    "fire_span_days": 3,
    "frp": 12.0,
    "bright_ti4": 339.0,
    "bright_ti4_mean": 335.5,
    "bright_ti5": 293.0,
    "night_fire_frac": 0.25,
    "fire_freq_past": 1,
    "burned_prev_1yr": 0,
    "fire_prev_3yr_1km": 1,
    "event_n_cells_1km": 2,
    "event_n_cells_3km": 10,
    "dist_to_palm_km": 1.94,
    "dist_to_recent_palm_km": 2.29,
    "palm_frac_3km": 0.048,
    "recent_palm_frac_3km": 0.015,
    "mean_palm_age_3km": 4.4,
    "dist_to_major_road_km": 1.98,
    "dist_to_river_km": 3.50,
    "dist_to_settlement_km": 5.00,
    "in_protected_area": 0,
    "dist_to_protected_km": 28.0,
    "rainfall_30d_mm": 93.3,
    "temp_max_c": 31.5,
    "rh_avg_pct": 83.7,
}


def compute_vpd_kpa(temp_c: float, rh_pct: float) -> float:
    """Menghitung Vapor Pressure Deficit (kPa) secara fisik menggunakan persamaan Tetens."""
    es = 0.6108 * math.exp((17.27 * float(temp_c)) / (float(temp_c) + 237.3))
    rh = max(5.0, min(100.0, float(rh_pct)))
    return round(es * (1.0 - rh / 100.0), 4)


def complete_raw_columns(df_in: pd.DataFrame) -> pd.DataFrame:
    """
    Melengkapi kolom mentah opsional agar user cukup mengisi parameter utama
    (baik lewat form simulasi maupun file CSV ringkas) tanpa error kolom hilang.
    """
    df = df_in.copy()

    # Pastikan provinsi valid & ternormalisasi ke kunci kanonis model (mendukung input Bahasa Indonesia & Inggris)
    if "province" not in df.columns and "provinsi" in df.columns:
        df["province"] = df["provinsi"]
    if "province" not in df.columns:
        df["province"] = FALLBACK_DEFAULTS["province"]
    df["province"] = (
        df["province"]
        .fillna(FALLBACK_DEFAULTS["province"])
        .map(normalize_province_for_model)
        .astype(str)
    )

    # Koordinat default sesuai centroid provinsi jika kosong
    if "latitude" not in df.columns:
        df["latitude"] = df["province"].map(lambda p: PROVINCE_CENTROIDS.get(format_province_id(p), (0.0, 108.5))[0])
    if "longitude" not in df.columns:
        df["longitude"] = df["province"].map(lambda p: PROVINCE_CENTROIDS.get(format_province_id(p), (0.0, 108.5))[1])

    # Isi nilai dasar
    for col, val in FALLBACK_DEFAULTS.items():
        if col not in df.columns:
            df[col] = val
        else:
            df[col] = df[col].fillna(val)

    # Normalisasi nilai confidence ke ['nominal', 'high']
    df["confidence"] = (
        df["confidence"]
        .astype(str)
        .str.strip()
        .str.lower()
        .where(lambda s: s.isin(["nominal", "high"]), "nominal")
    )

    # Turunan intensitas kebakaran bila belum disediakan
    if "high_conf_frac" not in df.columns:
        df["high_conf_frac"] = np.where(df["confidence"] == "high", 1.0, 0.0).astype(np.float32)
    else:
        df["high_conf_frac"] = df["high_conf_frac"].fillna(
            np.where(df["confidence"] == "high", 1.0, 0.0)
        )

    if "frp_mean" not in df.columns:
        df["frp_mean"] = (df["frp"].astype(float) * 0.85).clip(lower=0.1)
    else:
        df["frp_mean"] = df["frp_mean"].fillna((df["frp"].astype(float) * 0.85).clip(lower=0.1))

    if "frp_sum" not in df.columns:
        df["frp_sum"] = df["frp_mean"].astype(float) * np.maximum(df["n_hotspots_cell"].astype(float), 1.0)
    else:
        df["frp_sum"] = df["frp_sum"].fillna(
            df["frp_mean"].astype(float) * np.maximum(df["n_hotspots_cell"].astype(float), 1.0)
        )

    if "event_frp_sum_1km" not in df.columns:
        df["event_frp_sum_1km"] = df["frp_sum"].astype(float) * np.maximum(df["event_n_cells_1km"].astype(float), 1.0)
    else:
        df["event_frp_sum_1km"] = df["event_frp_sum_1km"].fillna(
            df["frp_sum"].astype(float) * np.maximum(df["event_n_cells_1km"].astype(float), 1.0)
        )

    if "event_frp_mean_3km" not in df.columns:
        df["event_frp_mean_3km"] = df["frp_mean"].astype(float)
    else:
        df["event_frp_mean_3km"] = df["event_frp_mean_3km"].fillna(df["frp_mean"].astype(float))

    # Pastikan jarak sawit baru >= jarak sawit eksisting secara konsisten
    df["dist_to_recent_palm_km"] = np.maximum(
        df["dist_to_recent_palm_km"].astype(float),
        df["dist_to_palm_km"].astype(float),
    )

    # Estimasi konsisten buffer multi-radius sawit jika hanya radius 3 km yang diberikan
    p3 = df["palm_frac_3km"].astype(float).clip(0.0, 1.0)
    r3 = np.minimum(df["recent_palm_frac_3km"].astype(float).clip(0.0, 1.0), p3)
    df["palm_frac_3km"] = p3
    df["recent_palm_frac_3km"] = r3

    # Semakin dekat ke sawit, kepadatan buffer kecil (0.5–1 km) lebih tinggi
    near_boost = 1.0 / (1.0 + df["dist_to_palm_km"].astype(float).clip(lower=0.0))
    for col, fallback_series in [
        ("palm_frac_05km", (p3 * (0.4 + 1.1 * near_boost)).clip(0.0, 0.95)),
        ("palm_frac_1km", (p3 * (0.6 + 0.7 * near_boost)).clip(0.0, 0.95)),
        ("palm_frac_5km", (p3 * 0.90).clip(0.0, 0.95)),
        ("palm_frac_10km", (p3 * 0.75).clip(0.0, 0.95)),
        ("recent_palm_frac_1km", (r3 * (0.6 + 0.7 * near_boost)).clip(0.0, 0.95)),
        ("recent_palm_frac_5km", (r3 * 0.88).clip(0.0, 0.95)),
        ("recent_palm_frac_10km", (r3 * 0.72).clip(0.0, 0.95)),
    ]:
        if col not in df.columns:
            df[col] = fallback_series
        else:
            df[col] = df[col].fillna(fallback_series)

    # Jarak kawasan lindung = 0 jika berada di dalam kawasan lindung
    df["in_protected_area"] = df["in_protected_area"].astype(int).clip(0, 1)
    df["dist_to_protected_km"] = np.where(
        df["in_protected_area"] == 1,
        0.0,
        df["dist_to_protected_km"].astype(float).clip(lower=0.0),
    )

    # Iklim pelengkap (rainfall_90d_mm & vpd_kpa) jika belum ada
    if "rainfall_90d_mm" not in df.columns:
        df["rainfall_90d_mm"] = (df["rainfall_30d_mm"].astype(float) * 3.1).clip(lower=0.0)
    else:
        df["rainfall_90d_mm"] = df["rainfall_90d_mm"].fillna(
            (df["rainfall_30d_mm"].astype(float) * 3.1).clip(lower=0.0)
        )

    if "vpd_kpa" not in df.columns:
        df["vpd_kpa"] = [
            compute_vpd_kpa(t, rh) for t, rh in zip(df["temp_max_c"], df["rh_avg_pct"])
        ]
    else:
        calc_vpd = pd.Series(
            [compute_vpd_kpa(t, rh) for t, rh in zip(df["temp_max_c"], df["rh_avg_pct"])],
            index=df.index,
        )
        df["vpd_kpa"] = df["vpd_kpa"].fillna(calc_vpd)

    # Kolom agregat makro provinsi: biarkan NaN jika tidak ada agar diisi median per provinsi dari prep_params
    for c in [
        "monthly_prov_hotspots",
        "monthly_prov_high_conf",
        "monthly_prov_frp_sum",
        "trase_prov_palm_ha_prev",
        "trase_prov_palm_growth_1yr",
    ]:
        if c not in df.columns:
            df[c] = np.nan

    return df


def _has_col_key(container: Any, key: str) -> bool:
    if isinstance(container, pd.DataFrame):
        return key in container.columns
    if isinstance(container, pd.Series):
        return key in container.index
    if isinstance(container, dict):
        return key in container
    return False


def apply_prep(Xin: pd.DataFrame, prep_params: Dict[str, Any]) -> pd.DataFrame:
    """
    Menjalankan imputasi, feature engineering kausal, winsorizing P99, dan log1p
    menggunakan parameter `prep_params` yang di-fit HANYA pada Train di notebook 02.
    Mendukung baik dict JSON portabel (`preprocessor_params.json`) maupun objek Pandas
    dari `prepared_splits.joblib`.
    """
    Xo = complete_raw_columns(Xin)

    med_by_prov = prep_params["median_by_province"]
    med_global = prep_params["median_global"]
    p99_caps = prep_params["p99_caps"]

    for c in IMPUTE_COLS:
        if c in Xo.columns and _has_col_key(med_by_prov, c):
            col_num = pd.to_numeric(Xo[c], errors="coerce")
            fill = Xo["province"].map(med_by_prov[c])
            Xo[c] = col_num.fillna(fill).fillna(float(med_global[c]))

    # 1. Fitur rasio intensitas & persistensi api
    Xo["fire_intensity_ratio"] = (Xo["bright_ti4"] / Xo["bright_ti5"].replace(0, np.nan)).fillna(1.0)
    Xo["temp_diff_ti4_ti5"] = Xo["bright_ti4_mean"] - Xo["bright_ti5"]
    Xo["frp_per_hotspot"] = Xo["frp_sum"] / np.maximum(Xo["n_hotspots_cell"], 1)
    Xo["hotspots_per_fire_day"] = Xo["n_hotspots_cell"] / np.maximum(Xo["n_fire_days_cell"], 1)

    # 2. Indikator kekeringan & siklikal musim
    Xo["is_extreme_dry"] = (Xo["rainfall_30d_mm"] < 50.0).astype(np.int8)
    Xo["is_drought_90d"] = (Xo["rainfall_90d_mm"] < 200.0).astype(np.int8)
    Xo["is_dry_season"] = Xo["fire_month"].isin([7, 8, 9, 10]).astype(np.int8)
    Xo["fire_month_sin"] = np.sin(2.0 * np.pi * Xo["fire_month"] / 12.0)
    Xo["fire_month_cos"] = np.cos(2.0 * np.pi * Xo["fire_month"] / 12.0)

    # 3. Fitur non-linear kedekatan sawit & aksesibilitas
    Xo["inv_dist_palm"] = 1.0 / (1.0 + Xo["dist_to_palm_km"].clip(lower=0))
    Xo["inv_dist_recent_palm"] = 1.0 / (1.0 + Xo["dist_to_recent_palm_km"].clip(lower=0))
    Xo["inv_dist_major_road"] = 1.0 / (1.0 + Xo["dist_to_major_road_km"].clip(lower=0))
    Xo["dist_ratio_recent_to_all"] = (
        Xo["dist_to_recent_palm_km"].clip(lower=0) / (Xo["dist_to_palm_km"].clip(lower=0) + 0.1)
    ).clip(upper=50.0)

    # 4. Pangsa ekspansi aktif & gradien kepadatan tepi sawit
    Xo["recent_share_3km"] = Xo["recent_palm_frac_3km"] / (Xo["palm_frac_3km"] + 0.005)
    Xo["recent_share_5km"] = Xo["recent_palm_frac_5km"] / (Xo["palm_frac_5km"] + 0.005)
    Xo["palm_grad_05_3km"] = Xo["palm_frac_05km"] - Xo["palm_frac_3km"]
    Xo["palm_grad_1_5km"] = Xo["palm_frac_1km"] - Xo["palm_frac_5km"]
    Xo["recent_grad_1_5km"] = Xo["recent_palm_frac_1km"] - Xo["recent_palm_frac_5km"]

    # 5. Interaksi spasio-klimatik
    Xo["access_x_near_palm"] = Xo["inv_dist_palm"] * Xo["inv_dist_major_road"]
    Xo["dry_x_near_palm"] = Xo["vpd_kpa"] * Xo["inv_dist_palm"]
    Xo["recent_x_near_palm"] = Xo["recent_palm_frac_3km"] * Xo["inv_dist_palm"]
    Xo["frp_share_prov_month"] = np.log1p(
        (Xo["event_frp_sum_1km"] / (Xo["monthly_prov_frp_sum"].clip(lower=0) + 1.0)).clip(0, 1.0)
    )

    # 6. Winsorizing P99 + log1p pada fitur right-skewed
    for c in SKEW_COLS:
        if c in Xo.columns and _has_col_key(p99_caps, c):
            Xo[c] = np.log1p(Xo[c].astype(float).clip(lower=0, upper=float(p99_caps[c])))

    return Xo


def transform_for_models(df_in: pd.DataFrame, prep_bundle: Dict[str, Any]) -> np.ndarray:
    """
    Mengubah DataFrame mentah (atau DataFrame 74 fitur yang sudah ter-scaling)
    menjadi matriks float32 berukuran (N, 74) siap masuk ke 3 model.
    """
    feature_names: List[str] = list(prep_bundle["feature_names"])

    # Jika user mengunggah CSV yang sudah berisi tepat 74 fitur ter-scaling (mis. potongan test.parquet)
    if all(f in df_in.columns for f in feature_names):
        return df_in[feature_names].to_numpy(dtype=np.float32)

    df_fe = apply_prep(df_in, prep_bundle["prep_params"])

    # Jalur utama portabel (bebas error versi pandas/sklearn/numpy): pure NumPy dari preprocessor_params.json
    if prep_bundle.get("format") == "portable_preprocessor_v1" or "preprocessor" not in prep_bundle:
        num_cols: List[str] = list(prep_bundle["num_cols"])
        mean = np.asarray(prep_bundle["scaler_mean"], dtype=np.float64)
        scale = np.asarray(prep_bundle["scaler_scale"], dtype=np.float64)
        scale_safe = np.where(scale == 0.0, 1.0, scale)

        X_num = df_fe[num_cols].to_numpy(dtype=np.float64)
        X_num_sc = (X_num - mean) / scale_safe

        ohe_col = str(prep_bundle.get("ohe_col", "province"))
        ohe_cats: List[str] = list(prep_bundle["ohe_categories"])
        prov_ser = df_fe[ohe_col].astype(str)
        X_ohe = np.column_stack([prov_ser.eq(cat).to_numpy(dtype=np.float64) for cat in ohe_cats])

        ord_col = str(prep_bundle.get("ord_col", "confidence"))
        ord_cats: List[str] = list(prep_bundle["ord_categories"])
        ord_map = {cat: float(idx) for idx, cat in enumerate(ord_cats)}
        X_ord = (
            pd.to_numeric(df_fe[ord_col].astype(str).map(ord_map), errors="coerce")
            .fillna(0.0)
            .to_numpy(dtype=np.float64)
            .reshape(-1, 1)
        )

        bin_cols: List[str] = list(prep_bundle["bin_cols"])
        X_bin = df_fe[bin_cols].to_numpy(dtype=np.float64)

        X_out = np.hstack([X_num_sc, X_ohe, X_ord, X_bin]).astype(np.float32)
        return np.nan_to_num(X_out, nan=0.0, posinf=0.0, neginf=0.0)

    # Jalur fallback joblib sklearn (jika preprocessor_params.json tidak ada)
    preprocessor = prep_bundle["preprocessor"]
    if hasattr(preprocessor, "feature_names_in_"):
        for col in preprocessor.feature_names_in_:
            if col not in df_fe.columns:
                df_fe[col] = 0
    X_sc = preprocessor.transform(df_fe).astype(np.float32)
    return np.nan_to_num(X_sc, nan=0.0, posinf=0.0, neginf=0.0)
