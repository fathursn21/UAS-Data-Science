# Prediksi Risiko Alih Fungsi Lahan Pasca-Karhutla Menjadi Perkebunan Kelapa Sawit

Proyek Akhir / UAS Mata Kuliah **Data Science** (Semester 5, Teknologi Rekayasa Perangkat Lunak) menggunakan kerangka **ML Lifecycle (L-M-O-P: Learning Problem – Model Design – Optimization – Predict & Evaluate)** yang selaras dengan **SDG 15 (*Life on Land* — Target 15.1 & 15.2)**.

- **Mahasiswa:** Fathur Roshin Haddinanta (`244311014`) & Prima Afda Mukhlisan (`244311024`)
- **Dosen Pengampu:** Gus Nanang Syaifuddiin, S.Kom., M.Kom.
- **Cakupan Studi:** 4 Provinsi Prioritas (`Riau`, `South Sumatra`, `Central Kalimantan`, `West Kalimantan`), tahun kebakaran `2012–2018`, unit observasi **burn-cell 500 m × 500 m per tahun** (`438.037` sel bersih, `74` fitur kausal, `0%` missing values, prevalensi kelas positif `2,07%`).

---

## Ringkasan Metodologi & Perlindungan Anti-Leakage

1. **Integrasi 4 Sumber Data Publik Terbuka:** NASA FIRMS VIIRS (Kaggle), Peta Tahun Tanam Sawit 1990–2021 (Zenodo, Descals et al. 2024) + Trase Earth, OpenStreetMap Geofabrik (Sumatra & Kalimantan), serta NASA POWER Agroclimatology.
2. **Tiga Lapis Anti-Leakage:**
   - Eksklusi `76.142` sel yang sudah memiliki tutupan sawit ≥ 10% pra-kebakaran (`1989 <= YoP <= t`).
   - Jeda temporal `GAP_YEARS = 1` (seluruh fitur konteks sawit hanya membaca `YoP <= t - 1`).
   - **Spatial Block Split (~22 km × 22 km)** via `StratifiedGroupKFold` (`0` blok spasial tumpang tindih antara Train `734` blok, Validation `145` blok, dan Test `148` blok) + hanya memakai jalan utama OSM (`dist_to_major_road_km`).
3. **Tiga Arsitektur Model yang Dibandingkan:**
   - **Model 1 — Baseline:** *Logistic Regression* (Regularisasi L2, tuning `C = 0.05` + OOF threshold `0.1550`).
   - **Model 2 — Advanced ML:** *XGBoost Classifier* (GPU `hist`, Randomized Search 5-Fold Spatial CV, kalibrasi *prior log-odds*, 5-Fold Spatial Bag, OOF threshold `0.1477`).
   - **Model 3 — Deep Learning (PyTorch):** *Tabular ResNet-MLP 4-Layer* (`168.961` parameter, `PreActResBlock + SiLU + BatchNorm + Dropout 0.35 + Input Noise 0.05 + AdamW + Binary Focal Loss + Platt Scaling + CosineAnnealingLR + Early Stopping`, 5-Fold Spatial Bag, OOF threshold `0.1912`).

---

## Hasil Utama (Held-Out Test Set — `62.394` Sel, `148` Blok Spasial Baru)

| Model (Sesudah Tuning) | Thr OOF | Precision | Recall | F1-Score | PR-AUC | Lift | ROC-AUC | MCC | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline — Logistic Regression Tuned** | `0.1550` | `0.2826` | **`0.4147`** | `0.3361` | **`0.2841`** | **`12.50×`** | `0.9191` | **`0.3239`** | **`0.0187`** |
| **Advanced — XGBoost Tuned 5-Fold Bag** | `0.1477` | `0.2804` | `0.3695` | `0.3188` | `0.2578` | `11.34×` | `0.9248` | `0.3038` | `0.0191` |
| **Deep Learning — ResMLP Single + Platt** | `0.1912` | **`0.2885`** | `0.4034` | **`0.3364`** | `0.2634` | `11.59×` | `0.9232` | `0.3230` | `0.0190` |
| **Deep Learning — ResMLP 5-Fold Spatial Bag (Terpilih)** | `0.1912` | `0.2831` | `0.4041` | `0.3329` | `0.2738` | `12.05×` | **`0.9258`** | `0.3199` | `0.0190` |

- **Efisiensi Operasional SDG 15 (Test Set):** Dengan *Deep Learning ResMLP 5-Fold Bag*, pengawasan pada **`14,44%`** area terbakar (`9.008` sel) sudah menangkap **`82,16%`** lahan yang berisiko dikonversi menjadi perkebunan sawit.
- Rincian lengkap Validation Set, Test Set, Slice Error Analysis per provinsi, Operating Points, dan analisis L-M-O-P tersedia di [docs/Laporan_Proyek_ML_LMOP.md](docs/Laporan_Proyek_ML_LMOP.md).

---

## Struktur Folder

```text
UAS-Data-Science/
├── app.py                                     # Aplikasi Web Streamlit 3-Tab (Early-Warning SDG 15)
├── src/
│   ├── preprocessing.py                       # Pipeline feature engineering & winsorizing (identik NB 02)
│   └── predictor.py                           # Arsitektur PyTorch ResMLP, kalibrasi & loader 3 model (CPU)
├── artifacts/
│   ├── preprocessor_params.json               # Parameter preprocessing portabel (74 fitur, lintas versi Python/Pandas)
│   ├── dl_spatial_bag_5fold.pt                # Model 3 Deep Learning Terbaik (TabularResMLP 5-Fold Spatial Bag)
│   ├── sample_input.csv                       # 12 contoh titik karhutla (4 provinsi) untuk demo Tab 2
│   ├── best_params_colab.json                 # Metadata spw & threshold XGBoost
│   └── README.md                              # Panduan artefak inferensi Streamlit
├── data/
│   └── processed/
│       └── karhutla_palm_conversion.parquet   # Dataset kerja bersih (438.037 sel, 60 kolom, 52,12 MB)
├── docs/
│   ├── Laporan_Proyek_ML_LMOP.md              # Laporan lengkap L-M-O-P (Bab 1–12 & Lampiran)
│   ├── 09_LAMPIRAN_B.md                       # Formulir pengajuan ide (Checkpoint 1)
│   └── 09_minggu9.md                          # Catatan progres awal
├── notebooks/
│   ├── 01_learning_problem_eda.ipynb          # [L] Audit kualitas data & 4 visualisasi EDA
│   ├── 02_data_preparation.ipynb              # [L] Spatial Block Split 22 km & 74 fitur bersih
│   ├── 03_model_design_baseline_ml.ipynb      # [M+O] Model 1: Logistic Regression
│   ├── 03_model_design_advanced_ml.ipynb      # [M+O] Model 2: XGBoost Classifier (GPU)
│   ├── 04_deep_learning.ipynb                 # [M+O] Model 3: Deep Learning PyTorch (GPU)
│   └── 05_evaluation_comparison.ipynb         # [P] Evaluasi Akhir Test Set & Komparasi 3 Model
├── reports/
│   ├── figures/                               # Plot EDA
│   ├── logreg/                                # Hasil & plot Model 1
│   ├── xgboost_cv/                            # Hasil & plot Model 2
│   ├── deep_learning/                         # Hasil, kurva training & plot Model 3
│   └── final_eval/                            # Hasil evaluasi akhir Test Set (Minggu 6)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Cara Menjalankan Aplikasi Web Streamlit (Setelah `git clone`)

```bash
git clone https://github.com/fathursn21/UAS-Data-Science.git
cd UAS-Data-Science
pip install -r requirements.txt
streamlit run app.py
```

---

## Reproducibility & Alur Eksperimen Notebook

- **Dataset Kerja Tersedia di Repositori:** `data/processed/karhutla_palm_conversion.parquet` (`438.037` baris × `60` kolom, `52,12 MB`) — hasil integrasi 4 sumber data publik terbuka (**NASA FIRMS VIIRS**, **Zenodo Global Oil Palm YoP 1990–2021**, **OpenStreetMap Geofabrik**, dan **NASA POWER Agroclimatology**).
- **Cara Menjalankan Ulang di Google Colab (Aktifkan Runtime T4 GPU, `SEED = 42`):**
  1. Setelah `git clone` (atau unduh repositori), unggah `data/processed/karhutla_palm_conversion.parquet` ke Google Drive di `MyDrive/UAS_DataScience/data/processed/` *(atau sesuaikan variabel path `BASE_DIR` di sel awal notebook)*.
  2. Jalankan 6 notebook secara berurutan:
     `01_learning_problem_eda.ipynb` → `02_data_preparation.ipynb` → `03_model_design_baseline_ml.ipynb` → `03_model_design_advanced_ml.ipynb` → `04_deep_learning.ipynb` → `05_evaluation_comparison.ipynb`.
- **Demo Cepat Tanpa Training Ulang:** Seluruh hasil eksekusi & visualisasi 6 notebook sudah tersimpan lengkap di `notebooks/` serta `reports/`, dan aplikasi web `streamlit run app.py` dapat langsung dijalankan menggunakan artefak siap pakai di `artifacts/` atau langsung akses lewat link ini: [https://uas-data-science-jxen9c2kghpqdijcqlqcv5.streamlit.app/](https://uas-data-science-jxen9c2kghpqdijcqlqcv5.streamlit.app/).
