## INFORMASI PROYEK

**Judul Proyek:**  
"Prediksi Risiko Alih Fungsi Lahan Pasca-Karhutla Menjadi Perkebunan Kelapa Sawit"
---
**Nama Mahasiswa:** Fathur Roshin Haddinanta & Prima Afda Mukhlisan  
**NIM:** 244311014 & 244311024  
**Program Studi:** Teknologi Rekayasa Perangkat Lunak  
**Mata Kuliah:** Data Science  
**Dosen Pengampu:** Gus Nanang Syaifuddiin, S.Kom., M.Kom.  
**Tahun Akademik:** 2026, Semester 5  
**Link GitHub Repository:** [https://github.com/fathursn21/UAS-Data-Science](https://github.com/fathursn21/UAS-Data-Science)  
**Link Video Pembahasan:** [https://youtu.be/vftY8xjXSiU](https://youtu.be/vftY8xjXSiU)  
**SDG yang Dipilih:** SDG 15 – Ekosistem Daratan (*Life on Land*)  
**Target SDG yang Relevan:** Target 15.1 (Pelestarian dan restorasi ekosistem daratan, hutan, dan lahan gambut) & Target 15.2 (Pengelolaan hutan berkelanjutan, penghentian deforestasi, dan restorasi hutan terdegradasi)

---

## 0. KERANGKA ML LIFECYCLE (L-M-O-P)

Laporan ini disusun mengikuti **ML Lifecycle** yang terdiri dari empat tahap berulang (iteratif):

| Tahap | Singkatan | Inti Pertanyaan | Bagian Laporan |
|-------|-----------|-----------------|----------------|
| **Learning Problem** | **L** | Apa target, objective, dan datanya? | Bab 2, 3, 4, 5 |
| **Model Design** | **M** | Model family/arsitektur apa, hypothesis space, dan inductive bias/asumsi apa? | Bab 6 (6.x.1 – 6.x.3) |
| **Optimization** | **O** | Bagaimana model dilatih: loss, optimizer, tuning, regularisasi, konvergensi? | Bab 6 (6.x.4 – 6.x.6) |
| **Predict & Evaluate** | **P** | Seberapa baik prediksi model berdasarkan metrik evaluasi? | Bab 7 |

```text
   L (Learning Problem) --> M (Model Design) --> O (Optimization) --> P (Predict & Evaluate)
          ^                                                                   |
          +--------------- iterasi / perbaikan berdasarkan hasil evaluasi ----+
```

**Catatan untuk mahasiswa:** Setiap bagian diberi label **[L]**, **[M]**, **[O]**, atau **[P]**. Pastikan Anda dapat menjelaskan keterkaitan antar tahap, misalnya bagaimana hasil **P** mendorong perbaikan pada **L/M/O** (Bab 7.5).

---

## 1. LEARNING OUTCOMES
Pada proyek ini, mahasiswa diharapkan dapat:
1. **[L]** Mengidentifikasi masalah nyata dari **ide sendiri** yang selaras dengan salah satu tujuan **SDGs** ([Agenda 2030 – sdgs.un.org/2030agenda](https://sdgs.un.org/2030agenda)), lalu merumuskan problem statement (target, objective, data) secara jelas
2. **[L]** Melakukan analisis dan eksplorasi data (EDA) secara komprehensif (**OPSIONAL**)
3. **[L]** Melakukan data preparation yang sesuai dengan karakteristik dataset
4. **[M]** Merancang tiga model machine learning dengan justifikasi hypothesis space dan inductive bias (**WAJIB**):
   - Model baseline
   - Model machine learning / advanced
   - Model deep learning (**WAJIB**)
5. **[O]** Mengoptimasi model secara sistematis (loss function, optimizer, hyperparameter tuning, regularisasi)
6. **[P]** Menggunakan metrik evaluasi yang relevan dengan jenis tugas ML dan menganalisis hasilnya
7. Melaporkan hasil eksperimen secara ilmiah dan sistematis
8. Mengunggah seluruh kode proyek ke GitHub (**WAJIB**)
9. Menerapkan prinsip software engineering dalam pengembangan proyek

---

## 2. PROJECT OVERVIEW  **[L]**

### 2.1 Latar Belakang

Kebakaran hutan dan lahan (karhutla) merupakan salah satu krisis ekologis tahunan yang paling krusial di Indonesia, terutama di provinsi-provinsi dengan luasan hutan tropis dan lahan gambut yang besar seperti Riau, Sumatera Selatan, Kalimantan Tengah, dan Kalimantan Barat. Selain melepaskan emisi gas rumah kaca dalam jumlah masif dan memicu bencana kabut asap lintas batas, karhutla sering kali menjadi titik awal dari perubahan penggunaan lahan (*land-use change*) yang permanen. Dalam banyak kasus, area bekas terbakar (*burn scars*) tidak dibiarkan mengalami suksesi alami atau restorasi ekosistem, melainkan beralih fungsi menjadi perkebunan monokultur, khususnya kelapa sawit (*Elaeis guineensis*), dalam kurun waktu 1 hingga 3 tahun pasca-kebakaran (Descals et al., 2024; Gaveau et al., 2022).

Dinamika konversi lahan pasca-karhutla dipengaruhi oleh interaksi kompleks antara faktor biofisik, iklim, dan aksesibilitas geografis. Studi menunjukkan bahwa kedekatan suatu lahan terbakar dengan perkebunan kelapa sawit eksisting, jaringan jalan, akses sungai, serta anomali cuaca kering ekstrem (seperti fenomena El Niño) berperan besar dalam menentukan apakah suatu area bekas kebakaran akan ditanami kelapa sawit atau tetap menjadi semak belukar dan hutan sekunder (Ramdani et al., 2026). Sayangnya, pemantauan konversi lahan saat ini umumnya bersifat reaktif, yaitu baru terdeteksi setelah kanopi kelapa sawit tumbuh dan tertangkap oleh citra satelit beberapa tahun kemudian.

Proyek ini menawarkan pendekatan proaktif berbasis *Machine Learning* dan *Deep Learning* untuk memprediksi probabilitas risiko alih fungsi lahan pasca-karhutla menjadi perkebunan kelapa sawit dalam jendela waktu 1–3 tahun setelah kebakaran terjadi. Dengan mengintegrasikan data historis titik panas (*hotspot*) dari NASA FIRMS, peta tahun tanam kelapa sawit resolusi tinggi (Descals et al., 2024; Zenodo) dan statistik luasan sawit provinsi (Trase Earth), faktor jarak geografis dari OpenStreetMap (Geofabrik), serta data agro-iklim bulanan dari NASA POWER, model prediktif yang dibangun dapat membantu instansi kehutanan (seperti KLHK dan BRGM) serta lembaga konservasi untuk mengidentifikasi area bekas terbakar yang berisiko tinggi mengalami konversi ilegal, sehingga intervensi restorasi lahan dan patroli pengawasan dapat diprioritaskan secara efektif.

**Referensi Ilmiah:**
> 1. Descals, A., Gaveau, D. L. A., Wich, S., Szantoi, Z., & Meijaard, E. (2024). Global mapping of oil palm planting year from 1990 to 2021. *Earth System Science Data*, 16(11), 5111–5129. https://doi.org/10.5194/essd-16-5111-2024
> 2. Gaveau, D. L. A., Locatelli, B., Salim, M. A., Husnayaen, Manurung, T., Descals, A., Angelsen, A., Meijaard, E., & Sheil, D. (2022). Slowing deforestation in Indonesia follows declining oil palm expansion and lower oil prices. *PLOS ONE*, 17(3), e0266178. https://doi.org/10.1371/journal.pone.0266178
> 3. Ramdani, R., Fatchurrochman, A., Purnomo, E. P., Amin, A. M., Al Hifdhi, H., Ariesca, R., & Kuncoro, O. B. (2026). Beyond the slash-and-burn narrative: evidence on forest and land fire drivers from oil palm enclaves in West Kalimantan, Indonesia. *Fire Ecology*, 22(1), 168. https://doi.org/10.1186/s42408-026-00600-6

### 2.2 Keterkaitan dengan SDGs (WAJIB)

| Komponen | Pertanyaan Panduan | Jawaban Anda |
|----------|--------------------|--------------|
| **SDG yang dipilih** | Goal nomor berapa dan apa namanya? | **SDG 15:** Ekosistem Daratan (*Protect, restore and promote sustainable use of terrestrial ecosystems, sustainably manage forests, combat desertification, and halt and reverse land degradation and halt biodiversity loss*). |
| **Target SDG** | Target (misal 3.4, 13.1) mana yang paling relevan? | **Target 15.1** (Pelestarian, restorasi, dan pemanfaatan berkelanjutan ekosistem daratan, khususnya hutan dan lahan gambut) dan **Target 15.2** (Menghentikan deforestasi dan merestorasi hutan yang terdegradasi). |
| **Masalah nyata** | Masalah konkret apa yang diangkat? Siapa yang terdampak? | Konversi lahan bekas karhutla menjadi perkebunan kelapa sawit dalam 1–3 tahun pasca-kebakaran di Riau, Sumatera Selatan, Kalimantan Tengah, dan Kalimantan Barat. Pihak yang terdampak meliputi masyarakat lokal sekitar hutan (dampak kabut asap, banjir, hilangnya mata pencaharian ekosistem), keanekaragaman hayati endemik, serta lembaga pemerintah (KLHK/BRGM) yang kesulitan memprioritaskan ribuan hektar lahan terbakar untuk direstorasi. |
| **Peran ML** | Mengapa ML/DL cocok? Apa keputusan atau proses yang dibantu? | Hubungan antara intensitas kebakaran, jarak ke kebun sawit eksisting, aksesibilitas jalan/sungai, dan anomali iklim bersifat non-linear dan berdimensi tinggi. ML/DL mampu mempelajari pola spasio-temporal historis tersebut untuk menghasilkan **skor probabilitas risiko konversi lahan** segera setelah kebakaran padam, sehingga membantu pengambil kebijakan menentukan lokasi prioritas restorasi dan pengawasan lapangan. |
| **Indikator kontribusi** | Bagaimana hasil model berkontribusi pada target SDG (langsung/tidak langsung)? | Kontribusi **tidak langsung** terhadap Indikator SDG 15.1.1 (*Forest area as a proportion of total land area*) dan 15.2.1 (*Progress towards sustainable forest management*) dengan menyediakan sistem pendukung keputusan (*Decision Support System*) berbasis *early-warning* untuk mencegah hilangnya tutupan hutan permanen pasca-kebakaran. |
| **Pertimbangan etika** | Risiko bias, privasi, atau dampak salah prediksi? | **1. Bias Sensor:** Satelit optik dapat mengalami *under-detection* pada area berawan tebal atau kebakaran gambut bawah permukaan.<br>**2. Dampak Salah Prediksi (*False Positive*):** Prediksi model adalah estimasi risiko ekologis, bukan bukti pidana pembakaran disengaja oleh petani kecil (*smallholders*) maupun korporasi. Output model harus digunakan untuk alokasi program restorasi dan pendampingan, bukan kriminalisasi tanpa verifikasi lapangan.<br>**3. Privasi:** Data bersumber dari citra satelit publik (10m–500m) dan stasiun cuaca tanpa memuat data pribadi individu. |

**Sumber ide:** Ide ini berangkat dari pengamatan terhadap isu nasional bencana kebakaran hutan dan lahan (karhutla) yang berulang di Sumatera dan Kalimantan, serta diskursus publik dan temuan ilmiah mengenai fenomena beralihnya lahan bekas terbakar menjadi perkebunan kelapa sawit beberapa tahun setelah api padam.

### 2.3 Ringkasan Alur Lifecycle Proyek

Proyek ini dijalankan secara iteratif mengikuti kerangka **L-M-O-P**. Pada tahap **Learning Problem (L)**, masalah alih fungsi lahan pasca-karhutla dirumuskan sebagai tugas klasifikasi biner pada data tabular spasio-temporal (`438.037` sel *burn-cell* 500 m × 500 m, `74` fitur bersih) dengan menggabungkan data titik panas NASA FIRMS, peta tahun tanam sawit (Zenodo/Descals et al. 2024) & luas sawit Trase Earth, jarak infrastruktur OpenStreetMap (Geofabrik), serta data iklim bulanan NASA POWER pada empat provinsi prioritas dengan pemisahan **Spatial Block Split (~22 km)** anti-leakage. Selanjutnya, pada tahap **Model Design (M)**, dirancang tiga arsitektur model dengan tingkat kompleksitas berbeda: *Logistic Regression* sebagai *baseline* linear, *XGBoost Classifier* sebagai model *ensemble tree-based*, dan *Deep Tabular Neural Network* (*MLP* & *Tabular ResNet-MLP* PyTorch) sebagai model *Deep Learning*. Pada tahap **Optimization (O)**, dilakukan pelatihan dengan *Regularized Log-Loss*, *Weighted Binary Cross-Entropy*, serta *Binary Focal Loss*, *hyperparameter tuning* berbasis 5-Fold Spatial Block CV, kalibrasi probabilitas (*Prior Log-Odds* & *Platt Scaling*), pemilihan *threshold* Out-of-Fold (OOF), serta regularisasi ketat (*BatchNorm*, *Dropout*, *Input Gaussian Noise*, *AdamW Weight Decay*, *Gradient Clipping*, dan *Early Stopping*) untuk mengendalikan *spatial overfitting*. Akhirnya, pada tahap **Predict & Evaluate (P)**, performa ketiga model dievaluasi menggunakan PR-AUC, Lift, ROC-AUC, F1-Score, MCC, dan Brier Score; temuan *error analysis* digunakan sebagai umpan balik iteratif untuk memperbaiki tahap **L**, **M**, dan **O**.

---

## 3. BUSINESS UNDERSTANDING / PROBLEM UNDERSTANDING  **[L]**

### 3.1 Problem Statements

1. **Identifikasi Risiko Pasca-Karhutla:** Bagaimana memprediksi apakah suatu titik atau area bekas kebakaran hutan dan lahan (*burn scar*) di provinsi prioritas (Riau, Sumatera Selatan, Kalimantan Tengah, Kalimantan Barat) akan beralih fungsi menjadi perkebunan kelapa sawit dalam rentang waktu 1–3 tahun pasca-kebakaran?
2. **Interaksi Fitur Spasio-Temporal dan Iklim:** Bagaimana pengaruh faktor pendorong ekspansi geografis ( khususnya jarak dari titik terbakar ke perkebunan sawit eksisting, jalan, dan sungai) yang dikombinasikan dengan karakteristik intensitas kebakaran (*Fire Radiative Power*) serta anomali iklim terhadap probabilitas konversi lahan?
3. **Penanganan Ketimpangan Kelas (*Imbalanced Data*):** Mengingat tidak semua lahan bekas terbakar berubah menjadi perkebunan sawit (kelas positif merupakan kelas minoritas), bagaimana merancang *pipeline* pemrosesan data dan fungsi objektif yang mampu meminimalkan *False Negative* tanpa mengorbankan presisi secara berlebihan?
4. **Komparasi Kapasitas Representasi Model:** Sejauh mana peningkatan performa yang dihasilkan oleh model *ensemble non-linear* (XGBoost) dan model *Deep Learning* (MLP) dibandingkan dengan model linear sederhana (*Logistic Regression*) dalam menangkap pola konversi lahan pasca-karhutla?

### 3.2 Formulasi Learning Problem (WAJIB)

| Komponen | Pertanyaan Panduan | Jawaban Anda |
|----------|--------------------|--------------|
| **Target** | Apa yang diprediksi? Jenis tugas (klasifikasi biner/multikelas, regresi, forecasting, clustering, dll.)? | **Jenis Tugas:** Klasifikasi Biner (*Binary Classification*).<br><br>**Target (Y):** Variabel biner `is_converted_to_palm` ∈ {0, 1}, di mana Y = 1 jika titik/grid lahan yang terbakar pada tahun ke-t terdeteksi berubah menjadi perkebunan kelapa sawit pada tahun t+1, t+2, atau t+3; dan Y = 0 jika lahan tersebut tidak berubah menjadi perkebunan kelapa sawit dalam kurun waktu 1–3 tahun pasca-karhutla. |
| **Objective** | Apa yang dioptimalkan/diminimalkan secara matematis (misal: cross-entropy, MSE)? Metrik keberhasilan utama? | **Objective Matematis:** Meminimalkan *Weighted Binary Cross-Entropy Loss*:<br>ℒ(θ) = - (1/N) ∑ [ w₁ yᵢ log(ŷᵢ) + w₀ (1 - yᵢ) log(1 - ŷᵢ) ]<br><br>**Metrik Keberhasilan Utama:** **PR-AUC (*Precision-Recall AUC*)**, **ROC-AUC**, **F1-Score**, dan **Recall** pada kelas positif (Y=1). |
| **Data** | Sumber, ukuran, jenis, dan asumsi tentang data (i.i.d.? distribusi train vs test?) | **Sumber & Jenis:** Data tabular spasio-temporal hasil integrasi 4 sumber publik (NASA FIRMS VIIRS, Zenodo Oil Palm YoP + Trase Earth, OpenStreetMap Geofabrik, dan NASA POWER Agroclimatology) berukuran **`438.037` baris** (*burn-cell* 500 m × 500 m, tahun 2012–2018) dengan `60` kolom mentah → **`74` fitur bersih** siap latih.<br><br>**Asumsi Data:** Karena terdapat autokorelasi spasial antar-petak yang bertetangga, data **tidak** diasumsikan i.i.d. secara acak. Pemisahan Train/Val/Test menerapkan **Spatial Block Split** (`StratifiedGroupKFold` berbasis grid `block_id` ~22 km × 22 km) sehingga 0 blok spasial tumpang tindih antar-split (*bebas spatial leakage*). |

### 3.3 Goals

1. **Membangun Pipeline Dataset Spasio-Temporal:** Mengintegrasikan data historis titik panas karhutla, data tahun tanam kelapa sawit (rentang 1–3 tahun pasca-kebakaran), jarak infrastruktur geografis, dan parameter cuaca di empat provinsi prioritas menjadi dataset tabular yang bersih (`0%` *missing values*, `0` duplikat) dan bebas dari *data leakage*.
2. **Mencapai Performa Prediksi yang Andal pada Data Timpang Ekstrem:** Menghasilkan model prediktif yang mampu mencapai **ROC-AUC ≥ 0.80** serta daya angkat (*Lift*) PR-AUC yang signifikan di atas *baseline* acak pada data uji spasial baru. *(Catatan penyesuaian pasca-audit Bab 4.3: target awal proposal Minggu 1 menetapkan PR-AUC ≥ 0.65 dan F1 ≥ 0.70 dengan asumsi prevalensi positif ~18–20%. Setelah eksklusi lahan pra-sawit dan validasi blok spasial 22 km, prevalensi konversi murni aktual hanya **`2,07%`** dengan rasio **`1 : 47,26`** / tebakan acak PR-AUC `0.0211`. Oleh karena itu, evaluasi keberhasilan pada data timpang ekstrem ini diukur melalui **ROC-AUC ≥ 0.80**, **Lift PR-AUC ≥ 10× di atas acak**, kalibrasi probabilitas **Brier Score < 0.02**, serta peningkatan F1-Score yang signifikan dibandingkan baseline default.)*
3. **Mengevaluasi Tiga Pendekatan Model (Baseline, Advanced, Deep Learning):** Membandingkan kinerja, waktu komputasi, stabilitas kalibrasi, serta kesesuaian *inductive bias* antara *Logistic Regression*, *XGBoost Classifier*, dan *Deep Tabular Neural Network* (*MLP* / *Tabular ResNet-MLP*) yang dilatih minimal 30 *epochs* dengan kontrol *overfitting*.
4. **Mendukung Pencapaian SDG 15 (Target 15.1 & 15.2):** Mengidentifikasi fitur-fitur pendorong utama konversi lahan pasca-karhutla (melalui analisis koefisien, *Feature Importance Gain*, dan *Permutation Importance*) serta menghasilkan peringkat probabilitas risiko terkalibrasi untuk membantu KLHK/BRGM memprioritaskan lokasi restorasi ekosistem daratan.

### 3.4 Solution Approach  **[M]**

Proyek ini mengimplementasikan dan membandingkan **tiga model** dengan karakteristik sebagai berikut:

#### **Model 1 – Baseline Model: Logistic Regression**
- **Pilihan Model:** *Logistic Regression* dengan regularisasi L2 (*Ridge*) dan tuning parameter `C` via 5-Fold Spatial Block CV + optimasi *threshold* Out-of-Fold (OOF) (dibandingkan terhadap varian *default* dan `class_weight='balanced'`).
- **Alasan Pemilihan:** *Logistic Regression* merupakan tolok ukur (*baseline*) standar untuk klasifikasi biner tabular. Model ini memiliki kompleksitas rendah, waktu pelatihan sangat cepat, menghasilkan output berupa probabilitas yang terkalibrasi melalui fungsi sigmoid, serta memungkinkan kita melihat arah pengaruh linear setiap fitur (misalnya apakah semakin dekat jarak ke kebun sawit eksisting akan meningkatkan *log-odds* konversi lahan secara monotonik).

#### **Model 2 – Advanced / ML Model: XGBoost Classifier**
- **Pilihan Model:** *Extreme Gradient Boosting* (`XGBClassifier`) dengan metode histogram GPU (`tree_method='hist'`, `device='cuda'`), tuning *Randomized Search* pada 5-Fold Spatial Block CV, *per-fold early stopping*, kalibrasi *prior log-odds*, dan *5-Fold Spatial-CV Bagging*.
- **Alasan Pemilihan:** Data geospasial dan iklim memiliki interaksi non-linear dan ambang batas (*threshold*) yang kuat — misalnya, risiko alih fungsi lahan melonjak drastis hanya jika jarak ke kebun sawit eksisting kurang dari 1–2 km **dan** berada pada *active expansion frontier* di luar kawasan lindung. Algoritma *gradient boosted decision trees* seperti XGBoost sangat unggul pada data tabular heterogen, tahan terhadap multikolinearitas, menyediakan `scale_pos_weight` untuk ketimpangan kelas, dan menghasilkan *feature importance (Gain)* yang informatif.

#### **Model 3 – Deep Learning Model (WAJIB): Multilayer Perceptron (MLP) & Tabular ResNet-MLP (PyTorch)**
- **Pilihan Implementasi:** **A. Tabular Data — Deep Neural Network (PyTorch)** yang berangkat dari arsitektur awal **MLP 3 *hidden layers* (`128 → 64 → 32`, `BatchNorm`, `ReLU`, `Dropout 0.30`)** kemudian dieksplorasi dan dioptimasi pada tahap *Optimization* `[O]` ke **Wide MLP 3-Layer (`256 → 128 → 64`, `SiLU`)** serta **Tabular ResNet-MLP 4-Layer (`256 → [ResBlock 256 → 256 + skip] → 64`, `SiLU`)** dengan *BatchNorm*, *Dropout* (`0.35`), *Input Gaussian Noise* (`0.05`), *AdamW Weight Decay*, *Binary Focal Loss + Platt Scaling* (serta pembanding *Weighted BCE + Prior Log-Odds Calibration*), *CosineAnnealingLR* / *ReduceLROnPlateau*, *Gradient Clipping*, dan *Early Stopping*.
- **Alasan Pemilihan:** Berbeda dengan model pohon keputusan yang mempartisi ruang fitur secara ortogonal (*axis-aligned splits*), jaringan saraf dalam mampu mempelajari kombinasi representasi fitur laten yang mulus (*smooth non-linear decision boundaries*) di ruang berdimensi tinggi (`74` fitur). Penambahan *Pre-Activation Residual Skip Connection* (Gorishniy et al., NeurIPS 2021) menjaga aliran gradien tetap stabil pada 4 *hidden layers* selama 30 *epochs* pelatihan di Google Colab T4 GPU.
---

## 4. DATA UNDERSTANDING  **[L]**

### 4.1 Informasi Dataset

**Sumber Dataset:**  
Dataset proyek ini dibangun melalui pipeline integrasi spasio-temporal (`kode/integrasi_data.py`) yang membaca seluruh bahan mentah dari folder `data/` dari 4 sumber data publik terbuka:
1. **Data Titik Panas & Area Terbakar (NASA FIRMS Indonesia – Kaggle):**
   - URL: [https://www.kaggle.com/datasets/danielaijdkx/indonesia-fire-hotspots-nasa-firms](https://www.kaggle.com/datasets/danielaijdkx/indonesia-fire-hotspots-nasa-firms)
   - File mentah: `data/hotspots.parquet` (`128,0 MB`, terdiri dari **`6.129.226` baris** deteksi satelit VIIRS Suomi NPP & NOAA-20 dengan 12 atribut asli: `['acq_date', 'acq_datetime', 'satellite', 'latitude', 'longitude', 'province', 'confidence', 'frp', 'bright_ti4', 'bright_ti5', 'daynight', 'processing']`), serta agregat `data/monthly_province.csv` (`5.921` baris).
2. **Data Tutupan Lahan & Tahun Tanam Kelapa Sawit (Zenodo & Trase Earth):**
   - URL Peta & Tahun Tanam Sawit 1990–2021 (Descals et al., 2024): [https://zenodo.org/records/13379129](https://zenodo.org/records/13379129) (`data/GlobalOilPalm_OP-YoP/` berisi 609 tile GeoTIFF `.tif` resolusi ~30 m dengan kode `1989` untuk sawit pra-1990 dan `1990–2021` untuk tahun tanam; 134 tile mencakup wilayah studi).
   - URL Data Luasan Sawit Indonesia (Trase Earth): [https://trase.earth/open-data/datasets/spatial-metrics-indonesia-palm-oil-oil_palm_ha](https://trase.earth/open-data/datasets/spatial-metrics-indonesia-palm-oil-oil_palm_ha) (`data/spatial-metrics-indonesia-palm-oil-oil_palm_ha_province.csv`, tahun 2004–2025).
3. **Data Geografis & Jarak Infrastruktur (OpenStreetMap Indonesia – Geofabrik):**
   - URL: [https://download.geofabrik.de/asia/indonesia.html](https://download.geofabrik.de/asia/indonesia.html)
   - File vektor lokal: `data/sumatra.gpkg` (`1,56 GB`) dan `data/kalimantan.gpkg` (`827,4 MB`) — diekstrak jarak Euclidean terdekatnya (`scipy.spatial.cKDTree`) untuk layer jalan utama (`gis_osm_roads_free`), sungai/kanal (`gis_osm_waterways_free`), pemukiman (`gis_osm_places_free`), serta status & jarak kawasan lindung (`gis_osm_protected_areas_a_free` via `shapely.STRtree`).
4. **Data Cuaca & Iklim Bulanan (NASA POWER Agroclimatology):**
   - URL: [https://power.larc.nasa.gov/](https://power.larc.nasa.gov/) (diambil melalui `kode/ambil_cuaca_nasa_power.py`)
   - File lokal: `data/weather_grid_monthly.csv` (`7.980` baris, `95` sel grid `1° × 1°` mencakup 100% wilayah 4 provinsi prioritas tahun 2012–2018 tanpa *missing values*, diinterpolasi halus dengan *Inverse Distance Weighting* 4-tetangga).

**Deskripsi Dataset Kerja (`data/processed/karhutla_palm_conversion.parquet`):**
- **Jumlah baris mentah awal (`hotspots.parquet`):** `6.129.226` baris → difilter ke 4 provinsi prioritas (`Riau`, `South Sumatra`, `Central Kalimantan`, `West Kalimantan`) tahun kebakaran `2012–2018` menjadi `1.305.912` baris → dibuang noise `confidence == 'low'` (`49.060` baris / `3,76%`) menjadi `1.256.852` baris → diagregasi ke unit **burn-cell 500 m × 500 m (`0.005°`) per tahun** menjadi `514.179` sel unik → dieksklusi `76.142` sel yang sudah bersawit pra-kebakaran (`pre_frac >= 0.10`, `1989 <= YoP <= t`) atau di luar cakupan raster YoP.
- **Jumlah baris bersih hasil integrasi:** **`438.037` baris observasi** (sel terbakar 500 m × 500 m unik per tahun).
- **Jumlah kolom (columns/features):** **`60` kolom** (`2` ID `hotspot_id`, `cell_500m_id`; `1` grup blok spasial `block_id`; `1` target `is_converted_to_palm`; dan `56` kolom atribut kebakaran, geospasial sawit pra-kebakaran, infrastruktur OSM, iklim, serta konteks provinsi). Setelah *data preparation* (`eda_dan_prep.py`), matriks fitur siap latih terdiri dari **`74` fitur bersih**.
- **Tipe data:** Tabular Spasio-Temporal (`float64`, `float32`, `int64`, `int32`, `int8`, dan `object`/`str`).
- **Ukuran dataset:** `52,12 MB` di penyimpanan disk (`137,16 MB` di memori RAM).
- **Format file:** Apache Parquet (`.parquet`).

### 4.2 Deskripsi Fitur

Berdasarkan hasil eksekusi `kode/integrasi_data.py` dan audit terprogram pada `data/processed/karhutla_palm_conversion.parquet` (`438.037` baris × `60` kolom), berikut adalah rincian kelompok fitur utama beserta tipe data, persentase nilai kosong (*Null %*), statistik deskriptif aktual, dan contoh nilainya:

| Nama Fitur | Tipe Data | Null (%) | Deskripsi | Statistik Aktual (`Mean ± SD` / Proporsi) | Contoh Nilai |
|------------|-----------|----------|-----------|-------------------------------------------|--------------|
| `cell_500m_id` / `hotspot_id` | `int64` | `0.00%` | ID unik petak terbakar 500 m (`0.005°`) dan ID observasi | `438.037` sel unik per tahun | `0`, `1`, `438036` |
| `latitude` | `float64` | `0.00%` | Koordinat lintang centroid sel terbakar (WGS84 `EPSG:4326`) | `-1.36 ± 1.73` (Rentang: `-4.87` s/d `2.55`) | `-2.4512`, `0.5120` |
| `longitude` | `float64` | `0.00%` | Koordinat bujur centroid sel terbakar (WGS84 `EPSG:4326`) | `108.53 ± 4.58` (Rentang: `100.13` s/d `115.75`) | `112.9041`, `102.1140` |
| `province` | `object` | `0.00%` | Provinsi prioritas lokasi karhutla (4 provinsi) | West Kal (`30,22%`), Central Kal (`29,90%`), South Sumatra (`22,74%`), Riau (`17,13%`) | `"Riau"`, `"Central Kalimantan"` |
| `fire_year` | `int32` | `0.00%` | Tahun terjadinya kebakaran (`t ∈ {2012, ..., 2018}`) | `2014.49 ± 1.75` (Median: `2014`, puncak: `2015`) | `2012`, `2015`, `2018` |
| `fire_month` | `int32` | `0.00%` | Bulan puncak energi api (`1–12`) | `8.15 ± 2.09` (Kemarau Jul–Okt: `81,88%`) | `8`, `9`, `10` |
| `n_hotspots_cell` | `int32` | `0.00%` | Jumlah deteksi VIIRS dalam sel 500 m pada tahun `t` | `2.51 ± 3.27` (Median: `1`, P99: `17`) | `1`, `4`, `17` |
| `n_fire_days_cell` / `fire_span_days` | `int32` | `0.00%` | Jumlah hari aktif terbakar & rentang hari pertama–terakhir | Hari aktif: `1.87 ± 1.96`; Rentang: `9.53 ± 27.63` hari | `1`, `5`, `24` |
| `frp` / `frp_sum` | `float64` | `0.00%` | Daya pancar api puncak & kumulatif (*Fire Radiative Power*, MW) | Puncak: `13.76 ± 23.04 MW` (Med: `7.20`, P99: `109.66`); Sum: `22.35 ± 41.38 MW` | `7.2`, `109.7` |
| `bright_ti4` / `bright_ti5` | `float64` | `0.00%` | Suhu kecerahan kanal inframerah VIIRS I-4 (max) & I-5 (mean) (K) | I-4: `338.51 ± 15.04 K`; I-5: `292.79 ± 6.65 K` | `339.2`, `293.3` |
| `confidence` / `high_conf_frac` | `object` / `float32` | `0.00%` | Tingkat kepercayaan sensor (`nominal` / `high`) & proporsi `high` | `nominal` (`92,30%`), `high` (`7,70%`) | `"nominal"`, `"high"` |
| `night_fire_frac` | `float32` | `0.00%` | Proporsi deteksi api pada malam hari (`daynight == 'N'`) | `0.27 ± 0.39` (Rentang: `0.00 – 1.00`) | `0.0`, `0.5`, `1.0` |
| `fire_freq_past` / `burned_prev_1yr` | `int32` / `int8` | `0.00%` | Frekuensi tahun terbakar sel 500 m (`≤ t`) & status terbakar tahun `t − 1` | Frekuensi: `1.41 ± 0.73` (Max: `7`); Terbakar `t − 1`: `14,51%` | `1`, `2`, `0`/`1` |
| `fire_prev_3yr_1km` | `int8` | `0.00%` | Jumlah tahun klaster 1 km terbakar dalam 3 tahun sebelumnya (`t − 3` s/d `t − 1`) | `0.61 ± 0.79` (Rentang: `0 – 3`) | `0`, `1`, `3` |
| `event_n_cells_1km` / `3km` | `int32` | `0.00%` | Ukuran klaster kebakaran tetangga pada radius 1 km & 3 km di tahun `t` | 1 km: `2.71 ± 1.64` sel; 3 km: `12.11 ± 10.17` sel | `2`, `8`, `38` |
| `dist_to_palm_km` | `float32` | `0.00%` | Jarak Euclidean (mosaik 120 m, cap 25 km) ke sawit eksisting (`1989 ≤ YoP ≤ t − 1`) | `4.15 ± 5.56 km` (Median: `1.94 km`, P99: `25.00 km`) | `0.36`, `1.94` |
| `dist_to_recent_palm_km` | `float32` | `0.00%` | Jarak ke sawit **baru ditanam** dalam 3 tahun sebelum jeda (`t − 3 ≤ YoP ≤ t − 1`) | `4.79 ± 6.02 km` (Median: `2.29 km`, P99: `25.00 km`) | `0.42`, `2.29` |
| `palm_frac_{05,1,3,5,10}km` | `float32` | `0.00%` | Fraksi tutupan sawit eksisting (`YoP ≤ t − 1`) pada buffer 0,5–10 km | Radius 3 km: `0.048 ± 0.096` (P99: `0.439`) | `0.002`, `0.185` |
| `recent_palm_frac_{1,3,5,10}km` | `float32` | `0.00%` | Fraksi ekspansi sawit baru (`t − 3 ≤ YoP ≤ t − 1`) pada buffer 1–10 km | Radius 3 km: `0.015 ± 0.036` (P99: `0.176`) | `0.001`, `0.082` |
| `mean_palm_age_3km` | `float32` | `0.00%` | Rata-rata umur sawit pra-kebakaran (`t − YoP`) dalam radius 3 km | `4.43 ± 5.26` tahun (Median: `3.00`, P99: `24.00`) | `3.0`, `12.5` |
| `dist_to_major_road_km` | `float32` | `0.00%` | Jarak ke jaringan **jalan utama** OSM (bebas bias *track* kebun pasca-2018) | `3.62 ± 4.54 km` (Median: `1.98 km`, P99: `22.00 km`) | `0.95`, `3.80` |
| `dist_to_river_km` / `settlement_km` | `float32` | `0.00%` | Jarak ke sungai/kanal & pemukiman terdekat (OSM) | Sungai: `4.01 ± 3.67 km`; Pemukiman: `5.83 ± 4.80 km` | `2.92`, `4.45` |
| `in_protected_area` / `dist_to_protected_km` | `int8` / `float32` | `0.00%` | Status di dalam & jarak ke kawasan lindung/taman nasional (OSM) | Di dalam kawasan lindung: `5,35%`; Jarak: `31.40 ± 17.18 km` | `0`, `1`, `14.2` |
| `rainfall_30d_mm` / `rainfall_90d_mm` | `float32` | `0.00%` | Akumulasi curah hujan 30 hari & 90 hari (NASA POWER IDW 4-tetangga) | 30h: `113.77 ± 89.98 mm` (Med: `93.26`); 90h: `386.62 ± 227.87 mm` | `42.5`, `180.4` |
| `temp_max_c` / `rh_avg_pct` / `vpd_kpa` | `float32` | `0.00%` | Suhu maksimum (°C), kelembapan (%), & *Vapor Pressure Deficit* (kPa) | Suhu: `31.55 ± 1.69 °C`; RH: `83.69 ± 5.69%`; VPD: `0.78 ± 0.36 kPa` | `31.0`, `85.2`, `0.66` |
| `monthly_prov_hotspots` / `frp_sum` | `int64` / `float64` | `0.00%` | Beban kebakaran bulanan provinsi (jumlah hotspot & total FRP) | Hotspots: `25.768 ± 26.888`; FRP: `235.675 ± 222.612` | `15072`, `175364` |
| `trase_prov_palm_ha_prev` / `growth_1yr` | `float64` | `0.00%` | Luas sawit provinsi tahun `t − 1` (ha) & laju pertumbuhan tahunan (`t − 2 → t − 1`) | Luas: `1,07 ± 0,28 juta ha`; Laju: `8,9% ± 5,6%` | `1169081`, `0.071` |
| `block_id` | `int64` | `0.00%` | **ID Grup Spasial** grid `0,2° × 0,2°` (~22 km) untuk split anti-leakage | `1.027` blok spasial unik (TIDAK masuk fitur model) | `-10000560` |
| `is_converted_to_palm` | `int8` | `0.00%` | **Label Target (`Y`):** `1` jika ≥ 10% footprint 500 m menjadi sawit pada `t + 1` s/d `t + 3` | Kelas `1`: **`9.076` (`2,07%`)**, Kelas `0`: **`428.961` (`97,93%`)** | `0`, `1` |

### 4.3 Kondisi Data

Berdasarkan hasil audit terprogram melalui `kode/eda_dan_prep.py` dan notebook `01_learning_problem_eda.ipynb` terhadap `data/processed/karhutla_palm_conversion.parquet` (`438.037` baris × `60` kolom):

- **Missing Values:** **`0,000%` (0 sel kosong)** pada seluruh 60 kolom. Hal ini dicapai karena cakupan geografis difokuskan secara konsisten pada 4 provinsi prioritas tahun 2012–2018 yang 100% tercakup oleh grid cuaca NASA POWER (`weather_grid_monthly.csv`, 95 sel grid dengan jarak maksimum `0,707°`) serta layer infrastruktur OpenStreetMap `sumatra.gpkg` dan `kalimantan.gpkg`.
- **Duplicate Data:** Pada data mentah VIIRS 4 provinsi 2012–2018 (`1.256.852` baris pasca-filter `confidence != 'low'`), terdapat **`59,09%` (`742.673` baris)** deteksi berulang pada petak lahan 500 m × 500 m di tahun yang sama akibat sapuan berulang satelit. Setelah diagregasi ke unit *burn-cell* `(cell_500m_id, fire_year)`, jumlah duplikat spasio-temporal menjadi **`0` baris (`0,00%`)**.
- **Outliers:** Pemeriksaan metode `IQR × 1,5` menunjukkan distribusi miring ke kanan (*right-skewed*) pada fitur intensitas kebakaran dan jarak geografis, antara lain `fire_span_days` (`19,82%`), `n_hotspots_cell` (`17,20%`), `frp_sum` (`10,46%`), `frp` (`10,12%`, P99 `109,66 MW`, max `1.403,89 MW`), `dist_to_palm_km` (`9,33%`, P99 `25,00 km`), dan `dist_to_major_road_km` (`8,77%`, P99 `22,00 km`).
- **Imbalanced Data:** Variabel target `is_converted_to_palm` sangat timpang (*imbalanced*): kelas positif (`Y = 1`) hanya mencakup **`2,07%` (`9.076` sel)** sedangkan kelas negatif (`Y = 0`) mencakup **`97,93%` (`428.961` sel)** dengan rasio ketimpangan **`47,26 : 1`**. Laju konversi bervariasi signifikan antar-provinsi (Riau `4,36%`, South Sumatra `2,00%`, West Kalimantan `1,49%`, Central Kalimantan `1,40%`) dan menurun antar-tahun (`5,87%` pada 2012 menjadi `0,12%` pada 2018 seiring moratorium sawit pasca-2015 serta *right-censoring* batas akhir peta YoP 2021).
- **Noise:** Sebanyak **`49.060` baris (`3,76%`)** dari `1.305.912` titik panas awal memiliki `confidence == 'low'` (berisiko *false alarm* termal) dan telah dibuang sebelum agregasi sel.
- **Data Quality Issues & Fitur Zero-Variance:**
  - Perbedaan resolusi sumber (VIIRS 375 m, raster YoP 30 m, raster Extent 10 m, OSM vektor, dan cuaca grid `1°`) telah diselaraskan ke sistem koordinat `WGS84 (EPSG:4326)` menggunakan mosaik pulau mulus 120 m (pencacahan eksak 4×4 subpiksel 30 m tanpa *nearest-neighbor pixel drop*).
  - Audit varians menemukan 5 kolom turunan `OP-extent` (`industrial_palm_frac_{3,5}km`, `smallholder_palm_frac_{3,5}km`, `ind_share_3km`) bernilai konstan `0.0` akibat perbedaan dimensi tile 10 m vs 30 m; kelimanya otomatis dibuang pada tahap *Data Preparation*.
- **Asumsi Data & Pencegahan Data Leakage (Tiga Lapis Perlindungan):**
  1. *Target Leakage Pra-Sawit:* Seluruh sel yang sudah memiliki tutupan sawit ≥ 10% sebelum atau pada tahun kebakaran (`1989 <= YoP <= t`, termasuk perbaikan kode `1989` untuk sawit pra-1990) dieksklusi (`76.142` sel dibuang).
  2. *Temporal Boundary Leakage:* Seluruh fitur konteks sawit (`dist_to_palm_km`, `dist_to_recent_palm_km`, `palm_frac_*`, `recent_palm_frac_*`, `mean_palm_age_3km`) menggunakan jeda 1 tahun (`GAP_YEARS = 1`, hanya piksel `1989 <= YoP <= t - 1`) agar ketidakpastian ±1 tahun pada peta YoP tidak bocor ke prediktor. Selain itu, fitur Trase menggunakan luas sawit tahun `t − 1`.
  3. *Spatial & Static-OSM Leakage:* Data tidak diasumsikan i.i.d. secara acak karena autokorelasi spasial; oleh karena itu pemisahan data menggunakan **Spatial Block Split** (`block_id` ~22 km). Selain itu, audit AUC menunjukkan `dist_to_road_km` (mencakup *track* panen kebun pasca-2018, AUC `0.4038`) memiliki bias pasca-konversi lebih kuat dibanding `dist_to_major_road_km` (jalan utama, AUC `0.4750`), sehingga hanya `dist_to_major_road_km` yang digunakan dalam pemodelan.

### 4.4 Exploratory Data Analysis (EDA)

Eksplorasi data dilakukan pada notebook Google Colab `01_learning_problem_eda.ipynb` terhadap seluruh `438.037` sel terbakar (*burn-cell* 500 m × 500 m, tahun 2012–2018) di empat provinsi prioritas.

#### Visualisasi 1: Distribusi Jarak ke Kebun Sawit Eksisting Pra-Kebakaran (`dist_to_palm_km`)

![Distribusi Jarak ke Sawit Eksisting](../reports/figures/eda_01_dist_palm_boxplot_kde.png)

**Insight:**  
Kedekatan spasial terhadap perkebunan sawit eksisting (`1989 <= YoP <= t - 1`) merupakan sinyal diskriminatif paling dominan. Sel terbakar yang kelak terkonversi menjadi sawit (`Y = 1`) memiliki **median jarak hanya `0,36 km`**, dibandingkan **`2,01 km`** pada sel yang tidak terkonversi (`Y = 0`). Kurva KDE pada skala `log(1 + d)` memperlihatkan pemisahan puncak distribusi yang tajam di dekat 0 km, sekaligus mengonfirmasi sifat distribusi *right-skewed* sehingga transformasi `log1p` dan invers jarak (`inv_dist_palm`) sangat efektif pada tahap *Data Preparation*.

#### Visualisasi 2: Distribusi Observasi & Laju Konversi per Provinsi serta per Tahun Kebakaran

![Laju Konversi per Provinsi dan Tahun](../reports/figures/eda_02_province_year_stacked_bar.png)

**Insight:**  
- **Variasi Regional:** Laju konversi bervariasi signifikan antar-provinsi — **Riau** mencatat laju konversi tertinggi (**`4,36%`**, `3.270` dari `75.050` sel), disusul **South Sumatra** (`2,00%`), **West Kalimantan** (`1,49%`), dan **Central Kalimantan** (`1,40%`).
- **Tren Temporal:** Laju konversi menurun tajam dari **`5,87%`** pada tahun kebakaran `2012` menjadi **`0,12%`** pada `2018` (puncak kejadian api di `2015` saat El Niño dengan `132.987` sel namun laju konversi `0,75%`), sejalan dengan kebijakan moratorium izin sawit & restorasi gambut pasca-karhutla 2015 (Gaveau et al., 2022) serta efek *right-censoring* batas akhir peta YoP 2021.

#### Visualisasi 3: Matriks Korelasi Peringkat Spearman Antar-Fitur Utama & Target

![Heatmap Korelasi Spearman](../reports/figures/eda_03_correlation_heatmap.png)

**Insight:**  
Korelasi peringkat Spearman mengonfirmasi hubungan negatif terkuat target `is_converted_to_palm` dengan `dist_to_recent_palm_km` dan `dist_to_palm_km` (semakin dekat sawit eksisting/baru, semakin tinggi risiko konversi), serta hubungan positif kuat dengan fraksi sawit sekitar (`recent_palm_frac_3km`, `palm_frac_3km`). Terdapat multikolinearitas tinggi antar-radius buffer sawit (`dist_to_palm_km` vs `dist_to_recent_palm_km` vs `palm_frac_3km`), sehingga diperlukan regularisasi L2 pada model linear dan subsampling fitur pada model *ensemble*/*deep learning*.

#### Visualisasi 4: Kurva Risiko Non-Linear Konversi Berdasarkan Jarak & Kepadatan Ekspansi Aktif

![Kurva Risiko Non-Linear](../reports/figures/eda_04_conversion_risk_curves.png)

**Insight:**  
Laju konversi lahan tidak turun secara linear terhadap jarak, melainkan menunjukkan **efek ambang batas (*non-linear threshold*) yang tajam**: risiko melonjak sangat tinggi pada jarak **`< 0,5 km`** dari kebun sawit eksisting serta pada zona *active expansion frontier* dengan fraksi ekspansi sawit baru **`> 10%`** dalam radius 3 km, lalu anjlok mendekati `0%` pada jarak di atas `3 km`. Pola non-linear ini menjadi landasan ilmiah kuat mengapa model non-linear (*XGBoost* dan *Deep Learning*) dibutuhkan di samping *Logistic Regression*.

---

## 5. DATA PREPARATION  **[L]**

Bagian ini menjelaskan seluruh proses pembersihan, pemisahan spasial, rekayasa fitur, dan transformasi data yang dijalankan secara *reproducible* (`random_state = 42`) melalui `kode/eda_dan_prep.py` dan notebook `02_data_preparation.ipynb` terhadap `data/processed/karhutla_palm_conversion.parquet` hingga menghasilkan artefak siap latih di `data/splits/` dan `data/processed/prepared_splits.joblib`.

### 5.1 Data Cleaning
1. **Filtering Noise Sensor Satelit (`confidence != 'low'`):**
   - Menghapus `49.060` observasi (`3,76%`) dengan `confidence == 'low'` pada tahap integrasi agar deteksi termal berisiko *false alarm* tidak mencemari data, menyisakan kategori `nominal` (`92,30%`) dan `high` (`7,70%`).
2. **Eksklusi Lahan Pra-Sawit & Perbaikan Dekode YoP (`1989`):**
   - Memperbaiki dekode raster `GlobalOilPalm_OP-YoP` agar kelas `1989` (sawit pra-1990) tetap dihitung, lalu membuang `76.142` sel yang sudah memiliki tutupan sawit ≥ 10% sebelum atau pada tahun kebakaran (`1989 <= YoP <= t`) atau berada di luar cakupan raster (`514.179 -> 438.037` baris bersih).
3. **Deduplikasi Spasio-Temporal Berbasis Agregasi Burn-Cell 500 m × 500 m:**
   - Mengelompokkan `1.256.852` titik panas VIIRS ke dalam grid `0.005°` (`≈ 500 m × 500 m`) per tahun kebakaran (`cell_500m_id`, `fire_year`). Alih-alih membuang informasi, agregasi ini sekaligus mengekstrak fitur intensitas dan persistensi kebakaran (`n_hotspots_cell`, `n_fire_days_cell`, `fire_span_days`, `frp_sum`, `night_fire_frac`, `high_conf_frac`) dengan hasil akhir `0` duplikat.
4. **Penghapusan Fitur Konstan (*Zero-Variance*) & Pencegahan Bias OSM Statis:**
   - Menghapus 5 kolom bervarians nol di Train (`industrial_palm_frac_{3,5}km`, `smallholder_palm_frac_{3,5}km`, `ind_share_3km`) serta mengecualikan `dist_to_road_km` (yang mencakup *track* kebun pasca-2018) dan hanya menggunakan `dist_to_major_road_km` (jalan utama).
5. **Imputasi Missing Values Tanpa Leakage & Penanganan Outliers (Fit di Train Saja):**
   - Meskipun dataset bersih saat ini memiliki `0,000%` *missing values*, mekanisme imputasi median per provinsi (dengan *fallback* median global) tetap di-fit secara ketat hanya pada `X_train` agar *pipeline* tangguh terhadap data baru.
   - Nilai ekstrem pada 19 fitur *right-skewed* (`frp`, `frp_mean`, `frp_sum`, `n_hotspots_cell`, `n_fire_days_cell`, `fire_span_days`, `event_*`, seluruh `dist_to_*`, `monthly_prov_*`, `trase_prov_palm_ha_prev`) dipangkas (*winsorizing*) pada persentil ke-99 yang dihitung **hanya dari `X_train`**, kemudian ditransformasi dengan `log(1 + x)` (`np.log1p`).

### 5.2 Feature Engineering
Lima kelompok fitur domain direkayasa secara kausal (seluruh fitur sawit menggunakan `GAP_YEARS = 1`, yakni hanya `1989 <= YoP <= t - 1`):
1. **Karakteristik Persistensi & Klaster Kebakaran:**
   - `fire_intensity_ratio` (`bright_ti4 / bright_ti5`), `temp_diff_ti4_ti5`, `frp_per_hotspot`, `hotspots_per_fire_day`, sejarah kebakaran sel & klaster (`fire_freq_past`, `burned_prev_1yr`, `fire_prev_3yr_1km`), ukuran klaster kebakaran tahun `t` (`event_n_cells_1km`, `event_frp_sum_1km`, `event_n_cells_3km`, `event_frp_mean_3km`), serta porsi energi api lokal terhadap provinsi (`frp_share_prov_month`).
2. **Ekstraksi Geospasial Sawit Pra-Kebakaran (Mosaik 120 m Eksak & GPU EDT):**
   - Jarak Euclidean hingga 25 km ke sawit eksisting (`dist_to_palm_km`) dan ke sawit baru 3 tahun terakhir (`dist_to_recent_palm_km`), fraksi multi-radius (`palm_frac_{05,1,3,5,10}km`, `recent_palm_frac_{1,3,5,10}km`), rata-rata umur sawit 3 km (`mean_palm_age_3km`), serta fitur non-linear ramah model linear: invers jarak (`inv_dist_palm`, `inv_dist_recent_palm`), rasio jarak baru/lama (`dist_ratio_recent_to_all`), pangsa ekspansi aktif (`recent_share_3km`, `recent_share_5km`), dan gradien kerapatan tepi (`palm_grad_05_3km`, `palm_grad_1_5km`, `recent_grad_1_5km`).
3. **Aksesibilitas Infrastruktur & Kawasan Lindung (OSM `cKDTree` & `STRtree`):**
   - Jarak ke jalan utama (`dist_to_major_road_km`, `inv_dist_major_road`), sungai/kanal (`dist_to_river_km`), pemukiman (`dist_to_settlement_km`), serta status & jarak ke kawasan lindung (`in_protected_area`, `dist_to_protected_km`).
4. **Anomali Iklim, Kekeringan & Siklikal Musim:**
   - Curah hujan 30 hari & 90 hari (IDW 4-tetangga NASA POWER), suhu maksimum, kelembapan, *Vapor Pressure Deficit* (`vpd_kpa`), indikator biner kekeringan (`is_extreme_dry < 50 mm`, `is_drought_90d < 200 mm`, `is_dry_season` Jul–Okt), dan fitur siklikal bulan (`fire_month_sin`, `fire_month_cos`).
5. **Fitur Interaksi Spasio-Klimatik & Makro Provinsi:**
   - Interaksi aksesibilitas × kedekatan sawit (`access_x_near_palm`), kekeringan × kedekatan sawit (`dry_x_near_palm`), ekspansi aktif × kedekatan sawit (`recent_x_near_palm`), serta luas & laju pertumbuhan sawit provinsi tahun `t − 1` (`trase_prov_palm_ha_prev`, `trase_prov_palm_growth_1yr`).

### 5.3 Data Transformation
Seluruh transformasi dibungkus dalam `scikit-learn ColumnTransformer` yang **di-fit hanya pada `X_train`** dan di-transform ke `X_val` serta `X_test`:
- **Standardisasi Fitur Kontinu (`StandardScaler`):** Diterapkan pada **64 fitur numerik kontinu** (koordinat, tahun, intensitas & klaster api, jarak & fraksi sawit, infrastruktur, iklim, interaksi, dan konteks provinsi) agar berskala `μ = 0, σ = 1`.
- **One-Hot Encoding (`OneHotEncoder`):** Diterapkan pada fitur kategorikal `province` (`handle_unknown='ignore'`), menghasilkan **4 kolom biner provinsi** (`Central Kalimantan`, `Riau`, `South Sumatra`, `West Kalimantan`).
- **Ordinal Encoding (`OrdinalEncoder`):** Diterapkan pada `confidence` dengan urutan `['nominal', 'high']` → `{0, 1}` (**1 kolom**).
- **Passthrough Fitur Biner:** **5 indikator biner** (`burned_prev_1yr`, `in_protected_area`, `is_extreme_dry`, `is_drought_90d`, `is_dry_season`) dilewatkan tanpa perubahan skala.
- **Dimensi Matriks Fitur Akhir:** Menghasilkan matriks input bersih berukuran **`74` kolom fitur** bertipe `float32` (`Train: 322.009 × 74`, `Val: 53.634 × 74`, `Test: 62.394 × 74` pada eksekusi Google Colab).

### 5.4 Data Splitting

Pembagian data dilakukan **sebelum** imputasi, *winsorizing*, maupun *scaling* menggunakan **Spatial Block Split (target 70% : 15% : 15%, realisasi blok spasial Google Colab 73,51% : 12,24% : 14,24%)** via `StratifiedGroupKFold` pada `block_id` (grid spasial `0,2° × 0,2° ≈ 22 km × 22 km`, `random_state = 42`). Skema berbasis blok spasial ini memastikan sel-sel terbakar yang bertetangga tidak tersebar di Train dan Val/Test (*0 blok spasial tumpang tindih*), sekaligus menjaga proporsi kelas positif tetap seimbang:

| Split | Jumlah Baris | Proporsi (%) | Kelas 0 | Kelas 1 (Positif) | Rate Positif (%) | Jumlah Blok 22 km | Peran |
|-------|-------------:|-------------:|--------:|------------------:|-----------------:|------------------:|-------|
| **Train** | `322.009` | `73,51%` | `315.482` | `6.527` | `2,03%` | `734` | Melatih model, fitting preprocessor & 5-Fold Spatial CV |
| **Validation** | `53.634` | `12,24%` | `52.503` | `1.131` | `2,11%` | `145` | Evaluasi desain model, tuning hyperparameter & perbandingan awal (Minggu 3–5) |
| **Test** | `62.394` | `14,24%` | `60.976` | `1.418` | `2,27%` | `148` | **Diisolasi penuh**, hanya dipakai sekali pada evaluasi akhir (Minggu 6) |

### 5.5 Data Balancing (Hanya pada Data Training)
Karena ketimpangan kelas ekstrem (`2,07%` positif, rasio `47,26 : 1`), penyeimbangan diterapkan **hanya pada tahap pelatihan (Train)** sementara Validation dan Test dipertahankan pada distribusi asli:
1. **Cost-Sensitive Learning & Pemilihan Threshold OOF (Pendekatan Utama):**
   - Menghitung `class_weights_dict = {0: 0.5103, 1: 24.6675}` (`compute_class_weight('balanced')`) untuk eksperimen pembanding pada *Logistic Regression* dan *Weighted BCE Loss* pada MLP.
   - Menghitung `scale_pos_weight = 48,33` (`315.482 / 6.527`) sebagai batas atas pada XGBoost, lalu **men-tuning `scale_pos_weight`** (`[1, 2, 5, 10, 20]`) pada 5-Fold Spatial CV karena bobot ekstrem cenderung mendistorsi probabilitas dan menurunkan *precision*.
   - Menerapkan **koreksi kalibrasi *prior log-odds*** serta memilih **threshold klasifikasi optimal dari prediksi Out-of-Fold (OOF)** alih-alih threshold default `0,5`.
2. **Evaluasi Dampak Oversampling / Bobot Ekstrem:**
   - Dibandingkan secara terkontrol terhadap model terkalibrasi tanpa *oversampling* sintetis (SMOTE), karena pada data tabular spasio-temporal berdimensi tinggi (`74` fitur, `322 ribu` baris) interpolasi sintetis berisiko mengaburkan batas geografis dan memperburuk kalibrasi probabilitas (Brier Score).

Rumus koreksi kalibrasi *prior log-odds* yang diterapkan:

$$
\text{logit}(\hat{p}_{\text{cal}}) = \text{logit}(\hat{p}) - \log(\text{spw})
$$

### 5.6 Ringkasan Data Preparation

1. **Apa yang dilakukan:**
   Filtering *noise* sensor (`confidence != 'low'`), perbaikan dekode sawit pra-1990 (`1989`) dan eksklusi lahan pra-sawit (`pre_frac >= 0.10`), agregasi *burn-cell* 500 m × 500 m (`438.037` sel bersih), rekayasa fitur kausal (`GAP_YEARS = 1`) meliputi jarak/fraksi sawit mosaik 120 m, jalan utama & kawasan lindung OSM, cuaca IDW NASA POWER, dan interaksi spasio-klimatik; dilanjutkan dengan **Spatial Block Split 70:15:15** (`block_id` ~22 km), *winsorizing* P99 + `log1p`, pembuangan 5 fitur *zero-variance*, `ColumnTransformer` (`StandardScaler` + `OneHotEncoder` + `OrdinalEncoder`) yang di-fit hanya di Train, hingga menghasilkan **`74` fitur bersih** siap latih.
2. **Mengapa penting:**
   - Pemisahan blok spasial 22 km *sebelum* transformasi + jeda temporal 1 tahun (`YoP <= t - 1`) + eksklusi *track* kebun pasca-2018 menjamin eksperimen **bebas dari *target*, *temporal*, *preprocessing*, maupun *spatial leakage***.
   - Agregasi *burn-cell* 500 m menghilangkan `59,09%` duplikasi overpass satelit sekaligus menciptakan fitur durasi/persistensi api yang informatif.
   - Transformasi `inv_dist`, `log1p`, dan `StandardScaler` menstabilkan distribusi miring sehingga performa *baseline* linear maupun *deep learning* meningkat drastis.
3. **Bagaimana implementasinya:**
   Diimplementasikan secara *reproducible* (`SEED = 42`) dalam `kode/integrasi_data.py`, `kode/eda_dan_prep.py`, dan notebook Google Colab `02_data_preparation.ipynb` menggunakan `pandas`, `numpy`, `rasterio`, `geopandas`, `cupy`/`scipy`, dan `scikit-learn` (`StratifiedGroupKFold`, `ColumnTransformer`, `StandardScaler`, `OneHotEncoder`, `OrdinalEncoder`), lalu disimpan di `data/splits/` dan `data/processed/prepared_splits.joblib`.

---

## 6. MODELING  **[M + O]**

> Setiap model (6.1, 6.2, 6.3) dijelaskan dalam dua fase: **Model Design [M]** (sub-bagian .1–.3) dan **Optimization [O]** (sub-bagian .4–.6).

### 6.1 Model 1 — Baseline Model

#### 6.1.1 Deskripsi Model  **[M]**

**Nama Model:** Logistic Regression (Regularisasi L2 / Ridge)  
**Teori Singkat:**  
*Logistic Regression* memodelkan *log-odds* peluang suatu sel bekas karhutla beralih fungsi menjadi perkebunan sawit sebagai kombinasi linear dari 74 fitur input:

$$
\log\left(\frac{\hat{p}_i}{1 - \hat{p}_i}\right) = \beta_0 + \mathbf{w}^{\top}\mathbf{x}_i, \qquad \hat{p}_i = \sigma(\beta_0 + \mathbf{w}^{\top}\mathbf{x}_i) = \frac{1}{1 + e^{-(\beta_0 + \mathbf{w}^{\top}\mathbf{x}_i)}}
$$

Bobot `w` diestimasi dengan meminimalkan *Binary Cross-Entropy Loss* (*Log-Loss*) ditambah penalti regularisasi L2 menggunakan algoritma optimasi kuasi-Newton (`lbfgs`).

**Alasan Pemilihan:**  
1. Menjadi tolok ukur (*baseline*) linear standar yang sangat cepat dilatih (`5,70–8,76 detik` pada `322.009` baris di Google Colab) sehingga layak untuk mengukur seberapa besar nilai tambah kompleksitas model non-linear (*XGBoost* dan *MLP*).
2. Menghasilkan probabilitas terkalibrasi secara alami (*Brier Score* `0.0177` pada *validation set*), penting untuk sistem pemeringkatan risiko restorasi lahan SDG 15.
3. Koefisien `w` pada fitur terstandarisasi dapat diinterpretasikan langsung guna memvalidasi arah pengaruh ekologis (mis. kedekatan sawit eksisting meningkatkan risiko, sedangkan kawasan lindung menekan risiko).

#### 6.1.2 Hypothesis Space & Inductive Bias  **[M]**

- **Model family / arsitektur:** *Generalized Linear Model* (klasifikasi biner linear).
- **Hypothesis space:** Himpunan seluruh fungsi pemisah linear (*hyperplane*) di ruang fitur terstandarisasi `ℝ⁷⁴`:

$$
\mathcal{H} = \lbrace f(\mathbf{x}) = \sigma(\beta_0 + \mathbf{w}^{\top}\mathbf{x}) \mid \mathbf{w} \in \mathbb{R}^{74},\; \beta_0 \in \mathbb{R} \rbrace
$$

- **Inductive bias / asumsi:** Hubungan antara setiap fitur terhadap *log-odds* konversi lahan bersifat **linear dan aditif** (tidak ada interaksi otomatis antar-fitur kecuali yang secara eksplisit direkayasa pada tahap *Feature Engineering*).
- **Implikasi terhadap dataset Anda:** Asumsi linear cukup mampu menangkap tren monotonik kuat (semakin dekat sawit eksisting, semakin tinggi peluang konversi), terlebih setelah fitur non-linear seperti `inv_dist_palm`, `inv_dist_recent_palm`, dan interaksi kunci (`access_x_near_palm`, `recent_x_near_palm`) ditambahkan pada Bab 5.2. Namun, *Logistic Regression* tetap terbatas dalam menangkap aturan ambang batas (*threshold*) non-linear multi-kondisi yang umum terjadi pada data geospasial dan iklim.

#### 6.1.3 Implementasi (Ringkas)  **[M]**
Implementasi lengkap yang menjadi sumber resmi seluruh metrik pada laporan ini tersedia pada notebook Google Colab `03_model_design_baseline_ml.ipynb` (`74` fitur bersih, split spasial Google Colab):
```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

# 1. Sebelum Tuning (Default)
lr_default = LogisticRegression(C=1.0, max_iter=100, solver="lbfgs", random_state=42)
lr_default.fit(X_tr, y_tr)

# 2. Sesudah Tuning (C optimal dari 5-Fold Spatial Block CV + OOF F1 threshold)
lr_tuned = LogisticRegression(C=0.05, max_iter=1500, solver="lbfgs", random_state=42)
lr_tuned.fit(X_tr, y_tr)
val_proba = lr_tuned.predict_proba(X_va)[:, 1]
val_pred = (val_proba >= 0.1550).astype(int)  # threshold dipilih dari OOF Train
```

#### 6.1.4 Optimization: Objective, Hyperparameter & Regularisasi  **[O]**

**Objective/loss yang dioptimalkan:** *Regularized Binary Cross-Entropy (Log-Loss) + Penalti L2*:

$$
\mathcal{L}(\mathbf{w}, \beta_0) = -\frac{1}{N} \sum_{i=1}^{N} \left[ y_i \log(\hat{p}_i) + (1 - y_i)\log(1 - \hat{p}_i) \right] + \frac{1}{2C}\lVert \mathbf{w} \rVert_2^2
$$

**Parameter & Tuning (5-Fold Spatial Block CV pada `Train`, 734 blok spasial, waktu total `219,7 detik`):**
```text
- Metode Tuning : Grid Search pada C ∈ [0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0]
- Skema Validasi: 5-Fold StratifiedGroupKFold berbasis block_id (~22 km) di Train
- Solver        : 'lbfgs' (max_iter = 1500)
- Regularisasi  : L2 (Ridge), Best C = 0.05 (CV PR-AUC = 0.2320 ± 0.0272; OOF ROC-AUC = 0.9052)
- Threshold F1  : 0.1550 (dipilih otomatis secara data-driven dari kurva PR Out-of-Fold Train)
```

| Nilai `C` | 5-Fold Spatial CV PR-AUC (Mean ± SD) | OOF ROC-AUC |
|----------:|-------------------------------------:|------------:|
| `0.005` | `0.2292 ± 0.0281` | `0.9059` |
| `0.010` | `0.2308 ± 0.0273` | `0.9060` |
| **`0.050` (Terbaik)** | **`0.2320 ± 0.0272`** | **`0.9052`** |
| `0.100` | `0.2318 ± 0.0267` | `0.9055` |
| `0.500` | `0.2319 ± 0.0263` | `0.9051` |
| `1.000` | `0.2319 ± 0.0261` | `0.9052` |
| `5.000` | `0.2317 ± 0.0263` | `0.9051` |

#### 6.1.5 Hasil Awal (Train & Validation Set — Google Colab)  **[O → P]**

Evaluasi dilakukan pada **Validation Set (`53.634` baris, `1.131` positif / `2,11%`, `145` blok spasial baru)** sementara *Test Set* tetap diisolasi:

| Konfigurasi Baseline | Split | Thr | Accuracy | Precision | Recall | F1-Score | PR-AUC | Lift | ROC-AUC | Bal. Acc | MCC | Brier | TN / FP / FN / TP | Waktu Latih |
|----------------------|:-----:|----:|---------:|----------:|-------:|---------:|-------:|-----:|--------:|---------:|----:|------:|------------------:|------------:|
| **1. LR Default** (Sebelum Tuning, `C=1.0`, `thr=0.5`) | Train | `0.500` | `0.9799` | `0.5362` | `0.0556` | `0.1008` | `0.2488` | `12.28×` | `0.9134` | `0.5273` | `0.1680` | `0.0171` | `315168 / 314 / 6164 / 363` | `8.76 s` |
| **1. LR Default** (Sebelum Tuning, `C=1.0`, `thr=0.5`) | **Val** | **`0.500`** | **`0.9792`** | **`0.5435`** | **`0.0884`** | **`0.1521`** | **`0.2570`** | **`12.19×`** | **`0.9205`** | **`0.5434`** | **`0.2133`** | **`0.0177`** | **`52419 / 84 / 1031 / 100`** | `8.76 s` |
| **2. LR Balanced Default** (`class_weight='balanced'`, `thr=0.5`) | Train | `0.500` | `0.8217` | `0.0902` | `0.8584` | `0.1633` | `0.2320` | `11.44×` | `0.9153` | `0.8397` | `0.2427` | `0.1234` | `258988 / 56494 / 924 / 5603` | `26.47 s` |
| **2. LR Balanced Default** (`class_weight='balanced'`, `thr=0.5`) | **Val** | **`0.500`** | **`0.8036`** | **`0.0878`** | **`0.8851`** | **`0.1597`** | **`0.2432`** | **`11.53×`** | **`0.9199`** | **`0.8435`** | **`0.2412`** | **`0.1352`** | **`42101 / 10402 / 130 / 1001`** | `26.47 s` |
| **3. LR Tuned** (Sesudah Tuning: `C=0.05`, OOF `thr=0.1550`) | Train | `0.155` | `0.9672` | `0.2740` | `0.3751` | `0.3167` | `0.2485` | `12.26×` | `0.9134` | `0.6772` | `0.3042` | `0.0171` | `308996 / 6486 / 4079 / 2448` | `5.70 s` |
| **3. LR Tuned** (Sesudah Tuning: `C=0.05`, OOF `thr=0.1550`) | **Val** | **`0.155`** | **`0.9643`** | **`0.2663`** | **`0.3961`** | **`0.3185`** | **`0.2566`** | **`12.17×`** | **`0.9208`** | **`0.6863`** | **`0.3072`** | **`0.0177`** | **`51269 / 1234 / 683 / 448`** | **`5.70 s`** |

**Analisis Singkat Baseline:**
- **Sebelum vs Sesudah Tuning:** Pada `LR Default (thr=0.5)`, terjadi *accuracy paradox* — Accuracy tampak `97,92%`, tetapi Recall hanya `8,84%` (`1.031` dari `1.131` konversi sawit terlewat) sehingga F1-Score hanya `0.1521`. Dengan tuning `C=0.05` dan pemilihan *threshold* optimal OOF (`0.1550`), **Validation F1-Score melonjak lebih dari 2× lipat (`0.1521 -> 0.3185`)**, Recall meningkat `4,5×` (`0.0884 -> 0.3961`), MCC naik (`0.2133 -> 0.3072`), dan probabilitas tetap terkalibrasi baik (`Brier = 0.0177`) dengan waktu latih hanya `5,70 detik` (inferensi `0,027 detik`).
- **Generalisasi:** Tidak terdapat *overfitting* (`Train F1 = 0.3167` vs `Val F1 = 0.3185`; `Train ROC-AUC = 0.9134` vs `Val ROC-AUC = 0.9208`).
- **Skenario Operasional (Operating Points di Validation, threshold dari OOF):** Pada kebijakan `Target Recall = 0.80` (`threshold = 0.0285`), model baseline menangkap **`85,32%`** lahan terkonversi dengan menandai `17,48%` (`9.373` sel) lahan terbakar (`Precision = 0.1030`).

![Evaluasi Baseline Logistic Regression (Validation Set)](../reports/logreg/evaluasi_baseline_val.png)

![Top 15 Koefisien Logistic Regression](../reports/logreg/koefisien_val.png)

---

### 6.2 Model 2 — ML / Advanced Model

#### 6.2.1 Deskripsi Model  **[M]**

**Nama Model:** *Extreme Gradient Boosting* (`XGBClassifier`)  
**Teori Singkat:**  
XGBoost adalah algoritma *Gradient Boosted Decision Trees (GBDT)* yang membangun ansambel `K` pohon regresi (CART) secara sekuensial (*additive training*):

$$
\hat{y}_i^{(t)} = \hat{y}_i^{(t-1)} + \eta f_t(\mathbf{x}_i), \qquad \mathcal{L}^{(t)} = \sum_{i=1}^{N} l\left(y_i, \hat{y}_i^{(t-1)} + f_t(\mathbf{x}_i)\right) + \sum_{k=1}^{t} \Omega(f_k)
$$

Setiap pohon baru `f_t` dioptimalkan menggunakan aproksimasi deret Taylor orde kedua (gradien `g_i` dan Hessian `h_i`) dengan penalti kompleksitas pohon:

$$
\Omega(f) = \gamma T + \frac{1}{2}\lambda \sum_{j=1}^{T} w_j^2 + \alpha \sum_{j=1}^{T} \lvert w_j \rvert
$$

Implementasi menggunakan metode histogram (`tree_method="hist"`) yang dipercepat pada **CUDA GPU (Google Colab T4)**.

**Alasan Pemilihan:**  
Data konversi lahan pasca-karhutla memiliki **interaksi non-linear dan efek ambang batas tajam** (misalnya risiko melonjak drastis hanya ketika jarak ke kebun sawit baru `< 1 km`, fraksi ekspansi 3 tahun terakhir tinggi, berada di luar kawasan lindung, serta mengalami kekeringan). XGBoost secara alami menangkap interaksi bersyarat tersebut tanpa perlu mendefinisikan semua kombinasi polinomial secara manual.

**Keunggulan:**
- Mampu memodelkan interaksi fitur non-linear orde tinggi dan efek ambang batas (*threshold*) secara otomatis.
- Mendukung regularisasi struktural eksplisit (`gamma`, `min_child_weight`, `reg_lambda`, `reg_alpha`, `subsample`, `colsample_bytree`) serta *early stopping* berbasis `aucpr`.
- Mendukung penyeimbangan kelas melalui `scale_pos_weight` (dikombinasikan dengan koreksi kalibrasi *prior log-odds*) dan sangat cepat dengan akselerasi GPU (`3,82–8,68 detik` per model tunggal di T4 GPU).
- Menyediakan *Feature Importance (Gain)* yang informatif untuk mendukung prioritisasi kebijakan SDG 15.

**Kelemahan:**
- Lebih rentan terhadap *overfitting* pada blok geografis jika kedalaman pohon dan bobot daun tidak diregularisasi ketat (terbukti pada model *default* dengan gap Train–Val PR-AUC sangat lebar).
- Penggunaan `scale_pos_weight > 1` menggeser skala probabilitas mentah ke atas sehingga membutuhkan tahap kalibrasi analitik *prior log-odds* agar probabilitas tetap akurat (*Brier Score* rendah).

#### 6.2.2 Hypothesis Space & Inductive Bias  **[M]**

- **Model family / arsitektur:** *Ensemble* pohon keputusan berbasis *gradient boosting* (*GBDT*).
- **Hypothesis space:** Himpunan penjumlahan fungsi tangga non-linear (*piecewise-constant functions*) yang mempartisi ruang fitur `ℝ⁷⁴` menjadi himpunan wilayah hiper-persegi panjang (*axis-aligned splits*).
- **Inductive bias / asumsi:** Data tabular heterogen dengan pola ambang batas lokal dan interaksi non-linear antar-fitur (tahan terhadap distribusi miring, perbedaan skala, dan multikolinearitas fitur geospasial).
- **Perbandingan dengan baseline:** Berbeda dengan *Logistic Regression* yang membatasi keputusan pada satu *hyperplane* global, XGBoost dapat membentuk aturan keputusan bertingkat (seperti membedakan dinamika ekspansi di Riau vs Sumatera Selatan atau membedakan kebakaran lahan gambut dekat kebun sawit baru vs kebakaran di kawasan lindung) sehingga meningkatkan **PR-AUC**, **ROC-AUC**, dan **F1-Score** secara konsisten di atas *baseline*.

#### 6.2.3 Implementasi (Ringkas)  **[M]**
Implementasi lengkap yang menjadi sumber resmi seluruh metrik pada laporan ini tersedia pada notebook Google Colab `03_model_design_advanced_ml.ipynb` (`74` fitur bersih, GPU T4):
```python
import numpy as np
import xgboost as xgb

def calibrate_spw(proba, spw):
    # Koreksi analitik prior log-odds agar probabilitas tetap terkalibrasi saat spw > 1.
    if spw <= 1.0:
        return proba
    p = np.clip(proba, 1e-7, 1.0 - 1e-7)
    return 1.0 / (1.0 + np.exp(-(np.log(p / (1.0 - p)) - np.log(spw))))

# 1. Sebelum Tuning (Parameter Awal Default)
xgb_default = xgb.XGBClassifier(
    objective="binary:logistic", eval_metric="aucpr", tree_method="hist", device="cuda",
    n_estimators=100, max_depth=6, learning_rate=0.1, scale_pos_weight=1.0, random_state=42
)
xgb_default.fit(X_tr, y_tr, verbose=False)

# 2. Sesudah Tuning (Best Params Trial 13 + Early Stopping + Kalibrasi Prior Log-Odds)
best_params = dict(
    max_depth=8, learning_rate=0.03, n_estimators=386, subsample=0.8,
    colsample_bytree=0.8, min_child_weight=80, gamma=5.0, reg_lambda=5.0,
    reg_alpha=0.0, scale_pos_weight=5.0, max_bin=512
)
xgb_tuned = xgb.XGBClassifier(
    objective="binary:logistic", eval_metric="aucpr", tree_method="hist",
    device="cuda", random_state=42, **best_params
)
xgb_tuned.fit(X_tr, y_tr, verbose=False)
val_proba = calibrate_spw(xgb_tuned.predict_proba(X_va)[:, 1], spw=5.0)
val_pred = (val_proba >= 0.1477).astype(int)  # threshold F1 optimal dari OOF Train
```

#### 6.2.4 Optimization: Hyperparameter Tuning  **[O]**

**Parameter Awal (Sebelum Tuning):**
```text
- n_estimators     : 100
- max_depth        : 6
- learning_rate    : 0.1
- min_child_weight : 1 (default)
- subsample        : 1.0 | colsample_bytree : 1.0
- gamma            : 0.0 | reg_lambda : 1.0 | reg_alpha : 0.0
- scale_pos_weight : 1.0 (dan pembanding balanced = 48.33)
- threshold        : 0.5000
```

**Hyperparameter Tuning (Random Search + 5-Fold Spatial Block CV + Per-Fold Early Stopping pada Google Colab T4 GPU):**
- **Metode:** *Randomized Search* (`ParameterSampler`, `15` trial acak + `1` konfigurasi *anchor* = `16` konfigurasi, total waktu tuning `562,3 detik` di GPU T4).
- **Search space:**
  - `max_depth`: `[4, 5, 6, 7, 8]`
  - `learning_rate`: `[0.03, 0.05]`
  - `subsample`: `[0.7, 0.8, 0.9]` | `colsample_bytree`: `[0.5, 0.65, 0.8]`
  - `min_child_weight`: `[10, 20, 40, 80]`
  - `gamma`: `[0.0, 0.5, 1.0, 2.0, 5.0]`
  - `reg_lambda`: `[5.0, 10.0, 25.0, 50.0]` | `reg_alpha`: `[0.0, 0.5, 2.0, 5.0]`
  - `scale_pos_weight`: `[1.0, 2.0, 5.0, 10.0, 20.0]`
  - `max_bin`: `[256, 512]`
  - `n_estimators`: `2500` dengan `early_stopping_rounds = 80` berbasis `aucpr` pada setiap fold.
- **Skema validasi:** **5-Fold `StratifiedGroupKFold` pada `block_id` (~22 km)** di dalam `Train` (`322.009` baris, `734` blok spasial), kemudian dievaluasi pada `Validation Set` (`53.634` baris, `145` blok spasial baru).
- **Best parameters (Trial 13):**
```text
- max_depth        : 8
- learning_rate    : 0.03
- n_estimators     : 386 (median best_iteration early stopping)
- subsample        : 0.8
- colsample_bytree : 0.8
- min_child_weight : 80
- gamma            : 5.0
- reg_lambda       : 5.0
- reg_alpha        : 0.0
- scale_pos_weight : 5.0 (dengan koreksi kalibrasi prior log-odds)
- max_bin          : 512
- OOF F1 threshold : 0.1477
```
- **Skor Validasi Sebelum vs Sesudah Tuning:**
  - **5-Fold Spatial CV PR-AUC (Train OOF):** `0.2756 ± 0.0243` (anchor) → **`0.2793 ± 0.0238`** (Trial 13 terbaik).
  - **Validation Set PR-AUC:** `0.2652` (*XGB Default `spw=1`*) / `0.2717` (*XGB Default `spw=48.33`*) → **`0.2888`** (*XGB Tuned Single*) dan **`0.2949`** (*XGB Tuned 5-Fold Spatial Bag*, naik `+0.0297` atau **lift `14,0×`** dibanding acak `0.0211`).
  - **Validation Set ROC-AUC:** `0.9318` → **`0.9360`** (*Single*) dan **`0.9365`** (*5-Fold Spatial Bag*).
  - **Validation Set F1-Score:** `0.1301` (*Default `spw=1`, `thr=0.5`*) / `0.2154` (*Default `spw=48.33`, `thr=0.5`*) → **`0.3515`** (*Single*) dan **`0.3514`** (*5-Fold Spatial Bag*, melonjak **2,7× lipat** dibanding default!).
  - **Uji Ablasi Tanpa `fire_year`:** 5-Fold Spatial CV PR-AUC tetap **`0.2751 ± 0.0223`** dengan OOF ROC-AUC **`0.9215`** (hanya turun `0.0042` dari `0.2793`), membuktikan performa model bertumpu pada pola spasial-ekologis sejati dan bukan sekadar tren tahun.

#### 6.2.5 Kontrol Overfitting  **[O]**

Pada kondisi *sebelum tuning* (`XGB Default`), terlihat indikasi **overfitting spasial yang tajam**: `Train PR-AUC = 0.5751` berbanding `Validation PR-AUC = 0.2652` (*gap* `0.3099`), serta pada `XGB Balanced Default` (`Train Recall = 0.9718` vs `Val Recall = 0.8205`, `Brier = 0.0868`). Untuk mengendalikan *overfitting* pada blok geografis baru, diterapkan enam mekanisme regularisasi sekaligus:
1. **Pembatasan Ukuran Daun (`min_child_weight = 80`):** Mencegah pembentukan daun spesifik yang hanya menghafal segelintir sel terbakar lokal pada satu blok spasial.
2. **Penalti Pemisahan Minimum (`gamma = 5.0`):** Sebuah cabang pohon hanya boleh dipecah apabila menghasilkan penurunan *loss* minimal `5.0`, sehingga memangkas *split* berbasis *noise*.
3. **Regularisasi Bobot Daun L2 (`reg_lambda = 5.0`):** Meredam besaran bobot daun agar prediksi tidak ekstrem.
4. **Stochastic Subsampling (`subsample = 0.8`, `colsample_bytree = 0.8`):** Setiap pohon hanya melatih 80% baris dan 80% fitur secara acak sehingga mengurangi korelasi antar-pohon.
5. **Learning Rate Kecil + Per-Fold Early Stopping (`learning_rate = 0.03`, `early_stopping_rounds = 80` pada `aucpr`):** Menghentikan pertumbuhan pohon tepat sebelum kinerja pada blok validasi spasial menurun (berhenti stabil di median `386` iterasi).
6. **Spatial-CV Bagging (5-Fold Ensemble) & Kalibrasi Prior Log-Odds:** Merata-ratakan probabilitas terkalibrasi dari 5 model *spatial fold* menurunkan varians antar-wilayah sekaligus meningkatkan `Validation PR-AUC` dari `0.2888` menjadi **`0.2949`** dengan `Brier Score` sangat rendah (**`0.0172`**).

#### 6.2.6 Hasil Model & Perbandingan Awal Baseline vs Advanced (Validation Set — Minggu 3)  **[O → P]**

Tabel berikut menyajikan perbandingan lengkap **Baseline (Logistic Regression)** vs **Advanced (XGBoost)** sebelum dan sesudah tuning pada **Validation Set (`53.634` baris, `1.131` positif / `2,11%`)**:

| Model & Tahap | Threshold | Accuracy | Precision | Recall | F1-Score | PR-AUC | ROC-AUC | MCC | Brier | Waktu Latih |
|---------------|----------:|---------:|----------:|-------:|---------:|-------:|--------:|----:|------:|------------:|
| 1. LR Default (Sebelum Tuning, `thr=0.5`) | `0.5000` | `0.9792` | `0.5435` | `0.0884` | `0.1521` | `0.2570` | `0.9205` | `0.2133` | `0.0177` | `8.76 s` |
| 2. LR Balanced Default (Sebelum Tuning, `thr=0.5`) | `0.5000` | `0.8036` | `0.0878` | `0.8851` | `0.1597` | `0.2432` | `0.9199` | `0.2412` | `0.1352` | `26.47 s` |
| **3. LR Tuned (Baseline Terbaik: `C=0.05`, OOF thr)** | **`0.1550`** | **`0.9643`** | **`0.2663`** | **`0.3961`** | **`0.3185`** | **`0.2566`** | **`0.9208`** | **`0.3072`** | **`0.0177`** | **`5.70 s`** |
| 4. XGB Default (Sebelum Tuning: `spw=1`, `thr=0.5`) | `0.5000` | `0.9791` | `0.5250` | `0.0743` | `0.1301` | `0.2652` | `0.9318` | `0.1918` | `0.0175` | `3.82 s` |
| 5. XGB Balanced Default (Sebelum Tuning: `spw=48.3`, `thr=0.5`) | `0.5000` | `0.8740` | `0.1240` | `0.8205` | `0.2154` | `0.2717` | `0.9301` | `0.2884` | `0.0868` | `3.64 s` |
| **6. XGB Tuned Single + Calib (Sesudah Tuning)** | **`0.1477`** | **`0.9675`** | **`0.3035`** | **`0.4173`** | **`0.3515`** | **`0.2888`** | **`0.9360`** | **`0.3397`** | **`0.0172`** | **`8.68 s`** |
| **7. XGB Tuned 5-Fold Spatial Bag + Calib (Terbaik)** | **`0.1477`** | **`0.9692`** | **`0.3157`** | **`0.3961`** | **`0.3514`** | **`0.2949`** | **`0.9365`** | **`0.3381`** | **`0.0172`** | **`40.35 s`** |

**Analisis Tambahan pada Validation Set (`XGB Tuned 5-Fold Spatial Bag + Calib`):**
- **Keunggulan atas Baseline:** XGBoost Tuned Spatial Bag mengungguli *Baseline Logistic Regression Tuned* di seluruh metrik utama: **PR-AUC `+0.0383`** (`0.2566 -> 0.2949`), **ROC-AUC `+0.0157`** (`0.9208 -> 0.9365`), **F1-Score `+0.0329`** (`0.3185 -> 0.3514`), **Precision `+0.0494`** (`0.2663 -> 0.3157`), **MCC `+0.0309`** (`0.3072 -> 0.3381`), serta **Brier Score lebih rendah** (`0.0177 -> 0.0172`).
- **Operating Points (Skenario Kebijakan Target Recall, threshold dari OOF):**

| Target Recall (Kebijakan) | Threshold OOF | Precision Aktual | Recall Aktual | Sel Ditandai | Flagged (%) |
|--------------------------:|--------------:|-----------------:|--------------:|-------------:|------------:|
| `0.50` | `0.0906` | `0.2370` | `0.5305` | `2.532` | `4,72%` |
| `0.70` | `0.0383` | `0.1614` | `0.7533` | `5.279` | `9,84%` |
| `0.80` | `0.0215` | `0.1249` | `0.8594` | `7.780` | `14,51%` |

  *(Artinya: untuk menangkap **85,94%** lahan terbakar yang kelak menjadi sawit, instansi KLHK/BRGM cukup memfokuskan pengawasan pada **14,51%** area terbakar — jauh lebih hemat dibanding baseline yang membutuhkan `17,48%` area.)*

- **Slice Error Analysis per Provinsi (Validation Set):**

| Provinsi | Jumlah Sel (N) | Positif | PR-AUC | ROC-AUC | Precision | Recall | F1-Score |
|----------|---------------:|--------:|-------:|--------:|----------:|-------:|---------:|
| **Riau** | `8.106` | `291` | **`0.4651`** | **`0.9502`** | `0.3880` | `0.6014` | **`0.4717`** |
| **Central Kalimantan** | `13.807` | `209` | `0.2866` | `0.9461` | `0.3065` | `0.4545` | `0.3661` |
| **West Kalimantan** | `17.161` | `249` | `0.2361` | `0.9477` | `0.2723` | `0.4177` | `0.3296` |
| **South Sumatra** | `14.560` | `382` | `0.2140` | `0.9031` | `0.2681` | `0.1937` | `0.2249` |

  *(Performa tertinggi dicapai di **Riau** dengan PR-AUC `0.4651` dan F1 `0.4717`, sedangkan **South Sumatra** memiliki Recall terendah `0.1937` pada threshold global `0.1477` — menjadi bahan berharga untuk error analysis & iterasi model Deep Learning pada tahap berikutnya.)*

![Evaluasi XGBoost Classifier (Validation Set)](../reports/xgboost_cv/evaluasi_xgboost_val.png)

![Top 15 Feature Importance XGBoost (Gain)](../reports/xgboost_cv/feature_importance_val.png)

---

### 6.3 Model 3 — Deep Learning Model (WAJIB)

#### 6.3.1 Deskripsi Model  **[M]**

**Nama Model:** Tabular Residual Multilayer Perceptron (`TabularResMLP` 4-Layer — hasil optimasi dari `TabularMLP` 3-Layer, PyTorch)

**Jenis Deep Learning:**
- [x] Multilayer Perceptron (MLP) — untuk tabular (*dikembangkan dengan Pre-Activation Residual Skip Connection*)
- [ ] Convolutional Neural Network (CNN) — untuk image
- [ ] Recurrent Neural Network (LSTM/GRU) — untuk sequential/text
- [ ] Transfer Learning — untuk image
- [ ] Transformer-based — untuk NLP
- [ ] Autoencoder — untuk unsupervised
- [ ] Neural Collaborative Filtering — untuk recommender

**Alasan Pemilihan:**  
Dataset kita berbentuk tabular spasio-temporal berdimensi `322.009` baris latih × `74` fitur terstandarisasi (gabungan fitur jarak sawit multi-radius, intensitas kebakaran, iklim, dan aksesibilitas OSM). Berbeda dari *Logistic Regression* (satu *hyperplane* global) maupun *XGBoost* (partisi tangga *axis-aligned*), arsitektur *Deep Tabular MLP / ResNet-MLP* (Gorishniy et al., NeurIPS 2021) mampu mempelajari **representasi fitur laten kontinu yang mulus (*smooth non-linear boundaries*)** sekaligus menggabungkan banyak fitur geospasial-iklim yang berkorelasi secara simultan. Penambahan *Pre-Activation Residual Skip Connection* (`h + F(h)`) memungkinkan jaringan berkapasitas 4 *hidden layers* dilatih secara stabil tanpa *vanishing gradients*, sementara *Binary Focal Loss* + kalibrasi *Platt Scaling* memfokuskan gradien pada sampel bekas karhutla yang sulit dibedakan di kelas minoritas (`2,03%`).

#### 6.3.2 Arsitektur Model, Hypothesis Space & Inductive Bias  **[M]**

- **Inductive bias arsitektur:** *Smooth continuous feature composition* pada ruang vektor `ℝ⁷⁴` dengan *residual identity shortcut* (`h + F(h)`), mengasumsikan bahwa kombinasi linier bertingkat dengan aktivasi non-linear halus (`SiLU`) mampu membentuk batas keputusan probabilistik yang halus lintas fitur kontinu tanpa asumsi lokalitas spasial piksel (CNN) maupun urutan waktu (RNN).
- **Hypothesis space:** Himpunan fungsi kontinu terdiferensialkan `f_θ : ℝ⁷⁴ → ℝ` yang diparameterisasi oleh 4 *hidden linear layers* (`74 → 256 → [256 → 256 + skip] → 64 → 1`) dengan total **`168.961` parameter trainable** (rasio sampel latih terhadap parameter = `1,91×`). Dibandingkan pula dengan arsitektur pembanding 3 *hidden layers* lebih ringkas: `MLP 128-64-32` (`20.417` parameter) dan `MLP 256-128-64` (`61.313` parameter).

**Deskripsi Layer Model Final (`Exp-4: TabularResMLP 4-Layer`):**

| No | Blok / Layer | Operasi & Konfigurasi | Output Shape | Jumlah Parameter |
|---:|---|---|---|---:|
| 1 | Input + Regularisasi Input | `GaussianFeatureNoise(std=0.05)` *(aktif saat train saja)* | `(Batch, 74)` | `0` |
| 2 | Hidden 1 (`Stem`) | `Linear(74 → 256)` | `(Batch, 256)` | `19.200` |
| 3 | Hidden 2 (`ResBlock-1a`) | `BatchNorm1d(256)` → `SiLU` → `Dropout(0.35)` → `Linear(256 → 256)` | `(Batch, 256)` | `66.304` |
| 4 | Hidden 3 (`ResBlock-1b`) | `BatchNorm1d(256)` → `SiLU` → `Dropout(0.21)` → `Linear(256 → 256)` + **Skip (`x + F(x)`)** | `(Batch, 256)` | `66.304` |
| 5 | Hidden 4 (`Bottleneck Head`) | `BatchNorm1d(256)` → `SiLU` → `Dropout(0.245)` → `Linear(256 → 64)` → `BatchNorm1d(64)` → `SiLU` → `Dropout(0.175)` | `(Batch, 64)` | `17.088` |
| 6 | Output Layer | `Linear(64 → 1)` *(logit; inisialisasi bias Prior Log-Odds `-3,8781`)* | `(Batch, 1)` | `65` |
| | **Total** | **Trainable: `168.961` \| Non-trainable: `0`** | | **`168.961`** |

#### 6.3.3 Input & Preprocessing Khusus  **[M]**

- **Input shape:** `(74,)` bertipe `float32` (terverifikasi `0` nilai `NaN`/`Inf`, 0 blok spasial tumpang tindih antara `Train` `734` blok dan `Validation` `145` blok).
- **Preprocessing khusus untuk Deep Learning:**
  1. **Standardisasi & Transformasi Non-Linear (dari Bab 5):** Seluruh 64 fitur kontinu telah di-*winsorize* P99, ditransformasi `log1p`, dan distandardisasi (`StandardScaler`, `μ = 0, σ = 1` di-fit hanya di Train) agar gradien backpropagation konvergen cepat dan stabil.
  2. **Prior Log-Odds Output Bias Initialization:** Bias layer output diinisialisasi menggunakan *prior log-odds* sebesar `-3,8781` (`π = 0,0203`) sehingga pada epoch pertama jaringan tidak mengalami lonjakan *initial loss* akibat ketidakseimbangan kelas ekstrem.
  3. **Input Gaussian Feature Noise (`std = 0.05`):** Penambahan *noise* Gaussian ringan pada vektor input khusus saat fase `train()` untuk mencegah jaringan menghafal koordinat/nilai eksak blok spasial pelatihan.
  4. **Pemilihan Mini-Batch Besar (`batch_size = 512` & `1024`):** Pada prevalensi positif `2,03%`, `batch_size = 32` menyebabkan lebih dari 51% mini-batch tidak memuat sampel positif sama sekali, sehingga gradien sangat berisik. Dengan `batch_size = 512`, tiap batch rata-rata memuat ~`10` sampel positif (dan ~`21` pada `1024`), sekaligus memaksimalkan throughput GPU T4 dengan *Mixed Precision* (FP16 forward/backward, FP32 loss).

Rumus inisialisasi bias *prior log-odds* pada layer output:

$$
b_0 = \log\left(\frac{\pi}{1 - \pi}\right) = -3.8781 \qquad (\pi = 0.0203)
$$

#### 6.3.4 Optimization: Konfigurasi Training & Eksperimen  **[O]**

**Training Configuration (Model Final Terpilih — `Exp-4: TabularResMLP 4-Layer`):**
```text
- Framework        : PyTorch 2.x (CUDA GPU + Mixed Precision AMP FP16/FP32)
- Optimizer        : AdamW (decoupled weight_decay = 3e-3 hanya pada bobot matriks, 0.0 pada bias & BatchNorm)
- Learning Rate    : 5e-4 dengan Linear Warmup (3 epoch: 2.33e-4 -> 5.00e-4) + CosineAnnealingLR (eta_min = 1e-5)
- Loss Function    : Binary Focal Loss (alpha = 0.75, gamma = 1.5, dihitung dalam FP32) + Kalibrasi Platt Scaling
- Metrics Pantauan : Val PR-AUC (utama untuk Early Stopping & Checkpoint), Val ROC-AUC, Val Log-Loss, Val Brier
- Batch Size       : 512 (dibandingkan terhadap 1024)
- Epochs           : max_epochs = 80, min_epochs = 30 -> Best Epoch = 6, berhenti di Epoch 30 (restore bobot terbaik!)
- Validation Set   : Validation Set terpisah (53.634 baris, 145 blok spasial baru; Test Set tetap terkunci)
- Callbacks        : EarlyStoppingMonitor (patience = 12 pada Val PR-AUC), ModelCheckpoint, NaN/Inf Guard
- Regularisasi     : Pre-Act Residual Skip + BatchNorm1d + Dropout (0.35/0.21/0.245/0.175) + Input Gaussian Noise (0.05) + AdamW Weight Decay (3e-3) + Gradient Clipping (max_norm = 1.0)
- Threshold OOF    : 0.1912 (dipilih murni dari prediksi 5-Fold Spatial-CV Out-of-Fold pada Train, 0% leakage)
```

**Tabel Eksperimen Optimasi Deep Learning — Sebelum Tuning vs 4 Konfigurasi Tuning (Google Colab T4 GPU, Validation Set):**

| Tahap | Eksperimen | Arsitektur | Params | LR | BS | Loss & Kalibrasi | Regularisasi & Scheduler | Best/Stop Ep | Train PR-AUC | Val PR-AUC | PR Gap | Val ROC-AUC | Val LogLoss | Val Brier | Waktu |
|---|---|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Sebelum | **Before-1: DL Default** | MLP 128-64-32 | `19.969` | `1e-3` | `1024` | BCE (`pw=1`, uncal) | Tanpa Reg/ES (No BN/Drop/WD/Sched) | `3/30` *(NoRestore)* | `0.6583` | `0.1969` | `+0.4614` | `0.9064` | `0.0834` | `0.0204` | `52.99 s` |
| Sebelum | **Before-2: DL Balanced** | MLP 128-64-32 | `19.969` | `1e-3` | `1024` | BCE (`pw=48.3`, uncal) | Tanpa Reg/ES + `pw=balanced` | `4/30` *(NoRestore)* | `0.4094` | `0.2247` | `+0.1847` | `0.9099` | `0.2649` | `0.0832` | `46.11 s` |
| Tuning | **Exp-1: MLP 3-Layer** | MLP 128-64-32 | `20.417` | `1e-3` | `1024` | BCE (`pw=1.0`) | BN + Drop(0.30) + GradClip + Plateau + ES | `16/30` | `0.3453` | `0.2786` | `+0.0667` | `0.9308` | `0.0670` | `0.0174` | `55.99 s` |
| Tuning | **Exp-2: Wide MLP** | MLP 256-128-64 | `61.313` | `1e-3` | `1024` | WBCE (`pw=5`) + Prior Calib | BN + SiLU + Drop(0.35) + Noise(0.03) + AdamW(1e-3) + ES | `9/30` | `0.3030` | `0.2828` | `+0.0202` | `0.9297` | `0.0673` | `0.0174` | `57.86 s` |
| Tuning | **Exp-3: ResMLP StrongReg** | ResMLP 4-Layer | `168.961` | `1e-3` | `1024` | WBCE (`pw=3`) + Prior Calib | Skip + BN + SiLU + Drop(0.35) + Noise(0.05) + AdamW(3e-3) + Plateau + ES | `8/30` | `0.3438` | `0.2811` | `+0.0627` | `0.9323` | `0.0666` | `0.0174` | `64.44 s` |
| **Tuning (Terbaik)** | **Exp-4: ResMLP Focal+Cosine** | **ResMLP 4-Layer** | **`168.961`** | **`5e-4`** | **`512`** | **Focal (`α=0.75, γ=1.5`) + Platt Calib** | **Skip + BN + SiLU + Drop(0.35) + Noise(0.05) + AdamW(3e-3) + Cosine + ES** | **`6/30`** | **`0.3091`** | **`0.2838`** | **`+0.0253`** | **`0.9317`** | **`0.0666`** | **`0.0173`** | **`127.85 s`** |

**Alasan Pemilihan Konfigurasi Final (`Exp-4` + 5-Fold Spatial-CV Bagging):**  
`Exp-4` meraih **Validation PR-AUC tunggal tertinggi (`0.2838`)** dan **Brier Score terendah (`0.0173`)** di antara seluruh eksperimen, sekaligus memangkas *generalization gap* secara drastis dari **`+0.4614`** (`DL Default`) menjadi hanya **`+0.0253`** (penurunan overfitting `-0.4361`). Kombinasi `lr = 5e-4`, `batch_size = 512`, *Binary Focal Loss*, dan *CosineAnnealingLR* menjaga pembaruan gradien jauh lebih halus dibanding `Exp-3` (`lr = 1e-3`, `Gap = +0.0627`). Ketika diperkuat dengan **5-Fold Spatial-CV Bagging** (`CV PR-AUC = 0.2610 ± 0.0190`), performa Validation semakin stabil: **PR-AUC `0.2841` (`Lift 13,47×`)**, **ROC-AUC `0.9334`**, **F1-Score `0.3473`**, **MCC `0.3349`**, dan **Brier Score `0.0173`**.

**Perbandingan Lengkap Deep Learning — Sebelum Tuning vs Sesudah Tuning (Train & Validation Set, Google Colab T4 GPU):**

| Konfigurasi Deep Learning | Split | Thr | Accuracy | Precision | Recall | F1-Score | PR-AUC | Lift | ROC-AUC | Bal. Acc | MCC | Brier | TN / FP / FN / TP | Train / Infer |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1. DL Default** (`pw=1`, No Reg/ES, `thr=0.5`) | Train | `0.500` | `0.9862` | `0.7936` | `0.4294` | `0.5573` | `0.6583` | `32.48×` | `0.9772` | `0.7136` | `0.5779` | `0.0110` | `314753 / 729 / 3724 / 2803` | `52.99 s / -` |
| **1. DL Default** (`pw=1`, No Reg/ES, `thr=0.5`) | **Val** | **`0.500`** | **`0.9750`** | **`0.3074`** | **`0.1468`** | **`0.1987`** | **`0.1969`** | **`9.34×`** | **`0.9064`** | **`0.5698`** | **`0.2010`** | **`0.0204`** | **`52129 / 374 / 965 / 166`** | `52.99 s / 0.016 s` |
| **2. DL Balanced Default** (`pw=48.3`, No Reg/ES) | Train | `0.500` | `0.8973` | `0.1638` | `0.9908` | `0.2812` | `0.4094` | `20.20×` | `0.9750` | `0.9431` | `0.3808` | `0.0741` | `282479 / 33003 / 60 / 6467` | `46.11 s / -` |
| **2. DL Balanced Default** (`pw=48.3`, No Reg/ES) | **Val** | **`0.500`** | **`0.8863`** | **`0.1267`** | **`0.7454`** | **`0.2165`** | **`0.2247`** | **`10.66×`** | **`0.9099`** | **`0.8173`** | **`0.2766`** | **`0.0832`** | **`46691 / 5812 / 288 / 843`** | `46.11 s / 0.015 s` |
| **3. DL Tuned Exp-1** (`MLP 128-64-32 + BN/Drop/ES`) | **Val** | `0.172` | `0.9688` | `0.3071` | `0.3828` | `0.3408` | `0.2786` | `13.21×` | `0.9308` | `0.6821` | `0.3271` | `0.0174` | `51526 / 977 / 698 / 433` | `55.99 s / 0.020 s` |
| **4. DL Tuned Single + Calib** (`Exp-4 ResMLP 4L`) | Train | `0.191` | `0.9711` | `0.3286` | `0.4075` | `0.3639` | `0.3091` | `15.25×` | `0.9377` | `0.6952` | `0.3514` | `0.0162` | `310048 / 5434 / 3867 / 2660` | `127.85 s / -` |
| **4. DL Tuned Single + Calib** (`Exp-4 ResMLP 4L`) | **Val** | **`0.191`** | **`0.9687`** | **`0.3069`** | **`0.3837`** | **`0.3411`** | **`0.2838`** | **`13.46×`** | **`0.9317`** | **`0.6825`** | **`0.3274`** | **`0.0173`** | **`51523 / 980 / 697 / 434`** | `127.85 s / 0.019 s` |
| **5. DL Tuned 5-Fold Spatial Bag + Calib (Terbaik)** | **Val** | **`0.191`** | **`0.9678`** | **`0.3030`** | **`0.4067`** | **`0.3473`** | **`0.2841`** | **`13.47×`** | **`0.9334`** | **`0.6933`** | **`0.3349`** | **`0.0173`** | **`51445 / 1058 / 671 / 460`** | **`552.22 s / 0.138 s`** |

**Ringkasan Delta Dampak Tuning & Regularisasi Deep Learning (Validation Set):**
- **PR-AUC:** `0.1969` → **`0.2841`** (**`+0.0872`**, atau **`+44,3%`** relatif; Lift naik `9,34×` → `13,47×`).
- **ROC-AUC:** `0.9064` → **`0.9334`** (**`+0.0270`**).
- **F1-Score:** `0.1987` → **`0.3473`** (**`+0.1486`**, melonjak **`1,75×`**); **Recall** melonjak hampir **`2,8×`** (`0.1468` → `0.4067`) sambil mempertahankan Precision di `~30,3%`.
- **MCC:** `0.2010` → **`0.3349`** (**`+0.1339`**).
- **Kalibrasi (Brier Score):** `0.0204` (`Default`) / `0.0832` (`Balanced`) → **`0.0173`** (**`-0.0032`** vs Default, **`-0.0660`** vs Balanced).
- **Overfitting Gap (`Train PR-AUC - Val PR-AUC`):** `0.4614` → **`0.0253`** (**turun `-0.4361`**!).

**Slice Error Analysis per Provinsi & Top 5 Permutation Feature Importance (Deep Learning, Validation Set):**

| Provinsi | Jumlah Sel (N) | Positif | PR-AUC | ROC-AUC | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Riau** | `8.106` | `291` | **`0.4513`** | `0.9484` | `0.3717` | `0.6323` | **`0.4682`** |
| **Central Kalimantan** | `13.807` | `209` | `0.2701` | **`0.9495`** | `0.2924` | `0.4785` | `0.3630` |
| **West Kalimantan** | `17.161` | `249` | `0.2488` | `0.9448` | `0.2528` | `0.4458` | `0.3227` |
| **South Sumatra** | `14.560` | `382` | `0.1974` | `0.8942` | `0.2686` | `0.1702` | `0.2083` |

*(Menariknya, di **West Kalimantan** Deep Learning mencatat `Val PR-AUC = 0.2488`, sedikit melampaui XGBoost `0.2361`; sementara pada **Permutation Feature Importance**, 5 fitur terpenting bagi ResNet-MLP adalah `fire_year` (`ΔPR = +0.0964`), `inv_dist_recent_palm` (`+0.0784`), `inv_dist_palm` (`+0.0774`), `recent_x_near_palm` (`+0.0263`), dan `recent_palm_frac_3km` (`+0.0223`) — konsisten dengan temuan ekologis EDA dan XGBoost.)*

#### 6.3.5 Implementasi (Ringkas)  **[M + O]**

**Framework:** PyTorch (implementasi lengkap pada notebook Google Colab `04_deep_learning.ipynb`):
```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class PreActResBlock(nn.Module):
    def __init__(self, dim=256, dropout=0.35):
        super().__init__()
        self.block = nn.Sequential(
            nn.BatchNorm1d(dim), nn.SiLU(inplace=True), nn.Dropout(dropout), nn.Linear(dim, dim),
            nn.BatchNorm1d(dim), nn.SiLU(inplace=True), nn.Dropout(dropout * 0.6), nn.Linear(dim, dim),
        )
    def forward(self, x):
        return x + self.block(x)

class TabularResMLP(nn.Module):
    def __init__(self, input_dim=74, stem_dim=256, bottleneck_dim=64, dropout=0.35, noise_std=0.05):
        super().__init__()
        self.noise_std = noise_std
        self.stem = nn.Linear(input_dim, stem_dim)
        self.res_block = PreActResBlock(stem_dim, dropout=dropout)
        self.head = nn.Sequential(
            nn.BatchNorm1d(stem_dim), nn.SiLU(inplace=True), nn.Dropout(dropout * 0.7),
            nn.Linear(stem_dim, bottleneck_dim),
            nn.BatchNorm1d(bottleneck_dim), nn.SiLU(inplace=True), nn.Dropout(dropout * 0.5),
        )
        self.output_layer = nn.Linear(bottleneck_dim, 1)

    def forward(self, x):
        if self.training and self.noise_std > 0:
            x = x + torch.randn_like(x) * self.noise_std
        h = self.res_block(self.stem(x))
        return self.output_layer(self.head(h)).squeeze(-1)

# Konfigurasi Optimasi Model Final (Exp-4):
# - Loss      : BinaryFocalLoss(alpha=0.75, gamma=1.5) + Platt Scaling Calibration
# - Optimizer : torch.optim.AdamW(..., lr=5e-4, weight_decay=3e-3 pada matriks bobot)
# - Scheduler : Linear Warmup (3 epoch) + CosineAnnealingLR(T_max=77, eta_min=1e-5)
# - Kontrol   : Mixed Precision AMP, clip_grad_norm_(1.0), EarlyStopping(patience=12, min_epochs=30)
```

#### 6.3.6 Training Process & Diagnosis Optimasi  **[O]**

- **Training Time:**
  - Model Final Single (`Exp-4`, 30 epoch): **`127,85 detik`** (`~2,1 menit`, rata-rata `4,26 detik/epoch`), inferensi Validation `0,019 detik`.
  - Model Final 5-Fold Spatial-CV Bag (`5 × 30 epoch`): **`552,22 detik`** (`~9,2 menit`), inferensi Validation `0,138 detik`.
  - Total seluruh eksperimen Tahap A + Tahap B (6 konfigurasi): `405,24 detik` (`~6,8 menit`).
- **Computational Resource:** **NVIDIA Tesla T4 GPU (Google Colab)**, CUDA Mixed Precision FP16 AMP, puncak pemakaian memori GPU (**Peak VRAM**) = **`130,6 MB`**.

**Training History & Visualisasi Evaluasi Deep Learning:**

![Dashboard Monitoring Pelatihan 6-Panel — Exp-4 Tabular ResNet-MLP](../reports/deep_learning/dl_training_monitoring_dashboard.png)

![Kurva Belajar Sebelum Tuning vs Sesudah Tuning](../reports/deep_learning/dl_before_after_learning_curves.png)

![Ringkasan Dampak Tuning & Kontrol Overfitting Deep Learning](../reports/deep_learning/dl_before_after_bar.png)

![Evaluasi 4-Panel Deep Learning (PR, ROC, Calibration, Confusion Matrix)](../reports/deep_learning/evaluasi_dl_val.png)

**Analisis Diagnosis Training (Berdasarkan Kurva & Log `history_Exp-4_ResMLP_4L_Focal_Cosine.csv`):**
1. **Apakah model mengalami overfitting?**  
   - *Sebelum tuning* (`DL Default`), terjadi **spatial overfitting sangat parah**: `Val Log-Loss` terus naik dari `0.0683` (Epoch 3) ke `0.0834` (Epoch 30) dan `Val PR-AUC` merosot dari `0.2699` ke `0.1969` (`Train-Val Gap = +0.4614`).
   - *Sesudah tuning* (`Exp-4`), **overfitting berhasil dikendalikan dengan sangat baik**: berkat kombinasi `Dropout(0.35)`, `GaussianFeatureNoise(0.05)`, `AdamW(wd=3e-3)`, dan **`EarlyStoppingMonitor` yang memulihkan bobot terbaik pada Epoch 6**, *PR-AUC Gap* pada bobot terbaik hanya **`+0.0253`** (`Train 0.3091` vs `Val 0.2838`). Tanpa pemulihan bobot (bila dibiarkan sampai Epoch 30), gap akan melebar ke `+0.1906` — membuktikan peran krusial *Early Stopping + ModelCheckpoint*.
2. **Apakah model sudah converge?**  
   - **Ya, sudah converge.** `Val PR-AUC` melonjak tajam pada Epoch 1–6 (`0.2265 → 0.2604 → 0.2696 → 0.2772 → 0.2772 → 0.2838`), mencapai puncaknya di **Epoch 6**, lalu mendatar di kisaran `0.262–0.280` selama 24 epoch berikutnya hingga dihentikan otomatis oleh *Early Stopping* di Epoch 30 (`min_epochs = 30`, `patience = 12`).
3. **Apakah perlu lebih banyak epoch?**  
   - **Tidak perlu.** Setelah Epoch 6, `Train Loss` terus menurun (`0.0123 → 0.0096`), tetapi `Val Loss` justru cenderung naik (`0.0131 → 0.0135`) dan `Val PR-AUC` tidak lagi melampaui Epoch 6. Menambah epoch di atas 30 tidak akan meningkatkan generalisasi spasial dan hanya memperbesar waktu komputasi.
4. **Apakah learning rate sesuai (loss stabil/osilasi/lambat)?**  
   - **Ya, sangat sesuai dan stabil.** Fase *Linear Warmup* 3 epoch (`2.33e-4 → 3.67e-4 → 5.00e-4`) mencegah lonjakan awal, lalu `CosineAnnealingLR` menurunkan LR secara mulus hingga `3.66e-4` pada Epoch 30. Stabilitas pembaruan terkonfirmasi oleh ***Pre-Clip Gradient L2 Norm* yang sangat halus di rentang `[0.0200, 0.0760]`** (jauh di bawah ambang *clipping* `1.0`, tanpa *exploding* maupun *vanishing gradients*) dan pertumbuhan *Weight L2 Norm* yang terkendali (`40,89 → 46,14`).

#### 6.3.7 Model Summary
Model final tersimpan di `models/dl_best_single.pt` (`679 KB`) dan `models/dl_spatial_bag_5fold.pt` (`3,3 MB`) beserta konfigurasi di `reports/deep_learning/best_dl_config.json`. Berikut ringkasan arsitektur layer-by-layer (`TabularResMLP` 4-Layer, input `74` fitur):
```text
=== BAB 6.3.7 — MODEL SUMMARY (Exp-4: Tabular ResNet-MLP 4-Layer + Focal + CosineLR) ===
Layer                   Type                 Output Shape    Params   Trainable
-------------------------------------------------------------------------------
input_noise             GaussianFeatureNoise (Batch, 74)          0           0
stem                    Linear               (Batch, 256)    19,200      19,200
res_blocks.0.block.0    BatchNorm1d          (Batch, 256)       512         512
res_blocks.0.block.1    SiLU                 (Batch, 256)         0           0
res_blocks.0.block.2    Dropout(p=0.35)      (Batch, 256)         0           0
res_blocks.0.block.3    Linear               (Batch, 256)    65,792      65,792
res_blocks.0.block.4    BatchNorm1d          (Batch, 256)       512         512
res_blocks.0.block.5    SiLU                 (Batch, 256)         0           0
res_blocks.0.block.6    Dropout(p=0.21)      (Batch, 256)         0           0
res_blocks.0.block.7    Linear               (Batch, 256)    65,792      65,792
head.0                  BatchNorm1d          (Batch, 256)       512         512
head.1                  SiLU                 (Batch, 256)         0           0
head.2                  Dropout(p=0.245)     (Batch, 256)         0           0
head.3                  Linear               (Batch, 64)     16,448      16,448
head.4                  BatchNorm1d          (Batch, 64)        128         128
head.5                  SiLU                 (Batch, 64)          0           0
head.6                  Dropout(p=0.175)     (Batch, 64)          0           0
output_layer            Linear               (Batch, 1)          65          65
-------------------------------------------------------------------------------
Total parameters         : 168,961
Trainable parameters     : 168,961
Non-trainable parameters : 0
Rasio Sampel Train/Param : 1.91x (322,009 sampel latih / 168,961 parameter)
```

---

## 7. EVALUATION  **[P]**

### 7.1 Metrik Evaluasi

Sesuai formulasi *Learning Problem* di Bab 3.2 (klasifikasi biner pada data spasio-temporal dengan ketimpangan kelas ekstrem `2,07%` positif, rasio `1 : 47,26`), digunakan rangkaian metrik evaluasi berikut:

- **PR-AUC (*Precision-Recall Area Under Curve*) & Lift *(Metrik Utama)*:** Mengukur luas kurva *Precision vs Recall* di seluruh ambang batas (*threshold*) tanpa dipengaruhi oleh besarnya jumlah *True Negative* (`~97,9%`). Nilai *Lift* (`PR-AUC / base_rate`) menunjukkan berapa kali lipat performa model dibandingkan tebakan acak (`0,0211` pada Validation / `0,0227` pada Test).
- **ROC-AUC (*Receiver Operating Characteristic AUC*):** Mengukur probabilitas suatu sel terbakar yang benar-benar terkonversi menjadi sawit diberi skor risiko lebih tinggi daripada sel non-konversi (selaras dengan target proyek `ROC-AUC ≥ 0.80`).
- **F1-Score, Precision, dan Recall (pada Threshold Optimal OOF):** Mengukur keseimbangan antara ketepatan penandaan risiko (*Precision*) dan kelengkapan penangkapan lahan yang terkonversi (*Recall*) menggunakan *threshold* data-driven dari prediksi Out-of-Fold (OOF) *Train*.
- **MCC (*Matthews Correlation Coefficient*) & Balanced Accuracy:** Metrik tunggal yang jujur dan tahan terhadap ketidakseimbangan kelas ekstrem.
- **Brier Score:** Mengukur kualitas **kalibrasi probabilitas** (makin kecil makin baik). Krusial agar skor risiko yang diberikan ke KLHK/BRGM mencerminkan peluang konversi lahan sebenarnya.
- **Confusion Matrix & Operating Points (Target Recall 50% / 70% / 80%):** Menampilkan rincian `TN / FP / FN / TP` serta proporsi luas area yang perlu diawasi (`Flagged %`) untuk skenario kebijakan restorasi lapangan SDG 15.

Rumus metrik klasifikasi dan kalibrasi probabilitas yang digunakan:

$$
\text{Precision} = \frac{TP}{TP + FP}, \qquad \text{Recall} = \frac{TP}{TP + FN}, \qquad \text{Brier Score} = \frac{1}{N} \sum_{i=1}^{N} (\hat{p}_i - y_i)^2
$$

**Justifikasi pemilihan metrik:**  
*Accuracy* **tidak cukup dan menyesatkan** sebagai metrik utama pada dataset ini karena fenomena ***Accuracy Paradox*** — model naif yang menebak seluruh sel sebagai `0` (tidak konversi) sudah meraih *Accuracy* `~97,9%`, tetapi memiliki *Recall* `0%` sehingga gagal total mencegah konversi ilegal. Hal ini terbukti langsung di Bab 6.1–6.3: model default pada `thr = 0.5` mencetak *Accuracy* `97,5%–97,9%`, padahal *Recall*-nya hanya `7,4%–14,7%`. Oleh karena itu, **PR-AUC, Lift, ROC-AUC, F1-Score, MCC, dan Brier Score** adalah tolok ukur yang paling selaras dengan *Objective* matematis (*Weighted BCE* / *Focal Loss*) dan tujuan praktis SDG 15.

### 7.2 Hasil Evaluasi Model (pada Test Set)

> **Status Isolasi Test Set:** Evaluasi akhir dilakukan **sekali saja** pada **Held-Out Test Set (`test.parquet`, `62.394` baris, `1.418` positif / `2,27%`, `60.976` negatif, `148` blok spasial baru dengan `0` overlap terhadap Train dan Validation)** melalui notebook `05_evaluation_comparison.ipynb` dengan me-load model final yang sudah disimpan di Google Drive (`logreg_baseline.joblib`, `xgboost_best.json`, `dl_best_single.pt`, dan `dl_spatial_bag_5fold.pt`). Baseline tebakan acak Test Set adalah `PR-AUC = 0.0227`.

#### 7.2.1 Model 1 — Baseline (`Logistic Regression Tuned`, `C = 0.05`, OOF `thr = 0.1550`)

**Metrik (Held-Out Test Set — `62.394` sel):**
```text
- Accuracy          : 0.9628
- Precision         : 0.2826
- Recall            : 0.4147
- F1-Score          : 0.3361
- PR-AUC (Lift)     : 0.2841 (12.50× di atas acak 0.0227)
- ROC-AUC           : 0.9191
- Balanced Accuracy : 0.6951
- MCC               : 0.3239
- Brier Score       : 0.0187
- Confusion Matrix  : TN = 59.483 | FP = 1.493 | FN = 830 | TP = 588
```

#### 7.2.2 Model 2 — Advanced/ML (`XGBoost Tuned + Prior Log-Odds Calib`, `spw = 5.0`, OOF `thr = 0.1477`)

**Metrik (Held-Out Test Set — `62.394` sel):**
```text
[Varian Utama: XGBoost 5-Fold Spatial Bag + Calib]
- Accuracy          : 0.9641
- Precision         : 0.2804
- Recall            : 0.3695
- F1-Score          : 0.3188
- PR-AUC (Lift)     : 0.2578 (11.34× di atas acak 0.0227)
- ROC-AUC           : 0.9248
- Balanced Accuracy : 0.6737
- MCC               : 0.3038
- Brier Score       : 0.0191
- Confusion Matrix  : TN = 59.631 | FP = 1.345 | FN = 894 | TP = 524

[Pembanding: XGBoost Tuned Single (xgboost_best.json)]
- Accuracy = 0.9631 | Precision = 0.2753 | Recall = 0.3815 | F1 = 0.3198
- PR-AUC = 0.2533 (Lift 11.15×) | ROC-AUC = 0.9226 | MCC = 0.3056 | Brier = 0.0192
```

**Feature Importance (Gain — sudah diverifikasi pada Bab 6.2):**  
Faktor dominan adalah jarak dan invers jarak ke kebun sawit baru (`dist_to_recent_palm_km`, `inv_dist_recent_palm`), jarak ke sawit eksisting (`dist_to_palm_km`, `inv_dist_palm`), tren tahun (`fire_year`), sejarah kebakaran berulang (`fire_prev_3yr_1km`, `fire_freq_past`), dan ekspansi aktif sekitar (`recent_share_3km/5km`). Plot tersimpan di `../reports/xgboost_cv/feature_importance_val.png`.

#### 7.2.3 Model 3 — Deep Learning (`TabularResMLP 4-Layer + Focal + Platt Scaling`, OOF `thr = 0.1912`)

**Metrik (Held-Out Test Set — `62.394` sel):**
```text
[Varian Utama: Deep Learning ResMLP 5-Fold Spatial Bag + Platt]
- Accuracy          : 0.9632
- Precision         : 0.2831
- Recall            : 0.4041
- F1-Score          : 0.3329
- PR-AUC (Lift)     : 0.2738 (12.05× di atas acak 0.0227)
- ROC-AUC           : 0.9258  (TERTINGGI di antara seluruh model!)
- Balanced Accuracy : 0.6901
- MCC               : 0.3199
- Brier Score       : 0.0190
- Confusion Matrix  : TN = 59.525 | FP = 1.451 | FN = 845 | TP = 573

[Pembanding: Deep Learning ResMLP Single (dl_best_single.pt)]
- Accuracy = 0.9638 | Precision = 0.2885 | Recall = 0.4034 | F1 = 0.3364 (F1 TERTINGGI!)
- PR-AUC = 0.2634 (Lift 11.59×) | ROC-AUC = 0.9232 | MCC = 0.3230 | Brier = 0.0190
```

**Confusion Matrix Ketiga Model (Held-Out Test Set):**

![Confusion Matrix 3 Model pada Held-Out Test Set](../reports/final_eval/confusion_matrix_3models_test.png)

**Training History:**  
Sudah ditampilkan lengkap pada Bab 6.3.6 (`../reports/deep_learning/dl_training_monitoring_dashboard.png` dan `../reports/deep_learning/dl_before_after_learning_curves.png`).

**Permutation Feature Importance (Top 15 Deep Learning):**

![Top 15 Permutation Feature Importance Deep Learning](../reports/deep_learning/dl_permutation_importance_val.png)

**Test Set Predictions — 5 Contoh Prediksi Benar (TP & TN) dan 5 Contoh Prediksi Salah (FP & FN) Model Deep Learning (`ResMLP 5-Fold Bag`, `thr = 0.1912`):**

| No | Provinsi | Tahun / Bulan | Koordinat (`Lat, Lon`) | Jarak Sawit (`km`) | Label Aktual | Probabilitas DL | Prediksi | Status | Interpretasi Kasus |
|---:|---|---:|---|---:|---:|---:|---:|---|---|
| 1 | Central Kalimantan | `2012 / 6` | `-2.0898, 112.0666` | `0.00` | `1` | `0.8603` | `1` | **TP (Benar)** | Tepat berbatasan langsung dengan kebun sawit eksisting di puncak ekspansi 2012. |
| 2 | Riau | `2012 / 4` | `-0.1737, 101.6009` | `0.00` | `1` | `0.8320` | `1` | **TP (Benar)** | Zona *frontier* aktif Riau tepat di tepi koridor sawit eksisting. |
| 3 | Riau | `2012 / 8` | `-0.1555, 101.7854` | `0.00` | `1` | `0.8244` | `1` | **TP (Benar)** | Kemarau puncak (Agustus 2012) tepat di batas perkebunan sawit. |
| 4 | West Kalimantan | `2015 / 7` | `-0.4142, 110.9671` | `11.95` | `0` | `0.0000` | `0` | **TN (Benar)** | Sangat jauh (`11,95 km`) dari perkebunan sawit eksisting. |
| 5 | Riau | `2014 / 3` | `0.8537, 103.1397` | `10.56` | `0` | `0.0000` | `0` | **TN (Benar)** | Terisolasi (`10,56 km`) dari klaster sawit sehingga risiko nyaris nol. |
| 6 | Riau | `2012 / 5` | `-0.0611, 101.6687` | `0.00` | `0` | `0.8464` | `1` | **FP (Salah)** | Profil biofisik identik dengan TP (`0 km` dari sawit di 2012), namun tidak jadi ditanami sawit (kemungkinan status lahan/restorasi/komoditas lain). |
| 7 | Riau | `2012 / 6` | `-0.7600, 101.9878` | `0.00` | `0` | `0.8227` | `1` | **FP (Salah)** | Berbatasan langsung dengan sawit, berisiko sangat tinggi secara ekologis meski tidak terkonversi dalam 3 tahun. |
| 8 | Central Kalimantan | `2012 / 9` | `-2.1055, 112.0649` | `0.12` | `0` | `0.7567` | `1` | **FP (Salah)** | Hanya `120 m` dari sawit eksisting — contoh kasus *high-risk near-miss* yang tetap layak diawasi. |
| 9 | Central Kalimantan | `2016 / 9` | `-1.3952, 114.9200` | `3.39` | `1` | `0.0000` | `0` | **FN (Salah)** | Pembukaan perkebunan lompatan baru (*leapfrog expansion*) sejauh `3,39 km` dari sawit lama di tahun pasca-moratorium 2016. |
| 10 | West Kalimantan | `2018 / 9` | `-1.1137, 110.2418` | `0.36` | `1` | `0.0000` | `0` | **FN (Salah)** | Dekat sawit (`0,36 km`), tetapi fitur `fire_year = 2018` (yang prevalensi latihnya sangat langka `0,12%`) menekan probabilitas terlalu rendah. |

### 7.3 Perbandingan Ketiga Model

**Tabel A — Perbandingan 3 Model pada Validation Set (Terverifikasi dari Google Colab — `53.634` sel, `145` blok spasial):**

| Model (Sesudah Tuning) | Thr OOF | Accuracy | Precision | Recall | F1-Score | PR-AUC | Lift | ROC-AUC | MCC | Brier | Training Time | Inference Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Model 1 — Baseline (LR Tuned, `C=0.05`)** | `0.1550` | `0.9643` | `0.2663` | `0.3961` | `0.3185` | `0.2566` | `12.17×` | `0.9208` | `0.3072` | `0.0177` | `5.70 s` (CPU) | `0.027 s` |
| **Model 2 — Advanced (XGBoost Tuned Single + Calib)** | `0.1477` | `0.9675` | `0.3035` | **`0.4173`** | **`0.3515`** | `0.2888` | `13.69×` | `0.9360` | **`0.3397`** | **`0.0172`** | `8.68 s` (GPU) | `0.108 s` |
| **Model 2 — Advanced (XGBoost 5-Fold Spatial Bag)** | `0.1477` | **`0.9692`** | **`0.3157`** | `0.3961` | `0.3514` | **`0.2949`** | **`13.98×`** | **`0.9365`** | `0.3381` | **`0.0172`** | `40.35 s` (GPU) | `0.479 s` |
| **Model 3 — Deep Learning (ResMLP Single + Platt)** | `0.1912` | `0.9687` | `0.3069` | `0.3837` | `0.3411` | `0.2838` | `13.46×` | `0.9317` | `0.3274` | `0.0173` | `127.85 s` (GPU) | **`0.019 s`** |
| **Model 3 — Deep Learning (ResMLP 5-Fold Spatial Bag)** | `0.1912` | `0.9678` | `0.3030` | `0.4067` | `0.3473` | `0.2841` | `13.47×` | `0.9334` | `0.3349` | `0.0173` | `552.22 s` (GPU) | `0.138 s` |

**Tabel B — Perbandingan Final 3 Model pada Held-Out Test Set (`62.394` sel, `148` blok spasial baru — Minggu 6):**

| Model (Sesudah Tuning) | Thr OOF | Accuracy | Precision | Recall | F1-Score | PR-AUC | Lift | ROC-AUC | Bal. Acc | MCC | Brier | Training Time | Inference Time (Test CPU) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Model 1 — Baseline (LR Tuned, `C=0.05`)** | `0.1550` | `0.9628` | `0.2826` | **`0.4147`** | `0.3361` | **`0.2841`** | **`12.50×`** | `0.9191` | **`0.6951`** | **`0.3239`** | **`0.0187`** | **`5.70 s`** (CPU) | **`0.0766 s`** |
| **Model 2a — Advanced (XGBoost Tuned Single)** | `0.1477` | `0.9631` | `0.2753` | `0.3815` | `0.3198` | `0.2533` | `11.15×` | `0.9226` | `0.6791` | `0.3056` | `0.0192` | `8.68 s` (GPU) | `0.8140 s` |
| **Model 2b — Advanced (XGBoost 5-Fold Spatial Bag)** | `0.1477` | **`0.9641`** | `0.2804` | `0.3695` | `0.3188` | `0.2578` | `11.34×` | `0.9248` | `0.6737` | `0.3038` | `0.0191` | `40.35 s` (GPU) | `5.1737 s` |
| **Model 3a — Deep Learning (ResMLP Single + Platt)** | `0.1912` | `0.9638` | **`0.2885`** | `0.4034` | **`0.3364`** | `0.2634` | `11.59×` | `0.9232` | `0.6901` | `0.3230` | `0.0190` | `127.85 s` (GPU) | `0.5730 s` |
| **Model 3b — Deep Learning (ResMLP 5-Fold Spatial Bag)** | `0.1912` | `0.9632` | `0.2831` | `0.4041` | `0.3329` | `0.2738` | `12.05×` | **`0.9258`** | `0.6901` | `0.3199` | `0.0190` | `552.22 s` (GPU) | `2.6216 s` |

*(Catatan waktu komputasi: waktu latih dicatat dari eksekusi utama Bab 6 di Google Colab T4 GPU — khusus rekonstruksi ulang XGBoost 5-Fold pada runtime CPU notebook 05 memerlukan `409,18 s` dengan metrik identik; seluruh waktu inferensi Test Set dicatat pada runtime CPU Colab untuk `62.394` sel.)*

**Visualisasi Perbandingan Final Ketiga Model (Held-Out Test Set):**

![Evaluasi Final & Perbandingan 3 Model pada Held-Out Test Set](../reports/final_eval/comparison_3models_test.png)

**Tabel Operating Points pada Held-Out Test Set (Skenario Kebijakan Target Recall, Threshold dari OOF):**

| Model | Target Recall | Threshold OOF | Precision Test | Recall Test | Sel Ditandai | Flagged (%) |
|---|---:|---:|---:|---:|---:|---:|
| **Baseline (LR Tuned)** | `0.50` / `0.70` / `0.80` | `0.0986` / `0.0472` / `0.0285` | `0.2165` / `0.1436` / `0.1091` | `0.5430` / `0.7433` / `0.8350` | `3.557` / `7.341` / `10.853` | `5,70%` / `11,77%` / `17,39%` |
| **Advanced (XGBoost 5-Fold Bag)** | `0.50` / `0.70` / `0.80` | `0.0906` / `0.0383` / `0.0215` | `0.2230` / `0.1641` / **`0.1314`** | `0.4929` / `0.6939` / `0.8110` | `3.134` / `5.998` / **`8.754`** | `5,02%` / `9,61%` / **`14,03%`** |
| **Deep Learning (ResMLP 5-Fold Bag)** | `0.50` / `0.70` / `0.80` | `0.1244` / `0.0536` / `0.0279` | **`0.2364`** / **`0.1643`** / `0.1293` | `0.5254` / `0.7031` / **`0.8216`** | `3.151` / `6.069` / `9.008` | `5,05%` / `9,73%` / `14,44%` |

*(Pada skenario operasional menangkap **>80% konversi lahan** di Test Set, **Deep Learning ResMLP 5-Fold Bag** menangkap **`82,16%`** kasus hanya dengan mengawasi **`14,44%`** area [`9.008` sel] — jauh lebih hemat **`1.845` sel** dibanding Baseline LR [`17,39%` area] dan lebih tinggi Recall-nya dibanding XGBoost [`81,10%`], sekaligus mencetak **Precision tertinggi** di skenario Target Recall `0.50` [`0.2364`] dan `0.70` [`0.1643`].)*

**Tabel Generalization Gap (`Validation Set` vs `Held-Out Test Set`):**

| Model | Val PR-AUC | Test PR-AUC | Gap PR-AUC (`Val-Test`) | Val ROC-AUC | Test ROC-AUC | Gap ROC-AUC (`Val-Test`) | Val F1 | Test F1 | Gap F1 (`Val-Test`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (LR Tuned)** | `0.2566` | **`0.2841`** | **`-0.0275`** | `0.9208` | `0.9191` | **`+0.0017`** | `0.3185` | `0.3361` | **`-0.0176`** |
| **Advanced (XGBoost Single)** | `0.2888` | `0.2533` | `+0.0354` | `0.9360` | `0.9226` | `+0.0134` | `0.3515` | `0.3198` | `+0.0316` |
| **Advanced (XGBoost 5-Fold Bag)** | `0.2949` | `0.2578` | `+0.0371` | `0.9365` | `0.9248` | `+0.0117` | `0.3514` | `0.3188` | `+0.0325` |
| **Deep Learning (ResMLP Single)** | `0.2838` | `0.2634` | `+0.0204` | `0.9317` | `0.9232` | `+0.0085` | `0.3411` | **`0.3364`** | `+0.0047` |
| **Deep Learning (ResMLP 5-Fold Bag)** | `0.2841` | `0.2738` | **`+0.0104`** | `0.9334` | **`0.9258`** | **`+0.0076`** | `0.3473` | `0.3329` | `+0.0144` |

### 7.4 Analisis Hasil

1. **Model Terbaik (Berdasarkan Evaluasi Menyeluruh pada Held-Out Test Set):**  
   **Model 3 — Deep Learning (`TabularResMLP 4-Layer + Focal Loss + Platt Scaling + 5-Fold Spatial Bag`)** terpilih sebagai **model terbaik secara keseluruhan untuk sistem pendukung keputusan SDG 15**, karena:
   - Meraih **ROC-AUC tertinggi (`0.9258`)** pada Test Set (unggul di 3 dari 4 provinsi: Central Kalimantan `0.9517`, West Kalimantan `0.9363`, Riau `0.8758`),
   - Mengungguli **XGBoost di SELURUH metrik utama Test Set** (`PR-AUC 0.2738 vs 0.2578`, `ROC-AUC 0.9258 vs 0.9248`, `F1 0.3329 vs 0.3188`, `MCC 0.3199 vs 0.3038`, `Brier 0.0190 vs 0.0191`) serta mencatat **F1-Score tertinggi pada model tunggal (`0.3364`)**,
   - Memiliki ***Generalization Gap* Val→Test paling stabil di antara model non-linear** (`Gap PR-AUC` hanya `+0.0104` dan `Gap ROC-AUC` hanya `+0.0076`), dan
   - Memberikan **efisiensi operasional lapangan yang sangat unggul** (menangkap **`82,16%`** konversi hanya dengan mengawasi **`14,44%`** area terbakar; Precision tertinggi pada Target Recall 50% & 70%).  
   Di sisi lain, **Model 1 — Baseline (`Logistic Regression Tuned`)** juga patut diapresiasi karena mencatat **PR-AUC agregat tertinggi (`0.2841`)** dan **Brier Score terbaik (`0.0187`)** — menjadikannya alternatif sangat ringan apabila keterbatasan komputasi menjadi prioritas utama, meski membutuhkan area pengawasan lebih luas (`17,39%` vs `14,44%`) untuk mencapai Recall >80%.

2. **Perbandingan dengan Baseline:**  
   Pada Validation Set, baik XGBoost (`+0.0383` PR-AUC) maupun Deep Learning (`+0.0275` PR-AUC) mengungguli Baseline LR secara signifikan. Namun ketika diuji pada **148 blok spasial Test Set yang benar-benar baru**, terjadi temuan ilmiah menarik: *Baseline LR* justru melompat ke `PR-AUC 0.2841` (didorong performa tinggi di blok Kalimantan Tengah `0.4130`), sementara **Deep Learning ResMLP** tetap mengungguli Baseline pada **ROC-AUC (`0.9258 vs 0.9191`)**, **F1 model tunggal (`0.3364 vs 0.3361`)**, **efisiensi area pengawasan Target Recall 80% (`14,44% vs 17,39%`)**, serta PR-AUC pada **West Kalimantan (`0.2641 vs 0.2262`)** dan **South Sumatra (`0.2000 vs 0.1905`)**.

3. **Trade-off (Performa vs Kompleksitas vs Waktu):**  
   - *Logistic Regression:* Paling cepat (`5,70 s` latih, `0,077 s` inferensi CPU), interpretabilitas penuh, varians spasial paling rendah, namun efisiensi pengawasan di rezim Recall tinggi lebih boros (`17,39%` area).
   - *XGBoost GPU:* Cepat dilatih di GPU (`8,68 s` single / `40,35 s` 5-fold), tetapi rentan terhadap *spatial distribution shift* (`Gap PR-AUC +0.0371`) dan inferensi 5-fold di CPU relatif lambat (`5,17 s`).
   - *Deep Learning (`TabularResMLP`):* Waktu latih paling lama (`127,85 s` single / `552,22 s` 5-fold di GPU T4), tetapi **generalisasi lintas blok spasial sangat tangguh (`Gap +0.0104`)**, konsisten kuat di seluruh 4 provinsi, dan inferensi model tunggal sangat cepat (`0,019 s` GPU / `0,573 s` CPU).

4. **Error Analysis (Slice per Provinsi pada Held-Out Test Set & Kasus Prediksi Salah):**

| Provinsi (Test Set) | N Sel | Positif | LR Tuned (`PR / ROC / F1`) | XGBoost 5-Fold (`PR / ROC / F1`) | Deep Learning 5-Fold (`PR / ROC / F1`) |
|---|---:|---:|---|---|---|
| **Central Kalimantan** | `18.052` | `281` | **`0.4130`** / `0.9397` / **`0.4180`** | `0.2559` / `0.9508` / `0.3017` | `0.3490` / **`0.9517`** / `0.3739` |
| **Riau** | `11.884` | `578` | `0.2874` / `0.8665` / **`0.3472`** | **`0.2931`** / `0.8733` / `0.3402` | `0.2856` / **`0.8758`** / `0.3397` |
| **West Kalimantan** | `20.870` | `379` | `0.2262` / `0.9310` / `0.2901` | `0.2628` / `0.9330` / **`0.3210`** | **`0.2641`** / **`0.9363`** / `0.3149` |
| **South Sumatra** | `11.588` | `180` | `0.1905` / `0.8933` / `0.2578` | `0.1888` / **`0.9027`** / `0.2125` | **`0.2000`** / `0.8965` / **`0.2754`** |

   - **Mengapa performa XGBoost turun pada Test Set?** Terlihat jelas pada tabel slice di atas: di blok Test **Central Kalimantan** (`18.052` sel), XGBoost jatuh ke `PR-AUC = 0.2559` (`Recall = 27,76%`), sedangkan Deep Learning bertahan kuat di `0.3490` dan LR di `0.4130`. Di **South Sumatra** (ekosistem gambut/rawa lebak & HTI), **Deep Learning** justru menjadi model terbaik (`PR-AUC = 0.2000`, `F1 = 0.2754`, `Recall = 25,56%` vs XGBoost hanya `16,11%`).
   - **Pola Kasus Salah (*FP* & *FN*):** *False Positive* umumnya adalah lahan terbakar tahun 2012 yang berjarak `0,00–0,12 km` dari sawit eksisting (*high-risk near-miss* yang tidak jadi dikonversi karena faktor non-biofisik seperti status hukum/kepemilikan atau penanaman komoditas lain). *False Negative* umumnya berasal dari dua pola sulit: (a) *leapfrog expansion* jauh dari sawit lama (`> 3 km`), dan (b) kasus konversi langka di tahun `2016–2018` yang probabilitasnya tertekan kuat oleh fitur `fire_year`.

5. **Overfitting/Underfitting & Generalization Gap:**  
   - **Logistic Regression:** Tidak mengalami overfitting sama sekali (`Val PR 0.2566 → Test PR 0.2841`, `Gap ROC +0.0017`).
   - **XGBoost:** Menunjukkan indikasi *spatial overfitting* moderat pada pohon kedalaman `max_depth = 8` (`Train PR 0.5830 → Val 0.2949 → Test 0.2578`, gap Val→Test `+0.0371`).
   - **Deep Learning (`ResMLP`):** Setelah paket regularisasi lengkap (`Dropout + Noise + AdamW + Focal + Early Stopping` Epoch 6), menunjukkan **keseimbangan bias-varians paling sehat di antara model non-linear** (`Train PR 0.3091 → Val 0.2841 → Test 0.2738`, gap Val→Test hanya `+0.0104`!).

6. **Kesesuaian Inductive Bias:**  
   Evaluasi Test Set memberi pelajaran mendalam tentang *inductive bias* pada data geospasial dengan *spatial block split*:
   - Partisi ortogonal mendalam pada *GBDT* (`XGBoost max_depth=8`) unggul saat distribusi spasial serupa (Validation), tetapi lebih sensitif terhadap pergeseran distribusi blok geografis baru (*spatial shift* di Kalimantan Tengah).
   - Sebaliknya, **batas keputusan kontinu yang halus (*smooth continuous decision boundaries*) pada `TabularResMLP` + regularisasi ketat** maupun **kombinasi linear + fitur non-linear rekayasa (`inv_dist_palm`, `inv_dist_recent_palm`) pada `Logistic Regression`** jauh lebih tahan terhadap pergeseran geografis, sehingga menghasilkan generalisasi Test Set yang paling stabil.

### 7.5 Umpan Balik Lifecycle (Iterasi L → M → O)

Berikut tiga iterasi perbaikan nyata yang diterapkan selama proyek berdasarkan temuan evaluasi:

| Temuan dari Evaluasi [P] | Tahap yang Diperbaiki | Tindakan Perbaikan | Dampak pada Metrik |
|---|---|---|---|
| Deteksi satelit VIIRS duplikat tinggi (`59,09%`), kode sawit pra-1990 (`YoP=1989`) sempat tak terhitung, dan `dist_to_road_km` (track kebun pasca-2018) berpotensi bocor | **[L]** Learning Problem & Data Preparation | Agregasi *burn-cell* 500 m × 500 m (`0` duplikat), perbaikan dekode `YoP=1989` + eksklusi `76.142` sel pra-sawit, jeda `GAP=1`, ganti ke `dist_to_major_road_km`, dan **Spatial Block Split 22 km** (`0` overlap blok) | Dataset bersih (`438.037` sel, `0%` missing, `74` fitur kausal); evaluasi spasial jujur & terverifikasi bebas *leakage* (uji ablasi tanpa `fire_year` tetap `CV PR-AUC = 0.2751`). |
| *Accuracy Paradox* pada `thr = 0.5` (`LR Recall 8,8% / F1 0.1521`; `XGB Recall 7,4% / F1 0.1301`) serta distorsi kalibrasi parah saat `spw = 48.3` (`Brier 0.0868–0.1352`) | **[O]** Optimization | Tuning regularisasi (`C=0.05` pada LR; `spw=5.0`, `min_child_weight=80`, `gamma=5.0` pada XGB), koreksi kalibrasi ***prior log-odds***, dan pemilihan ***threshold* OOF** (`0.1550` / `0.1477`) | **LR Val F1** melonjak `2,1×` (`0.1521 → 0.3185`, Test `0.3361`); **XGB Val F1** melonjak `2,7×` (`0.1301 → 0.3514`, Test `0.3188`); **Brier Score** seluruh model stabil di `0.017–0.019`. |
| Model Deep Learning awal (`MLP 128-64-32` tanpa regularisasi/ES) mengalami *spatial overfitting* sangat tajam (`Train PR-AUC 0.6583` vs `Val 0.1969`, gap `+0.4614`) dan `F1 = 0.1987` | **[M + O]** Model Design & Optimization | Desain **Tabular ResNet-MLP 4-Layer** (`PreActResBlock + SiLU`) dengan `BatchNorm`, `Dropout(0.35)`, `GaussianNoise(0.05)`, `AdamW(3e-3)`, `Binary Focal Loss + Platt Scaling`, `CosineAnnealingLR`, `EarlyStopping`, & **5-Fold Spatial Bag** | **Overfit Gap** anjlok dari `+0.4614` menjadi **`+0.0253`** (`-0.4361`); **Val PR-AUC** naik `+0.0872` (`0.1969 → 0.2841`); saat diuji di **Test Set**, model ini meraih **ROC-AUC tertinggi (`0.9258`)**, **PR-AUC non-linear tertinggi (`0.2738`)**, dan **F1 tertinggi pada model tunggal (`0.3364`)** dengan gap Val→Test hanya `+0.0104`. |

---

## 8. CONCLUSION

### 8.1 Kesimpulan Utama

- **Model Terbaik:**  
  Berdasarkan evaluasi akhir pada **Held-Out Test Set (`62.394` sel, `148` blok geografis baru)**, **Model 3 — Deep Learning (`TabularResMLP 4-Layer + Binary Focal Loss + Platt Scaling + 5-Fold Spatial Bag`)** dipilih sebagai **model terbaik secara keseluruhan** (`Test ROC-AUC = 0.9258` tertinggi, `Test PR-AUC = 0.2738` / `Lift 12,05×`, `Test F1 = 0.3329` [Single `0.3364` tertinggi], `Brier = 0.0190`, gap Val→Test sangat kecil `+0.0104`, serta unggul di skenario pengawasan lapangan dengan menangkap **`82,16%`** konversi hanya pada **`14,44%`** area terbakar). Sebagai alternatif berbiaya komputasi sangat rendah (*ultra-lightweight*), **Model 1 — Baseline Logistic Regression Tuned** (`Test PR-AUC = 0.2841`, `Test F1 = 0.3361`, `Brier = 0.0187`, waktu latih `5,70 s`) membuktikan efektivitas luar biasa dari *feature engineering* domain yang dilakukan.
- **Alasan Keunggulan:**  
  Kombinasi *Pre-Activation Residual Connection*, aktivasi halus `SiLU`, *Binary Focal Loss + Platt Scaling*, *Input Gaussian Noise*, `AdamW`, *Early Stopping* berbasis `Val PR-AUC`, dan *5-Fold Spatial-CV Bagging* menghasilkan permukaan probabilitas non-linear yang halus, terkalibrasi, dan jauh lebih tahan terhadap *spatial distribution shift* dibandingkan pohon keputusan dalam (`XGBoost max_depth = 8`), sekaligus lebih hemat cakupan area patroli dibandingkan model linear pada rezim Recall tinggi (`>80%`).
- **Pencapaian Goals (Bab 3.3):**
  1. **Pipeline Spasio-Temporal Anti-Leakage:** **Tercapai 100%** (`438.037` sel bersih, `0%` missing, `0` duplikat, `74` fitur kausal, `0` blok spasial tumpang tindih antara Train/Val/Test).
  2. **Performa pada Data Timpang:** **ROC-AUC ≥ 0.80 terlampaui jauh** pada seluruh 3 model di Test Set (`0.9191 – 0.9258`). Dengan prevalensi konversi murni aktual `2,27%` di Test Set (jauh lebih langka dari asumsi awal proposal `18–20%`), capaian **PR-AUC `0.2738–0.2841` (`Lift 12,05×–12,50×` di atas acak)** dan **Brier Score `0.0187–0.0190`** membuktikan performa prediktif yang kuat, terkalibrasi, dan jujur secara spasial.
  3. **Evaluasi 3 Pendekatan Model:** **Tercapai 100%** (*Logistic Regression*, *XGBoost*, dan *Tabular ResNet-MLP* 30 epoch telah dibandingkan adil pada split, kalibrasi, dan metrik evaluasi yang sama).
  4. **Dukungan SDG 15 (Target 15.1 & 15.2):** **Tercapai** — fitur pendorong utama teridentifikasi konsisten lintas model dan sistem mampu menangkap **`82,16%`** lahan rawan konversi di wilayah geografis baru hanya dengan mengawasi **`14,44%`** area bekas terbakar.

### 8.2 Key Insights

**Insight dari Data:**
- **Efek *Active Expansion Frontier*:** Kedekatan ke sawit yang baru ditanam dalam 3 tahun terakhir (`dist_to_recent_palm_km`, `inv_dist_recent_palm`, AUC tunggal `0.8517`) dan sawit eksisting (`median 0,36 km` untuk `Y=1` vs `2,01 km` untuk `Y=0`) adalah pendorong paling menentukan.
- **Ambang Batas Non-Linear Tajam:** Risiko alih fungsi melonjak tajam pada jarak `< 0,5 km` dari kebun sawit eksisting dan di kawasan dengan fraksi ekspansi aktif `> 10%` dalam radius 3 km, serta menurun drastis di dalam kawasan lindung (`in_protected_area`).
- **Dinamika Regional & Moratorium:** Pola ekspansi berbeda kuat antar-provinsi (Riau & Kalimantan Tengah memiliki laju konversi/PR-AUC lebih tinggi dibanding Sumatera Selatan yang didominasi gambut/HTI), dan laju konversi turun tajam dari `5,87%` (2012) menjadi `0,12%` (2018) pasca-moratorium 2015.

**Insight dari Modeling:**
- **Evaluasi Spatial Holdout Membongkar *Spatial Shift*:** Model dengan skor Validation tertinggi (`XGBoost max_depth=8`, `Val PR 0.2949`) tidak otomatis paling tangguh pada blok geografis Test baru (`Test PR 0.2578`). Regularisasi kuat pada **Tabular ResNet-MLP** (`Gap +0.0104`) dan **feature engineering + L2 pada Logistic Regression** justru menang pada generalisasi lintas wilayah!
- **Kalibrasi & Threshold OOF Krusial pada Data Timpang Ekstrem:** Mengandalkan threshold default `0.5` memicu *accuracy paradox*, sedangkan bobot ekstrem `~48×` mentah merusak kalibrasi (*Brier* naik 5×). Kombinasi *Focal Loss / bobot moderat* + kalibrasi (*Platt / Prior Log-Odds*) + *threshold* OOF menaikkan F1 `1,75×–2,7×` tanpa *leakage*.

### 8.3 Ringkasan per Tahap Lifecycle

| Tahap | Keputusan Kunci | Pelajaran |
|---|---|---|
| **L** – Learning Problem | Unit *burn-cell* 500 m × 500 m, eksklusi pra-sawit (`YoP <= t`), jeda `GAP=1`, hanya jalan utama OSM, dan **Spatial Block Split ~22 km** | Integritas label dan pemisahan blok spasial jauh lebih penting daripada mengejar angka F1 semu akibat *spatial/target leakage*. |
| **M** – Model Design | Membandingkan 3 *inductive bias*: Linear (`Logistic Regression`), GBDT (`XGBoost`), dan Deep Tabular (`MLP` → `TabularResMLP 4-Layer`) | Fitur rekayasa domain (`inv_dist`, interaksi) membuat model linear sangat kompetitif, sementara *Tabular ResNet-MLP* memadukan kapasitas non-linear tinggi dengan kelancaran batas keputusan. |
| **O** – Optimization | 5-Fold Spatial Block CV, *Randomized Search*, `AdamW + Focal Loss + Dropout + Input Noise + CosineLR + Early Stopping`, kalibrasi probabilitas, & *threshold* OOF | Optimasi regularisasi + *Early Stopping* memangkas overfitting Deep Learning sebesar `-0.4361` dan menjaga seluruh model terkalibrasi (`Brier ~0.019` di Test Set). |
| **P** – Predict & Evaluate | Evaluasi tunggal pada Held-Out Test Set (`148` blok baru) berbasis PR-AUC, Lift, ROC-AUC, F1, MCC, Brier, Operating Points, Slice Provinsi, dan contoh TP/TN/FP/FN | Evaluasi blok spasial jujur menunjukkan keunggulan ketahanan generalisasi **Deep Learning ResNet-MLP** (`ROC-AUC 0.9258`, menangkap `82,16%` konversi pada `14,44%` area). |

### 8.4 Kontribusi Proyek

- **Manfaat Praktis:** Menghasilkan *early-warning decision support system* yang memberi skor probabilitas risiko alih fungsi lahan terkalibrasi segera setelah kebakaran padam, sehingga patroli pencegahan dan prioritas restorasi lahan gambut dapat difokuskan pada **`~14,4%`** area paling rawan untuk mengamankan **`~82,2%`** potensi konversi sawit ilegal (penghematan ~85% sumber daya pengawasan).
- **Kontribusi terhadap SDGs:** Berkontribusi **tidak langsung namun terukur** terhadap **SDG 15 (Target 15.1 & 15.2)** dengan membantu melindungi tutupan hutan dan lahan gambut pasca-karhutla dari konversi permanen. Keterbatasannya, output model bersifat probabilistik (bukan bukti hukum) sehingga tetap membutuhkan verifikasi lapangan dan kebijakan restorasi partisipatif.
- **Pembelajaran yang Didapat:** Pemahaman end-to-end membangun pipeline geospasial anti-leakage skala besar (`6,13 juta` titik panas mentah → `438 ribu` sel), penanganan data ekstrem timpang (`1 : 47`), pengendalian *spatial overfitting* pada *XGBoost* dan *PyTorch Deep Learning*, serta pentingnya pengujian jujur pada blok geografis baru.

---

## 9. FUTURE WORK (Opsional)

Saran pengembangan untuk proyek selanjutnya:

**Data:**
- [x] Mengumpulkan lebih banyak data *(memperpanjang peta tahun tanam sawit pasca-2021 untuk mengatasi efek right-censoring 2017–2018)*
- [x] Menambah variasi data *(menambahkan peta kedalaman gambut, konsesi HTI/akasia untuk membedakan konversi non-sawit di Sumatera Selatan, serta tutupan hutan primer)*
- [x] Feature engineering lebih lanjut *(fitur indeks kekeringan spektral NBR/NDVI pasca-kebakaran dari Sentinel-2)*

**Model:**
- [ ] Mencoba arsitektur DL yang lebih kompleks *(mis. FT-Transformer / TabNet / Spatio-Temporal Graph Neural Network)*
- [x] Hyperparameter tuning lebih ekstensif *(termasuk adaptive threshold per provinsi untuk meningkatkan Recall Sumatera Selatan)*
- [x] Ensemble methods *(stacking/blending probabilitas terkalibrasi XGBoost + Tabular ResNet-MLP)*
- [ ] Transfer learning dengan model yang lebih besar

**Deployment:**
- [x] Membuat API (Flask/FastAPI) *(memuat `prepared_splits.joblib` + model terbaik `.json`/`.pt`)*
- [x] Membuat web application (Streamlit/Gradio) *(dashboard peta interaktif risiko konversi lahan pasca-karhutla)*
- [ ] Containerization dengan Docker
- [ ] Deploy ke cloud (Heroku, GCP, AWS)

**Optimization:**
- [ ] Model compression (pruning, quantization)
- [ ] Improving inference speed
- [ ] Reducing model size

---

## 10. REPRODUCIBILITY (WAJIB)

### 10.1 GitHub Repository

**Link Repository:** [https://github.com/fathursn21/UAS-Data-Science](https://github.com/fathursn21/UAS-Data-Science)

**Repository berisi:**
- ✅ Notebook Jupyter/Colab dengan hasil running (`notebooks/`)
- ✅ Script Python integrasi & persiapan data (`src/` / `kode/`)
- ✅ `requirements.txt`
- ✅ `README.md` yang informatif
- ✅ Folder structure yang terorganisir mengikuti lifecycle L-M-O-P
- ✅ `.gitignore` (dataset mentah/besar >50 MB tidak diunggah ke GitHub)

**Struktur folder proyek (mengikuti lifecycle L-M-O-P):**
```text
UAS-Data-Science/
├── docs/
│   ├── Laporan_Proyek_ML_LMOP.md
│   ├── 09_LAMPIRAN_B.md
│   └── 09_minggu9.md
├── notebooks/
│   ├── 01_learning_problem_eda.ipynb          # [L] Audit data & EDA 4 visualisasi
│   ├── 02_data_preparation.ipynb              # [L] Spatial Block Split 22 km & 74 fitur
│   ├── 03_model_design_baseline_ml.ipynb      # [M+O] Model 1: Logistic Regression
│   ├── 03_model_design_advanced_ml.ipynb      # [M+O] Model 2: XGBoost Classifier (GPU)
│   ├── 04_deep_learning.ipynb                 # [M+O] Model 3: Deep Learning (PyTorch GPU)
│   └── 05_evaluation_comparison.ipynb         # [P] Evaluasi Final Test Set & Komparasi 3 Model
├── reports/
│   ├── figures/                               # Plot EDA (4 gambar)
│   ├── logreg/                                # CSV & plot evaluasi Model 1 (Validation)
│   ├── xgboost_cv/                            # JSON, CSV & plot evaluasi Model 2 (Validation)
│   ├── deep_learning/                         # JSON, CSV, history & plot Model 3 (Validation)
│   └── final_eval/                            # Hasil evaluasi akhir Test Set (Minggu 6)
├── requirements.txt
├── .gitignore
└── README.md
```

### 10.2 Environment & Dependencies

**Platform Eksekusi:** Google Colab (NVIDIA Tesla T4 GPU 15 GB VRAM saat training Bab 6; CPU runtime saat evaluasi akhir `05_evaluation_comparison.ipynb` — tercatat otomatis di `reports/final_eval/environment_versions.json`)  
**Python Version:** `3.13.18` (Google Colab)

**Main Libraries & Versions (Tercatat Aktual dari Google Colab):**
```text
numpy==2.4.6
pandas==2.2.3
scipy==1.16.3
scikit-learn==1.6.1
joblib==1.6.0
matplotlib==3.10.0
seaborn==0.13.2
xgboost==3.4.1
torch==2.14.1
```

### 10.3 Reproducibility Checklist
- [x] Random seed ditetapkan (`SEED = 42`) di `random`, `numpy`, `scikit-learn`, `xgboost`, dan `torch` (termasuk `cudnn.deterministic = True`)
- [x] Notebook dapat dijalankan ulang dari awal sampai akhir (Google Colab & lokal)
- [x] Test set (`test.parquet`, `148` blok spasial) tidak dipakai saat training maupun tuning (terkunci di balik `RUN_FINAL_TEST_MINGGU6 = False` hingga Minggu 6)
- [x] Daftar dependensi (`requirements.txt`) dan versi environment tercatat

---

## 11. TIMELINE PENGERJAAN (6 MINGGU)

Pengerjaan mengikuti urutan lifecycle L → M → O → P dengan satu iterasi perbaikan. Rincian tugas per minggu ada di file panduan terpisah: **Panduan_Tahapan_6_Minggu.md**.

| Minggu | Fokus Lifecycle | Aktivitas | Deliverable / Checkpoint |
|--------|-----------------|-----------|--------------------------|
| **1** | **L** – Learning Problem | Mahasiswa mengajukan ide sendiri selaras dengan satu SDG, pilih dataset, studi literatur, rumuskan problem statement, target, objective, data (Bab 1–3) | Formulir ide + proposal singkat 1–2 halaman; ide & dataset disetujui dosen. **Checkpoint 1** |
| **2** | **L** – Data | Data understanding, EDA (opsional), cleaning, transformasi, splitting (Bab 4–5) | Notebook data preparation + repo GitHub dibuat |
| **3** | **M** – Model Design | Rancang & latih Model 1 (baseline) dan Model 2 (advanced); jelaskan hypothesis space & inductive bias (Bab 6.1–6.2) | Hasil baseline & advanced pada validation set. **Checkpoint 2** |
| **4** | **M → O** | Tuning Model 2; desain arsitektur Model 3 (deep learning) dan training pertama (Bab 6.2.4, 6.3.1–6.3.5) | Model DL berjalan end-to-end (training awal) |
| **5** | **O** – Optimization | Optimasi Model 3: eksperimen learning rate/batch size/regularisasi, plot loss/metric, diagnosis konvergensi (Bab 6.3.4–6.3.7) | Model DL terlatih (≥10 epoch) + tabel eksperimen. **Checkpoint 3** |
| **6** | **P** – Predict & Evaluate | Evaluasi test set, perbandingan 3 model, error analysis, iterasi perbaikan, kesimpulan, video, finalisasi repo (Bab 7–10) | Laporan final + GitHub + video + presentasi |

**Catatan untuk dosen:**
- Enam minggu memberi ruang tambahan untuk tahap Optimization, tempat mahasiswa biasanya paling banyak mengalami kendala (training deep learning, tuning, overfitting).
- Tiga checkpoint (akhir minggu 1, 3, dan 5) membantu mendeteksi keterlambatan lebih awal.

---

## 12. RUBRIK PENILAIAN (USULAN)

| Komponen | Tahap | Bobot |
|----------|-------|-------|
| Orisinalitas ide mahasiswa & keterkaitan dengan SDGs (Bab 2.2) | L | 10% |
| Problem formulation (target, objective, data), latar belakang & referensi | L | 10% |
| Data understanding & data preparation (tanpa data leakage) | L | 10% |
| Model design: baseline & advanced + justifikasi hypothesis space/inductive bias | M | 15% |
| Model deep learning: arsitektur, training ≥10 epoch, plot loss/metric | M + O | 15% |
| Optimization: tuning hyperparameter, regularisasi, perbandingan eksperimen | O | 10% |
| Evaluasi: metrik relevan, perbandingan 3 model, error analysis, iterasi lifecycle | P | 20% |
| Reproducibility: GitHub, README, requirements, struktur folder | – | 5% |
| Video pembahasan & kualitas penulisan laporan | – | 5% |
| **Total** | | **100%** |

> Bobot dapat disesuaikan dengan kebijakan mata kuliah.

---

## LAMPIRAN A. SDGs SEBAGAI SUMBER IDE

Referensi resmi: [Transforming our world: the 2030 Agenda for Sustainable Development](https://sdgs.un.org/2030agenda)

**Aturan ide:**
- Ide **harus berasal dari mahasiswa**, bukan dari daftar contoh di bawah. Contoh hanya inspirasi.
- Pilih **satu** SDG utama dan sebutkan target (nomor target) yang relevan.
- Masalah harus nyata, spesifik, dan dapat dirumuskan sebagai tugas ML (klasifikasi, regresi, forecasting, dll.).
- Dataset harus tersedia (publik atau dikumpulkan sendiri secara etis) dan cukup untuk melatih tiga model, termasuk deep learning.
- Disarankan setiap mahasiswa/kelompok memiliki ide yang berbeda; dosen memeriksa di Checkpoint 1.

| SDG | Nama (Indonesia) | Contoh arah ide ML (inspirasi) |
|-----|------------------|--------------------------------|
| 1 | Tanpa Kemiskinan | Prediksi tingkat kemiskinan wilayah dari data sosial-ekonomi (tabular) |
| 2 | Tanpa Kelaparan | Klasifikasi penyakit daun tanaman (image); prediksi hasil panen (tabular) |
| 3 | Kehidupan Sehat dan Sejahtera | Deteksi penyakit dari data klinis atau citra medis; prediksi risiko diabetes |
| 4 | Pendidikan Berkualitas | Prediksi risiko putus studi/performa siswa; analisis ulasan pembelajaran (teks) |
| 5 | Kesetaraan Gender | Deteksi ujaran kebencian atau bias gender pada teks |
| 6 | Air Bersih dan Sanitasi Layak | Prediksi kelayakan/kualitas air minum (tabular) |
| 7 | Energi Bersih dan Terjangkau | Forecasting konsumsi atau produksi energi (time series) |
| 8 | Pekerjaan Layak dan Pertumbuhan Ekonomi | Klasifikasi lowongan kerja atau prediksi pengangguran |
| 9 | Industri, Inovasi, dan Infrastruktur | Deteksi kerusakan jalan (image); predictive maintenance |
| 10 | Berkurangnya Kesenjangan | Pengenalan bahasa isyarat (image); analisis akses layanan publik |
| 11 | Kota dan Permukiman yang Berkelanjutan | Prediksi kualitas udara kota; prediksi kepadatan lalu lintas |
| 12 | Konsumsi dan Produksi yang Bertanggung Jawab | Klasifikasi jenis sampah (image); prediksi limbah makanan |
| 13 | Penanganan Perubahan Iklim | Prediksi curah hujan/suhu; deteksi titik api atau kebakaran hutan |
| 14 | Ekosistem Lautan | Klasifikasi spesies ikan; deteksi sampah laut atau kesehatan terumbu karang |
| 15 | Ekosistem Daratan | Klasifikasi spesies flora/fauna; deteksi deforestasi dari citra |
| 16 | Perdamaian, Keadilan, dan Kelembagaan yang Tangguh | Deteksi hoaks/berita palsu (teks); deteksi fraud |
| 17 | Kemitraan untuk Mencapai Tujuan | Sistem rekomendasi kolaborasi/mitra; analisis data terbuka pemerintah |

---

## LAMPIRAN B. FORMULIR PENGAJUAN IDE (DIKUMPULKAN PADA CHECKPOINT 1)

| Komponen | Isian Mahasiswa |
|----------|-----------------|
| Nama / NIM | Fathur Roshin Haddinanta / 244311014 <br/> Prima Afda Mukhlisan / 244311024 |
| Judul ide | Prediksi Risiko Alih Fungsi Lahan Pasca-Karhutla Menjadi Perkebunan Kelapa Sawit |
| SDG & target yang dipilih | **SDG 15 – Ekosistem Daratan (*Life on Land*)** <br>• **Target 15.1:** Memastikan pelestarian, restorasi, dan pemanfaatan berkelanjutan ekosistem daratan dan perairan darat serta jasa lingkungannya, khususnya hutan dan lahan basah/gambut.<br>• **Target 15.2:** Meningkatkan pelaksanaan pengelolaan semua jenis hutan secara berkelanjutan, menghentikan deforestasi, merestorasi hutan yang terdegradasi, serta meningkatkan penghijauan dan reboisasi. |
| Masalah nyata yang diangkat | Tingginya laju alih fungsi lahan bekas kebakaran hutan dan lahan (karhutla) menjadi perkebunan kelapa sawit di provinsi prioritas rawan karhutla di Indonesia (Riau, Sumatera Selatan, Kalimantan Tengah, dan Kalimantan Barat) dalam 1–3 tahun pasca-kebakaran. Instansi kehutanan (KLHK/BRGM) membutuhkan sistem prediksi berbasis data historis untuk memprioritaskan pengawasan dan restorasi pada titik bekas karhutla berisiko tinggi. |
| Tugas ML (Target & jenis tugas) | **Jenis Tugas:** *Supervised Learning* – Klasifikasi Biner (*Binary Classification*) pada data Tabular Spasio-Temporal.<br>**Target (Y):** Variabel biner `is_converted_to_palm` ∈ {0, 1} (Y = 1 jika terkonversi menjadi sawit dalam 1–3 tahun pasca-kebakaran; Y = 0 jika tidak terkonversi). |
| Objective & metrik utama | **Objective Matematis:** Meminimalkan *Weighted Binary Cross-Entropy* / *Focal Loss* untuk mengestimasi probabilitas risiko konversi lahan P(Y = 1 \| X) secara terkalibrasi.<br>**Metrik Utama:** **PR-AUC & Lift**, **ROC-AUC**, **F1-Score**, **Recall**, **MCC**, dan **Brier Score**. |
| Dataset (sumber, URL, ukuran, jenis data) | **Jenis Data:** Tabular Spasio-Temporal (`438.037` baris *burn-cell* 500 m × 500 m, `60` kolom mentah → `74` fitur bersih).<br>**Sumber:** NASA FIRMS VIIRS (Kaggle), Peta Tahun Tanam Sawit 1990–2021 (Zenodo Descals et al. 2024) & Trase Earth, OpenStreetMap Geofabrik (Sumatra & Kalimantan), serta NASA POWER Agroclimatology. |
| Rencana tiga model (baseline / advanced / deep learning) | 1. **Baseline:** Logistic Regression (L2 Regularized + OOF threshold)<br>2. **Advanced ML:** XGBoost Classifier (GPU `hist`, 5-Fold Spatial CV, kalibrasi *prior log-odds*)<br>3. **Deep Learning:** Tabular MLP & Tabular ResNet-MLP 4-Layer (PyTorch GPU, BatchNorm, SiLU, Dropout, Input Noise, Focal Loss + Platt Scaling, Early Stopping) |
| Risiko & pertimbangan etika (bias, privasi) | 1. **Bias Sensor Satelit:** Awan/kabut asap tebal berpotensi menyebabkan *under-detection* kebakaran gambut bawah permukaan.<br>2. **Risiko *False Positive*:** Skor probabilitas model adalah estimasi risiko ekologis untuk prioritas restorasi/pencegahan, **bukan** bukti hukum pidana tanpa verifikasi lapangan.<br>3. **Privasi:** Seluruh data bersumber dari penginderaan jauh dan iklim publik tanpa memuat data pribadi (PII). |
| Referensi awal (minimal 2) | 1. Descals, A. et al. (2024). Global mapping of oil palm planting year from 1990 to 2021. *Earth System Science Data*, 16(11), 5111–5129.<br>2. Gaveau, D. L. A. et al. (2022). Slowing deforestation in Indonesia follows declining oil palm expansion and lower oil prices. *PLOS ONE*, 17(3), e0266178.<br>3. Ramdani, R. et al. (2026). Beyond the slash-and-burn narrative: evidence on forest and land fire drivers from oil palm enclaves in West Kalimantan, Indonesia. *Fire Ecology*, 22(1), 168. |

**Kriteria persetujuan dosen:**
- [x] Ide berasal dari mahasiswa dan tidak duplikat
- [x] Selaras jelas dengan satu SDG dan targetnya
- [x] Dapat dirumuskan sebagai masalah ML dengan target yang jelas
- [x] Dataset tersedia, legal/etis digunakan, dan cukup besar
- [x] Layak untuk tiga model termasuk deep learning dalam 6 minggu
