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
**Link GitHub Repository:** (https://github.com/fathursn21/UAS-Data-Science)  
**Link Video Pembahasan:** [URL Video (YouTube/Drive) – Diisi pada Minggu 6]  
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

Proyek ini menawarkan pendekatan proaktif berbasis *Machine Learning* dan *Deep Learning* untuk memprediksi probabilitas risiko alih fungsi lahan pasca-karhutla menjadi perkebunan kelapa sawit dalam jendela waktu 1–3 tahun setelah kebakaran terjadi. Dengan mengintegrasikan data historis titik panas (*hotspot*) dari NASA FIRMS, peta tahun tanam kelapa sawit resolusi tinggi (Descals et al., 2024), faktor jarak geografis dari OpenStreetMap/Global Forest Watch, serta data iklim dari BMKG/CHIRPS, model prediktif yang dibangun dapat membantu instansi kehutanan (seperti KLHK dan BRGM) serta lembaga konservasi untuk mengidentifikasi area bekas terbakar yang berisiko tinggi mengalami konversi ilegal, sehingga intervensi restorasi lahan dan patroli pengawasan dapat diprioritaskan secara efektif.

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

Proyek ini dijalankan secara iteratif mengikuti kerangka **L-M-O-P**. Pada tahap **Learning Problem (L)**, masalah alih fungsi lahan pasca-karhutla dirumuskan sebagai tugas klasifikasi biner pada data tabular spasio-temporal dengan menggabungkan data titik panas NASA FIRMS, data tahun tanam sawit (Zenodo/GFW), jarak infrastruktur (OSM), dan data cuaca (BMKG/CHIRPS) pada empat provinsi prioritas. Selanjutnya, pada tahap **Model Design (M)**, dirancang tiga arsitektur model dengan tingkat kompleksitas berbeda: *Logistic Regression* sebagai *baseline* linear, *XGBoost Classifier* sebagai model *ensemble tree-based*, dan *Multilayer Perceptron* (MLP) sebagai model *Deep Learning*. Pada tahap **Optimization (O)**, dilakukan pelatihan dengan fungsi *Weighted Binary Cross-Entropy Loss*, *hyperparameter tuning* pada validasi silang, serta penerapan regularisasi (*Dropout*, *Batch Normalization*, dan *Early Stopping*) untuk mencegah *overfitting*. Akhirnya, pada tahap **Predict & Evaluate (P)**, performa ketiga model diuji pada *test set* menggunakan metrik PR-AUC, ROC-AUC, dan F1-Score; temuan dari analisis kesalahan (*error analysis*), seperti rendahnya *recall* pada kelas positif akibat ketimpangan kelas (*class imbalance*), digunakan sebagai umpan balik iteratif untuk memperbaiki teknik penyeimbangan data pada tahap **L** dan penyesuaian bobot *loss* pada tahap **O**.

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
| **Data** | Sumber, ukuran, jenis, dan asumsi tentang data (i.i.d.? distribusi train vs test?) | **Sumber & Jenis:** Data tabular spasio-temporal berukuran ~50.000–150.000 baris dan 18 fitur (dari NASA FIRMS, GFW, BMKG, dll.).<br><br>**Asumsi Data:** Observasi diasumsikan independen secara kondisional terhadap fitur spasial yang diekstraksi, namun dijaga dengan *stratified split* dan pemeriksaan kebocoran spasial (*spatial leakage*). |

### 3.3 Goals

1. **Membangun Pipeline Dataset Spasio-Temporal:** Mengintegrasikan data historis titik panas karhutla, data tahun tanam kelapa sawit (rentang 1–3 tahun pasca-kebakaran), jarak infrastruktur geografis, dan parameter cuaca di empat provinsi prioritas menjadi dataset tabular yang bersih dan bebas dari *data leakage*.
2. **Mencapai Performa Prediksi yang Andal pada Data Timpang:** Menghasilkan model prediktif yang mampu mencapai nilai **ROC-AUC ≥ 0.80**, **PR-AUC ≥ 0.65**, dan **F1-Score ≥ 0.70** pada data uji (*test set*).
3. **Mengevaluasi Tiga Pendekatan Model (Baseline, Advanced, Deep Learning):** Membandingkan kinerja, waktu komputasi, serta kesesuaian *inductive bias* antara *Logistic Regression*, *XGBoost Classifier*, dan *Multilayer Perceptron* (MLP) yang dilatih minimal 20 *epochs*.
4. **Mendukung Pencapaian SDG 15 (Target 15.1 & 15.2):** Mengidentifikasi fitur-fitur pendorong utama konversi lahan pasca-karhutla (melalui analisis *Feature Importance*) dan menghasilkan peta/peringkat probabilitas risiko untuk membantu pemangku kepentingan memprioritaskan lokasi restorasi ekosistem daratan.

### 3.4 Solution Approach  **[M]**

Proyek ini mengimplementasikan dan membandingkan **tiga model** dengan karakteristik sebagai berikut:

#### **Model 1 – Baseline Model: Logistic Regression**
- **Pilihan Model:** *Logistic Regression* dengan regularisasi L2 (*Ridge*) dan penyesuaian bobot kelas (`class_weight='balanced'`).
- **Alasan Pemilihan:** *Logistic Regression* merupakan tolok ukur (*baseline*) standar untuk klasifikasi biner tabular. Model ini memiliki kompleksitas rendah, waktu pelatihan sangat cepat, menghasilkan output berupa probabilitas yang terkalibrasi melalui fungsi sigmoid, serta memungkinkan kita melihat arah pengaruh linear setiap fitur (misalnya apakah semakin dekat jarak ke kebun sawit eksisting akan meningkatkan log-odds konversi lahan secara monotonik).

#### **Model 2 – Advanced / ML Model: XGBoost Classifier**
- **Pilihan Model:** *Extreme Gradient Boosting* (`XGBClassifier`).
- **Alasan Pemilihan:** Data geospasial dan iklim memiliki interaksi non-linear dan ambang batas (*threshold*) yang kuat. misalnya, risiko alih fungsi lahan mungkin melonjak drastis hanya jika jarak ke kebun sawit eksisting kurang dari 2 km **dan** terjadi pada musim kemarau ekstrem dengan intensitas kebakaran berulang. Algoritma *gradient boosted decision trees* seperti XGBoost sangat unggul pada data tabular heterogen, tahan terhadap multikolinearitas, menyediakan fitur `scale_pos_weight` untuk menangani ketimpangan kelas, dan menghasilkan *feature importance* yang informatif.

#### **Model 3 – Deep Learning Model (WAJIB): Multilayer Perceptron (MLP / Deep Tabular Network)**
- **Pilihan Implementasi:** **A. Tabular Data – Multilayer Perceptron (MLP)** dengan arsitektur *Deep Neural Network* yang terdiri dari 3 *hidden layers* (`128 -> 64 -> 32` *units*), dilengkapi *Batch Normalization*, fungsi aktivasi *ReLU* (*Rectified Linear Unit*), dan regularisasi *Dropout* (`0.3`).
- **Alasan Pemilihan:** Berbeda dengan model pohon keputusan yang mempartisi ruang fitur secara ortogonal (*axis-aligned splits*), MLP mampu mempelajari kombinasi representasi fitur laten yang mulus (*smooth non-linear decision boundaries*) di ruang berdimensi tinggi. Model ini dilatih selama minimal 30 *epochs* dengan *optimizer* Adam, *learning rate scheduler*, serta pencatatan kurva *loss* dan *metrics* pada setiap *epoch*.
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
   - File lokal: `data/weather_grid_monthly.csv` (`7.980` baris, `95` sel grid $1^\circ \times 1^\circ$ mencakup 100% wilayah 4 provinsi prioritas tahun 2012–2018 tanpa *missing values*, diinterpolasi halus dengan *Inverse Distance Weighting* 4-tetangga).

**Deskripsi Dataset Kerja (`data/processed/karhutla_palm_conversion.parquet`):**
- **Jumlah baris mentah awal (`hotspots.parquet`):** `6.129.226` baris → difilter ke 4 provinsi prioritas (`Riau`, `South Sumatra`, `Central Kalimantan`, `West Kalimantan`) tahun kebakaran `2012–2018` menjadi `1.305.912` baris → dibuang noise `confidence == 'low'` (`49.060` baris / `3,76%`) menjadi `1.256.852` baris → diagregasi ke unit **burn-cell $500\text{ m} \times 500\text{ m}$ (`0.005°`) per tahun** menjadi `514.179` sel unik → dieksklusi `76.142` sel yang sudah bersawit pra-kebakaran (`pre_frac >= 0.10`, `1989 <= YoP <= t`) atau di luar cakupan raster YoP.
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
| `fire_year` | `int32` | `0.00%` | Tahun terjadinya kebakaran ($t \in \lbrace 2012, \dots, 2018 \rbrace$) | `2014.49 ± 1.75` (Median: `2014`, puncak: `2015`) | `2012`, `2015`, `2018` |
| `fire_month` | `int32` | `0.00%` | Bulan puncak energi api ($1\text{--}12$) | `8.15 ± 2.09` (Kemarau Jul–Okt: `81,88%`) | `8`, `9`, `10` |
| `n_hotspots_cell` | `int32` | `0.00%` | Jumlah deteksi VIIRS dalam sel 500 m pada tahun $t$ | `2.51 ± 3.27` (Median: `1`, P99: `17`) | `1`, `4`, `17` |
| `n_fire_days_cell` / `fire_span_days` | `int32` | `0.00%` | Jumlah hari aktif terbakar & rentang hari pertama–terakhir | Hari aktif: `1.87 ± 1.96`; Rentang: `9.53 ± 27.63` hari | `1`, `5`, `24` |
| `frp` / `frp_sum` | `float64` | `0.00%` | Daya pancar api puncak & kumulatif (*Fire Radiative Power*, MW) | Puncak: `13.76 ± 23.04 MW` (Med: `7.20`, P99: `109.66`); Sum: `22.35 ± 41.38 MW` | `7.2`, `109.7` |
| `bright_ti4` / `bright_ti5` | `float64` | `0.00%` | Suhu kecerahan kanal inframerah VIIRS I-4 (max) & I-5 (mean) (K) | I-4: `338.51 ± 15.04 K`; I-5: `292.79 ± 6.65 K` | `339.2`, `293.3` |
| `confidence` / `high_conf_frac` | `object` / `float32` | `0.00%` | Tingkat kepercayaan sensor (`nominal` / `high`) & proporsi `high` | `nominal` (`92,30%`), `high` (`7,70%`) | `"nominal"`, `"high"` |
| `night_fire_frac` | `float32` | `0.00%` | Proporsi deteksi api pada malam hari (`daynight == 'N'`) | `0.27 ± 0.39` (Rentang: `0.00 – 1.00`) | `0.0`, `0.5`, `1.0` |
| `fire_freq_past` / `burned_prev_1yr` | `int32` / `int8` | `0.00%` | Frekuensi tahun terbakar sel 500 m ($\le t$) & status terbakar tahun $t-1$ | Frekuensi: `1.41 ± 0.73` (Max: `7`); Terbakar $t-1$: `14,51%` | `1`, `2`, `0`/`1` |
| `fire_prev_3yr_1km` | `int8` | `0.00%` | Jumlah tahun klaster 1 km terbakar dalam 3 tahun sebelumnya ($t-3 \dots t-1$) | `0.61 ± 0.79` (Rentang: `0 – 3`) | `0`, `1`, `3` |
| `event_n_cells_1km` / `3km` | `int32` | `0.00%` | Ukuran klaster kebakaran tetangga pada radius 1 km & 3 km di tahun $t$ | 1 km: `2.71 ± 1.64` sel; 3 km: `12.11 ± 10.17` sel | `2`, `8`, `38` |
| `dist_to_palm_km` | `float32` | `0.00%` | Jarak Euclidean (mosaik 120 m, cap 25 km) ke sawit eksisting ($1989 \le \text{YoP} \le t-1$) | `4.15 ± 5.56 km` (Median: `1.94 km`, P99: `25.00 km`) | `0.36`, `1.94` |
| `dist_to_recent_palm_km` | `float32` | `0.00%` | Jarak ke sawit **baru ditanam** dalam 3 tahun sebelum jeda ($t-3 \le \text{YoP} \le t-1$) | `4.79 ± 6.02 km` (Median: `2.29 km`, P99: `25.00 km`) | `0.42`, `2.29` |
| `palm_frac_{05,1,3,5,10}km` | `float32` | `0.00%` | Fraksi tutupan sawit eksisting ($\text{YoP} \le t-1$) pada buffer 0,5–10 km | Radius 3 km: `0.048 ± 0.096` (P99: `0.439`) | `0.002`, `0.185` |
| `recent_palm_frac_{1,3,5,10}km` | `float32` | `0.00%` | Fraksi ekspansi sawit baru ($t-3 \le \text{YoP} \le t-1$) pada buffer 1–10 km | Radius 3 km: `0.015 ± 0.036` (P99: `0.176`) | `0.001`, `0.082` |
| `mean_palm_age_3km` | `float32` | `0.00%` | Rata-rata umur sawit pra-kebakaran ($t - \text{YoP}$) dalam radius 3 km | `4.43 ± 5.26` tahun (Median: `3.00`, P99: `24.00`) | `3.0`, `12.5` |
| `dist_to_major_road_km` | `float32` | `0.00%` | Jarak ke jaringan **jalan utama** OSM (bebas bias *track* kebun pasca-2018) | `3.62 ± 4.54 km` (Median: `1.98 km`, P99: `22.00 km`) | `0.95`, `3.80` |
| `dist_to_river_km` / `settlement_km` | `float32` | `0.00%` | Jarak ke sungai/kanal & pemukiman terdekat (OSM) | Sungai: `4.01 ± 3.67 km`; Pemukiman: `5.83 ± 4.80 km` | `2.92`, `4.45` |
| `in_protected_area` / `dist_to_protected_km` | `int8` / `float32` | `0.00%` | Status di dalam & jarak ke kawasan lindung/taman nasional (OSM) | Di dalam kawasan lindung: `5,35%`; Jarak: `31.40 ± 17.18 km` | `0`, `1`, `14.2` |
| `rainfall_30d_mm` / `rainfall_90d_mm` | `float32` | `0.00%` | Akumulasi curah hujan 30 hari & 90 hari (NASA POWER IDW 4-tetangga) | 30h: `113.77 ± 89.98 mm` (Med: `93.26`); 90h: `386.62 ± 227.87 mm` | `42.5`, `180.4` |
| `temp_max_c` / `rh_avg_pct` / `vpd_kpa` | `float32` | `0.00%` | Suhu maksimum ($^\circ\text{C}$), kelembapan (%), & *Vapor Pressure Deficit* (kPa) | Suhu: `31.55 ± 1.69 °C`; RH: `83.69 ± 5.69%`; VPD: `0.78 ± 0.36 kPa` | `31.0`, `85.2`, `0.66` |
| `monthly_prov_hotspots` / `frp_sum` | `int64` / `float64` | `0.00%` | Beban kebakaran bulanan provinsi (jumlah hotspot & total FRP) | Hotspots: `25.768 ± 26.888`; FRP: `235.675 ± 222.612` | `15072`, `175364` |
| `trase_prov_palm_ha_prev` / `growth_1yr` | `float64` | `0.00%` | Luas sawit provinsi tahun $t-1$ (ha) & laju pertumbuhan tahunan ($t-2 \to t-1$) | Luas: `1,07 ± 0,28 juta ha`; Laju: `8,9% ± 5,6%` | `1169081`, `0.071` |
| `block_id` | `int64` | `0.00%` | **ID Grup Spasial** grid $0.2^\circ \times 0.2^\circ$ (~22 km) untuk split anti-leakage | `1.027` blok spasial unik (TIDAK masuk fitur model) | `-10000560` |
| `is_converted_to_palm` | `int8` | `0.00%` | **Label Target ($Y$):** `1` jika ≥ 10% footprint 500 m menjadi sawit pada $t+1 \dots t+3$ | Kelas `1`: **`9.076` (`2,07%`)**, Kelas `0`: **`428.961` (`97,93%`)** | `0`, `1` |

### 4.3 Kondisi Data

Berdasarkan hasil audit terprogram melalui `kode/eda_dan_prep.py` dan notebook `01_learning_problem_eda.ipynb` terhadap `data/processed/karhutla_palm_conversion.parquet` (`438.037` baris × `60` kolom):

- **Missing Values:** **`0,000%` (0 sel kosong)** pada seluruh 60 kolom. Hal ini dicapai karena cakupan geografis difokuskan secara konsisten pada 4 provinsi prioritas tahun 2012–2018 yang 100% tercakup oleh grid cuaca NASA POWER (`weather_grid_monthly.csv`, 95 sel grid dengan jarak maksimum `0,707°`) serta layer infrastruktur OpenStreetMap `sumatra.gpkg` dan `kalimantan.gpkg`.
- **Duplicate Data:** Pada data mentah VIIRS 4 provinsi 2012–2018 (`1.256.852` baris pasca-filter `confidence != 'low'`), terdapat **`59,09%` (`742.673` baris)** deteksi berulang pada petak lahan 500 m × 500 m di tahun yang sama akibat sapuan berulang satelit. Setelah diagregasi ke unit *burn-cell* `(cell_500m_id, fire_year)`, jumlah duplikat spasio-temporal menjadi **`0` baris (`0,00%`)**.
- **Outliers:** Pemeriksaan metode $\text{IQR} \times 1.5$ menunjukkan distribusi miring ke kanan (*right-skewed*) pada fitur intensitas kebakaran dan jarak geografis, antara lain `fire_span_days` (`19,82%`), `n_hotspots_cell` (`17,20%`), `frp_sum` (`10,46%`), `frp` (`10,12%`, P99 `109,66 MW`, max `1.403,89 MW`), `dist_to_palm_km` (`9,33%`, P99 `25,00 km`), dan `dist_to_major_road_km` (`8,77%`, P99 `22,00 km`).
- **Imbalanced Data:** Variabel target `is_converted_to_palm` sangat timpang (*imbalanced*): kelas positif ($Y = 1$) hanya mencakup **`2,07%` (`9.076` sel)** sedangkan kelas negatif ($Y = 0$) mencakup **`97,93%` (`428.961` sel)** dengan rasio ketimpangan **`47,26 : 1`**. Laju konversi bervariasi signifikan antar-provinsi (Riau `4,36%`, South Sumatra `2,00%`, West Kalimantan `1,49%`, Central Kalimantan `1,40%`) dan menurun antar-tahun (`5,87%` pada 2012 menjadi `0,12%` pada 2018 seiring moratorium sawit pasca-2015 serta *right-censoring* batas akhir peta YoP 2021).
- **Noise:** Sebanyak **`49.060` baris (`3,76%`)** dari `1.305.912` titik panas awal memiliki `confidence == 'low'` (berisiko *false alarm* termal) dan telah dibuang sebelum agregasi sel.
- **Data Quality Issues & Fitur Zero-Variance:**
  - Perbedaan resolusi sumber (VIIRS 375 m, raster YoP 30 m, raster Extent 10 m, OSM vektor, dan cuaca grid $1^\circ$) telah diselaraskan ke sistem koordinat `WGS84 (EPSG:4326)` menggunakan mosaik pulau mulus 120 m (pencacahan eksak 4×4 subpiksel 30 m tanpa *nearest-neighbor pixel drop*).
  - Audit varians menemukan 5 kolom turunan `OP-extent` (`industrial_palm_frac_{3,5}km`, `smallholder_palm_frac_{3,5}km`, `ind_share_3km`) bernilai konstan `0.0` akibat perbedaan dimensi tile 10 m vs 30 m; kelimanya otomatis dibuang pada tahap *Data Preparation*.
- **Asumsi Data & Pencegahan Data Leakage (Tiga Lapis Perlindungan):**
  1. *Target Leakage Pra-Sawit:* Seluruh sel yang sudah memiliki tutupan sawit ≥ 10% sebelum atau pada tahun kebakaran (`1989 <= YoP <= t`, termasuk perbaikan kode `1989` untuk sawit pra-1990) dieksklusi (`76.142` sel dibuang).
  2. *Temporal Boundary Leakage:* Seluruh fitur konteks sawit (`dist_to_palm_km`, `dist_to_recent_palm_km`, `palm_frac_*`, `recent_palm_frac_*`, `mean_palm_age_3km`) menggunakan jeda 1 tahun (`GAP_YEARS = 1`, hanya piksel `1989 <= YoP <= t - 1`) agar ketidakpastian $\pm 1$ tahun pada peta YoP tidak bocor ke prediktor. Selain itu, fitur Trase menggunakan luas sawit tahun $t-1$.
  3. *Spatial & Static-OSM Leakage:* Data tidak diasumsikan i.i.d. secara acak karena autokorelasi spasial; oleh karena itu pemisahan data menggunakan **Spatial Block Split** (`block_id` ~22 km). Selain itu, audit AUC menunjukkan `dist_to_road_km` (mencakup *track* panen kebun pasca-2018, AUC `0.4038`) memiliki bias pasca-konversi lebih kuat dibanding `dist_to_major_road_km` (jalan utama, AUC `0.4750`), sehingga hanya `dist_to_major_road_km` yang digunakan dalam pemodelan.

### 4.4 Exploratory Data Analysis (EDA) - (**OPSIONAL**)

**Requirement:** Minimal 3 visualisasi yang bermakna dan insight-nya.
**Contoh jenis visualisasi yang dapat digunakan:**
- Histogram (distribusi data)
- Boxplot (deteksi outliers)
- Heatmap korelasi (hubungan antar fitur)
- Bar plot (distribusi kategori)
- Scatter plot (hubungan 2 variabel)
- Wordcloud (untuk text data)
- Sample images (untuk image data)
- Time series plot (untuk temporal data)
- Confusion matrix heatmap
- Class distribution plot


#### Visualisasi 1: [Judul Visualisasi]
[Insert gambar/plot]

**Insight:**  
[Jelaskan apa yang dapat dipelajari dari visualisasi ini]

#### Visualisasi 2: [Judul Visualisasi]

[Insert gambar/plot]

**Insight:**  
[Jelaskan apa yang dapat dipelajari dari visualisasi ini]

#### Visualisasi 3: [Judul Visualisasi]

[Insert gambar/plot]

**Insight:**  
[Jelaskan apa yang dapat dipelajari dari visualisasi ini]

---

## 5. DATA PREPARATION  **[L]**

Bagian ini menjelaskan seluruh proses pembersihan, pemisahan spasial, rekayasa fitur, dan transformasi data yang dijalankan secara *reproducible* (`random_state = 42`) melalui `kode/eda_dan_prep.py` dan notebook `02_data_preparation.ipynb` terhadap `data/processed/karhutla_palm_conversion.parquet` hingga menghasilkan artefak siap latih di `data/splits/` dan `data/processed/prepared_splits.joblib`.

### 5.1 Data Cleaning
1. **Filtering Noise Sensor Satelit (`confidence != 'low'`):**
   - Menghapus `49.060` observasi (`3,76%`) dengan `confidence == 'low'` pada tahap integrasi agar deteksi termal berisiko *false alarm* tidak mencemari data, menyisakan kategori `nominal` (`92,30%`) dan `high` (`7,70%`).
2. **Eksklusi Lahan Pra-Sawit & Perbaikan Dekode YoP (`1989`):**
   - Memperbaiki dekode raster `GlobalOilPalm_OP-YoP` agar kelas `1989` (sawit pra-1990) tetap dihitung, lalu membuang `76.142` sel yang sudah memiliki tutupan sawit ≥ 10% sebelum atau pada tahun kebakaran (`1989 <= YoP <= t`) atau berada di luar cakupan raster (`514.179 -> 438.037` baris bersih).
3. **Deduplikasi Spasio-Temporal Berbasis Agregasi Burn-Cell $500\text{ m} \times 500\text{ m}$:**
   - Mengelompokkan `1.256.852` titik panas VIIRS ke dalam grid `0.005°` ($\approx 500\text{ m} \times 500\text{ m}$) per tahun kebakaran (`cell_500m_id`, `fire_year`). Alih-alih membuang informasi, agregasi ini sekaligus mengekstrak fitur intensitas dan persistensi kebakaran (`n_hotspots_cell`, `n_fire_days_cell`, `fire_span_days`, `frp_sum`, `night_fire_frac`, `high_conf_frac`) dengan hasil akhir `0` duplikat.
4. **Penghapusan Fitur Konstan (*Zero-Variance*) & Pencegahan Bias OSM Statis:**
   - Menghapus 5 kolom bervarians nol di Train (`industrial_palm_frac_{3,5}km`, `smallholder_palm_frac_{3,5}km`, `ind_share_3km`) serta mengecualikan `dist_to_road_km` (yang mencakup *track* kebun pasca-2018) dan hanya menggunakan `dist_to_major_road_km` (jalan utama).
5. **Imputasi Missing Values Tanpa Leakage & Penanganan Outliers (Fit di Train Saja):**
   - Meskipun dataset bersih saat ini memiliki `0,000%` *missing values*, mekanisme imputasi median per provinsi (dengan *fallback* median global) tetap di-fit secara ketat hanya pada `X_train` agar *pipeline* tangguh terhadap data baru.
   - Nilai ekstrem pada 19 fitur *right-skewed* (`frp`, `frp_mean`, `frp_sum`, `n_hotspots_cell`, `n_fire_days_cell`, `fire_span_days`, `event_*`, seluruh `dist_to_*`, `monthly_prov_*`, `trase_prov_palm_ha_prev`) dipangkas (*winsorizing*) pada persentil ke-99 yang dihitung **hanya dari `X_train`**, kemudian ditransformasi dengan $\log(1 + x)$ (`np.log1p`).

### 5.2 Feature Engineering
Lima kelompok fitur domain direkayasa secara kausal (seluruh fitur sawit menggunakan `GAP_YEARS = 1`, yakni hanya `1989 <= YoP <= t - 1`):
1. **Karakteristik Persistensi & Klaster Kebakaran:**
   - `fire_intensity_ratio` (`bright_ti4 / bright_ti5`), `temp_diff_ti4_ti5`, `frp_per_hotspot`, `hotspots_per_fire_day`, sejarah kebakaran sel & klaster (`fire_freq_past`, `burned_prev_1yr`, `fire_prev_3yr_1km`), ukuran klaster kebakaran tahun $t$ (`event_n_cells_1km`, `event_frp_sum_1km`, `event_n_cells_3km`, `event_frp_mean_3km`), serta porsi energi api lokal terhadap provinsi (`frp_share_prov_month`).
2. **Ekstraksi Geospasial Sawit Pra-Kebakaran (Mosaik 120 m Eksak & GPU EDT):**
   - Jarak Euclidean hingga 25 km ke sawit eksisting (`dist_to_palm_km`) dan ke sawit baru 3 tahun terakhir (`dist_to_recent_palm_km`), fraksi multi-radius (`palm_frac_{05,1,3,5,10}km`, `recent_palm_frac_{1,3,5,10}km`), rata-rata umur sawit 3 km (`mean_palm_age_3km`), serta fitur non-linear ramah model linear: invers jarak (`inv_dist_palm`, `inv_dist_recent_palm`), rasio jarak baru/lama (`dist_ratio_recent_to_all`), pangsa ekspansi aktif (`recent_share_3km`, `recent_share_5km`), dan gradien kerapatan tepi (`palm_grad_05_3km`, `palm_grad_1_5km`, `recent_grad_1_5km`).
3. **Aksesibilitas Infrastruktur & Kawasan Lindung (OSM `cKDTree` & `STRtree`):**
   - Jarak ke jalan utama (`dist_to_major_road_km`, `inv_dist_major_road`), sungai/kanal (`dist_to_river_km`), pemukiman (`dist_to_settlement_km`), serta status & jarak ke kawasan lindung (`in_protected_area`, `dist_to_protected_km`).
4. **Anomali Iklim, Kekeringan & Siklikal Musim:**
   - Curah hujan 30 hari & 90 hari (IDW 4-tetangga NASA POWER), suhu maksimum, kelembapan, *Vapor Pressure Deficit* (`vpd_kpa`), indikator biner kekeringan (`is_extreme_dry` $< 50\text{ mm}$, `is_drought_90d` $< 200\text{ mm}$, `is_dry_season` Jul–Okt), dan fitur siklikal bulan (`fire_month_sin`, `fire_month_cos`).
5. **Fitur Interaksi Spasio-Klimatik & Makro Provinsi:**
   - Interaksi aksesibilitas × kedekatan sawit (`access_x_near_palm`), kekeringan × kedekatan sawit (`dry_x_near_palm`), ekspansi aktif × kedekatan sawit (`recent_x_near_palm`), serta luas & laju pertumbuhan sawit provinsi tahun $t-1$ (`trase_prov_palm_ha_prev`, `trase_prov_palm_growth_1yr`).

### 5.3 Data Transformation
Seluruh transformasi dibungkus dalam `scikit-learn ColumnTransformer` yang **di-fit hanya pada `X_train`** dan di-transform ke `X_val` serta `X_test`:
- **Standardisasi Fitur Kontinu (`StandardScaler`):** Diterapkan pada **64 fitur numerik kontinu** (koordinat, tahun, intensitas & klaster api, jarak & fraksi sawit, infrastruktur, iklim, interaksi, dan konteks provinsi) agar berskala $\mu = 0, \sigma = 1$.
- **One-Hot Encoding (`OneHotEncoder`):** Diterapkan pada fitur kategorikal `province` (`handle_unknown='ignore'`), menghasilkan **4 kolom biner provinsi** (`Central Kalimantan`, `Riau`, `South Sumatra`, `West Kalimantan`).
- **Ordinal Encoding (`OrdinalEncoder`):** Diterapkan pada `confidence` dengan urutan `['nominal', 'high']` $\rightarrow \lbrace 0, 1 \rbrace$ (**1 kolom**).
- **Passthrough Fitur Biner:** **5 indikator biner** (`burned_prev_1yr`, `in_protected_area`, `is_extreme_dry`, `is_drought_90d`, `is_dry_season`) dilewatkan tanpa perubahan skala.
- **Dimensi Matriks Fitur Akhir:** Menghasilkan matriks input bersih berukuran **`74` kolom fitur** bertipe `float32` (`Train: 322.009 × 74`, `Val: 53.634 × 74`, `Test: 62.394 × 74` pada eksekusi Google Colab).

### 5.4 Data Splitting

Pembagian data dilakukan **sebelum** imputasi, *winsorizing*, maupun *scaling* menggunakan **Spatial Block Split (70% : 15% : 15%)** via `StratifiedGroupKFold` pada `block_id` (grid spasial $0.2^\circ \times 0.2^\circ \approx 22\text{ km} \times 22\text{ km}$, `random_state = 42`). Skema berbasis blok spasial ini memastikan sel-sel terbakar yang bertetangga tidak tersebar di Train dan Val/Test (*0 blok spasial tumpang tindih*), sekaligus menjaga proporsi kelas positif tetap seimbang:

| Split | Jumlah Baris | Proporsi (%) | Kelas 0 | Kelas 1 (Positif) | Rate Positif (%) | Jumlah Blok 22 km | Peran |
|-------|-------------:|-------------:|--------:|------------------:|-----------------:|------------------:|-------|
| **Train** | `322.009` | `73,51%` | `315.482` | `6.527` | `2,03%` | `734` | Melatih model, fitting preprocessor & 5-Fold Spatial CV |
| **Validation** | `53.634` | `12,24%` | `52.503` | `1.131` | `2,11%` | `145` | Evaluasi desain model, tuning hyperparameter & perbandingan awal (Minggu 3–5) |
| **Test** | `62.394` | `14,24%` | `60.976` | `1.418` | `2,27%` | `148` | **Diisolasi penuh**, hanya dipakai sekali pada evaluasi akhir (Minggu 6) |

### 5.5 Data Balancing (Hanya pada Data Training)
Karena ketimpangan kelas ekstrem (`2,07%` positif, rasio `47,26 : 1`), penyeimbangan diterapkan **hanya pada tahap pelatihan (Train)** sementara Validation dan Test dipertahankan pada distribusi asli:
1. **Cost-Sensitive Learning & Pemilihan Threshold OOF (Pendekatan Utama):**
   - Menghitung `class_weights_dict = {0: 0.5103, 1: 24.6675}` (`compute_class_weight('balanced')`) untuk eksperimen pembanding pada *Logistic Regression* dan *Weighted BCE Loss* pada MLP.
   - Menghitung `scale_pos_weight = 48,33` ($\frac{315.482}{6.527}$) sebagai batas atas pada XGBoost, lalu **men-tuning `scale_pos_weight`** (`[1, 2, 5, 10, 20]`) pada 5-Fold Spatial CV karena bobot ekstrem cenderung mendistorsi probabilitas dan menurunkan *precision*.
   - Menerapkan **koreksi kalibrasi *prior log-odds*** ($\text{logit}(\hat{p}_{\text{cal}}) = \text{logit}(\hat{p}) - \log(\text{spw})$) serta memilih **threshold klasifikasi optimal dari prediksi Out-of-Fold (OOF)** alih-alih threshold default `0,5`.
2. **Evaluasi Dampak Oversampling / Bobot Ekstrem:**
   - Dibandingkan secara terkontrol terhadap model terkalibrasi tanpa *oversampling* sintetis (SMOTE), karena pada data tabular spasio-temporal berdimensi tinggi (`74` fitur, `322 ribu` baris) interpolasi sintetis berisiko mengaburkan batas geografis dan memperburuk kalibrasi probabilitas (Brier Score).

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

**Nama Model:** Logistic Regression (Regularisasi $L_2$ / Ridge)  
**Teori Singkat:**  
*Logistic Regression* memodelkan *log-odds* peluang suatu sel bekas karhutla beralih fungsi menjadi perkebunan sawit sebagai kombinasi linear dari 74 fitur input:

$$
\log\left(\frac{\hat{p}_i}{1 - \hat{p}_i}\right) = \beta_0 + \mathbf{w}^\top \mathbf{x}_i, \quad \hat{p}_i = \sigma(\beta_0 + \mathbf{w}^\top \mathbf{x}_i) = \frac{1}{1 + e^{-(\beta_0 + \mathbf{w}^\top \mathbf{x}_i)}}
$$

Bobot $\mathbf{w}$ diestimasi dengan meminimalkan *Binary Cross-Entropy Loss* (*Log-Loss*) ditambah penalti regularisasi $L_2$ menggunakan algoritma optimasi kuasi-Newton (`lbfgs`).

**Alasan Pemilihan:**  
1. Menjadi tolok ukur (*baseline*) linear standar yang sangat cepat dilatih (`5,70–8,76 detik` pada `322.009` baris di Google Colab) sehingga layak untuk mengukur seberapa besar nilai tambah kompleksitas model non-linear (*XGBoost* dan *MLP*).
2. Menghasilkan probabilitas terkalibrasi secara alami (*Brier Score* `0.0177` pada *validation set*), penting untuk sistem pemeringkatan risiko restorasi lahan SDG 15.
3. Koefisien $\mathbf{w}$ pada fitur terstandarisasi dapat diinterpretasikan langsung guna memvalidasi arah pengaruh ekologis (mis. kedekatan sawit eksisting meningkatkan risiko, sedangkan kawasan lindung menekan risiko).

#### 6.1.2 Hypothesis Space & Inductive Bias  **[M]**

- **Model family / arsitektur:** *Generalized Linear Model* (klasifikasi biner linear).
- **Hypothesis space:** Himpunan seluruh fungsi pemisah linear (*hyperplane*) di ruang fitur terstandarisasi $\mathcal{H} = \lbrace f(\mathbf{x}) = \sigma(\beta_0 + \mathbf{w}^\top \mathbf{x}) \mid \mathbf{w} \in \mathbb{R}^{74}, \beta_0 \in \mathbb{R} \rbrace$.
- **Inductive bias / asumsi:** Hubungan antara setiap fitur terhadap *log-odds* konversi lahan bersifat **linear dan aditif** (tidak ada interaksi otomatis antar-fitur kecuali yang secara eksplisit direkayasa pada tahap *Feature Engineering*).
- **Implikasi terhadap dataset Anda:** Asumsi linear cukup mampu menangkap tren monotonik kuat (semakin dekat sawit eksisting, semakin tinggi peluang konversi), terlebih setelah fitur non-linear seperti `inv_dist_palm`, `inv_dist_recent_palm`, dan interaksi kunci (`access_x_near_palm`, `recent_x_near_palm`) ditambahkan pada Bab 5.2. Namun, *Logistic Regression* tetap terbatas dalam menangkap aturan ambang batas (*threshold*) non-linear multi-kondisi yang umum terjadi pada data geospasial dan iklim.

#### 6.1.3 Implementasi (Ringkas)  **[M]**
Implementasi lengkap tersedia pada notebook Google Colab `03_model_design_baseline_ml.ipynb` dan skrip `kode/baseline_logreg.py`:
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

**Objective/loss yang dioptimalkan:** *Regularized Binary Cross-Entropy (Log-Loss) + Penalti $L_2$*:

$$
\mathcal{L}(\mathbf{w}, \beta_0) = -\frac{1}{N} \sum_{i=1}^{N} \Big[ y_i \log(\hat{p}_i) + (1 - y_i)\log(1 - \hat{p}_i) \Big] + \frac{1}{2C}\lVert\mathbf{w}\rVert_2^2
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

---

### 6.2 Model 2 — ML / Advanced Model

#### 6.2.1 Deskripsi Model  **[M]**

**Nama Model:** *Extreme Gradient Boosting* (`XGBClassifier`)  
**Teori Singkat:**  
XGBoost adalah algoritma *Gradient Boosted Decision Trees (GBDT)* yang membangun ansambel $K$ pohon regresi (CART) secara sekuensial (*additive training*):

$$
\hat{y}_i^{(t)} = \hat{y}_i^{(t-1)} + \eta f_t(\mathbf{x}_i), \quad \mathcal{L}^{(t)} = \sum_{i=1}^{N} l\big(y_i, \hat{y}_i^{(t-1)} + f_t(\mathbf{x}_i)\big) + \sum_{k=1}^{t} \Omega(f_k)
$$

Setiap pohon baru $f_t$ dioptimalkan menggunakan aproksimasi deret Taylor orde kedua (gradien $g_i$ dan Hessian $h_i$) dengan penalti kompleksitas pohon $\Omega(f) = \gamma T + \frac{1}{2}\lambda \sum_{j=1}^T w_j^2 + \alpha \sum_{j=1}^T |w_j|$. Implementasi menggunakan metode histogram (`tree_method="hist"`) yang dipercepat pada **CUDA GPU (Google Colab T4)**.

**Alasan Pemilihan:**  
Data konversi lahan pasca-karhutla memiliki **interaksi non-linear dan efek ambang batas tajam** (misalnya risiko melonjak drastis hanya ketika jarak ke kebun sawit baru $< 1\text{ km}$, fraksi ekspansi 3 tahun terakhir tinggi, berada di luar kawasan lindung, serta mengalami kekeringan). XGBoost secara alami menangkap interaksi bersyarat tersebut tanpa perlu mendefinisikan semua kombinasi polinomial secara manual.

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
- **Hypothesis space:** Himpunan penjumlahan fungsi tangga non-linear (*piecewise-constant functions*) yang mempartisi ruang fitur $\mathbb{R}^{74}$ menjadi himpunan wilayah hiper-persegi panjang (*axis-aligned splits*).
- **Inductive bias / asumsi:** Data tabular heterogen dengan pola ambang batas lokal dan interaksi non-linear antar-fitur (tahan terhadap distribusi miring, perbedaan skala, dan multikolinearitas fitur geospasial).
- **Perbandingan dengan baseline:** Berbeda dengan *Logistic Regression* yang membatasi keputusan pada satu *hyperplane* global, XGBoost dapat membentuk aturan keputusan bertingkat (seperti membedakan dinamika ekspansi di Riau vs Sumatera Selatan atau membedakan kebakaran lahan gambut dekat kebun sawit baru vs kebakaran di kawasan lindung) sehingga meningkatkan **PR-AUC**, **ROC-AUC**, dan **F1-Score** secara konsisten di atas *baseline*.

#### 6.2.3 Implementasi (Ringkas)  **[M]**
Implementasi lengkap tersedia pada notebook Google Colab `03_model_design_advanced_ml.ipynb` dan skrip `kode/train_xgboost_cv.py`:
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
3. **Regularisasi Bobot Daun $L_2$ (`reg_lambda = 5.0`):** Meredam besaran bobot daun agar prediksi tidak ekstrem.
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

---

### 6.3 Model 3 — Deep Learning Model (WAJIB)

#### 6.3.1 Deskripsi Model  **[M]**

**Nama Model:** [Nama arsitektur, misal: CNN / LSTM / MLP]

** (Centang) Jenis Deep Learning: **
- [ ] Multilayer Perceptron (MLP) - untuk tabular
- [ ] Convolutional Neural Network (CNN) - untuk image
- [ ] Recurrent Neural Network (LSTM/GRU) - untuk sequential/text
- [ ] Transfer Learning - untuk image
- [ ] Transformer-based - untuk NLP
- [ ] Autoencoder - untuk unsupervised
- [ ] Neural Collaborative Filtering - untuk recommender

**Alasan Pemilihan:**  
[Mengapa arsitektur ini cocok untuk dataset Anda?]

#### 6.3.2 Arsitektur Model, Hypothesis Space & Inductive Bias  **[M]**

**Inductive bias arsitektur:** [misal: CNN → lokalitas & translation invariance; LSTM → ketergantungan sekuensial; MLP → tanpa asumsi struktur]  
**Hypothesis space:** [kapasitas model: jumlah layer, unit, parameter]

**Deskripsi Layer:**

[Jelaskan arsitektur secara detail atau buat tabel]

**Contoh:**
```
1. Input Layer: shape (224, 224, 3)
2. Conv2D: 32 filters, kernel (3,3), activation='relu'
3. MaxPooling2D: pool size (2,2)
4. Conv2D: 64 filters, kernel (3,3), activation='relu'
5. MaxPooling2D: pool size (2,2)
6. Flatten
7. Dense: 128 units, activation='relu'
8. Dropout: 0.5
9. Dense: 10 units, activation='softmax'

Total parameters: [jumlah]
Trainable parameters: [jumlah]
```

#### 6.3.3 Input & Preprocessing Khusus  **[M]**

**Input shape:** [Sebutkan dimensi input]  
**Preprocessing khusus untuk DL:**
- [Sebutkan preprocessing khusus seperti normalisasi, augmentasi, dll.]

#### 6.3.4 Optimization: Konfigurasi Training  **[O]**

**Training Configuration:**
```
- Optimizer: Adam / SGD / RMSprop
- Learning rate: [nilai]
- Loss function: [categorical_crossentropy / mse / binary_crossentropy / etc.]
- Metrics: [accuracy / mae / etc.]
- Batch size: [nilai]
- Epochs: [nilai]
- Validation split: [nilai] atau menggunakan validation set terpisah
- Callbacks: [EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, etc.]
- Regularisasi: [Dropout / L2 / BatchNorm / augmentasi]
```

**Eksperimen optimasi (minimal 2 konfigurasi dibandingkan):**

| Eksperimen | Learning Rate | Batch Size | Regularisasi | Val Loss | Val Metric |
|------------|---------------|------------|--------------|----------|------------|
| Exp-1 | [ ] | [ ] | [ ] | [ ] | [ ] |
| Exp-2 | [ ] | [ ] | [ ] | [ ] | [ ] |

#### 6.3.5 Implementasi (Ringkas)  **[M + O]**

**Framework:** TensorFlow/Keras / PyTorch
```python
# Contoh kode TensorFlow/Keras
import tensorflow as tf
from tensorflow import keras

model_dl = keras.Sequential([
    keras.layers.Dense(128, activation='relu', input_shape=(input_dim,)),
    keras.layers.Dropout(0.3),
    keras.layers.Dense(64, activation='relu'),
    keras.layers.Dropout(0.3),
    keras.layers.Dense(num_classes, activation='softmax')
])

model_dl.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history = model_dl.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=50,
    batch_size=32,
    callbacks=[early_stopping]
)
```

#### 6.3.6 Training Process & Diagnosis Optimasi  **[O]**

**Training Time:**  
[Sebutkan waktu training total, misal: 15 menit]

**Computational Resource:**  
[CPU / GPU, platform: Local / Google Colab / Kaggle]

**Training History Visualization:**

[Insert plot loss dan accuracy/metric per epoch]

**Contoh visualisasi yang WAJIB:**
1. **Training & Validation Loss** per epoch
2. **Training & Validation Accuracy/Metric** per epoch

**Analisis Training:**
- Apakah model mengalami overfitting? [Ya/Tidak, jelaskan]
- Apakah model sudah converge? [Ya/Tidak, jelaskan]
- Apakah perlu lebih banyak epoch? [Ya/Tidak, jelaskan]
- Apakah learning rate sesuai (loss stabil/osilasi/lambat)? [Jelaskan]

#### 6.3.7 Model Summary
```
[Paste model.summary() output atau rangkuman arsitektur]
```

---

## 7. EVALUATION  **[P]**

### 7.1 Metrik Evaluasi

**Pilih metrik yang sesuai dengan jenis tugas:**

#### **Untuk Klasifikasi:**
- **Accuracy**: Proporsi prediksi yang benar
- **Precision**: TP / (TP + FP)
- **Recall**: TP / (TP + FN)
- **F1-Score**: Harmonic mean dari precision dan recall
- **ROC-AUC**: Area under ROC curve
- **Confusion Matrix**: Visualisasi prediksi

#### **Untuk Regresi:**
- **MSE (Mean Squared Error)**: Rata-rata kuadrat error
- **RMSE (Root Mean Squared Error)**: Akar dari MSE
- **MAE (Mean Absolute Error)**: Rata-rata absolute error
- **R² Score**: Koefisien determinasi
- **MAPE (Mean Absolute Percentage Error)**: Error dalam persentase

#### **Untuk NLP (Text Classification):**
- **Accuracy**
- **F1-Score** (terutama untuk imbalanced data)
- **Precision & Recall**
- **Perplexity** (untuk language models)

#### **Untuk Computer Vision:**
- **Accuracy**
- **IoU (Intersection over Union)** - untuk object detection/segmentation
- **Dice Coefficient** - untuk segmentation
- **mAP (mean Average Precision)** - untuk object detection

#### **Untuk Clustering:**
- **Silhouette Score**
- **Davies-Bouldin Index**
- **Calinski-Harabasz Index**

#### **Untuk Recommender System:**
- **RMSE**
- **Precision@K**
- **Recall@K**
- **NDCG (Normalized Discounted Cumulative Gain)**

**Justifikasi pemilihan metrik:** [Mengapa metrik ini selaras dengan Objective di Bab 3.2? Mengapa accuracy saja cukup/tidak cukup?]

### 7.2 Hasil Evaluasi Model (pada Test Set)

> Semua prediksi dievaluasi pada **test set** yang tidak pernah dipakai saat training maupun tuning.

#### 7.2.1 Model 1 (Baseline)

**Metrik:**
```
[Tuliskan hasil metrik, contoh:]
- Accuracy: 0.75
- Precision: 0.73
- Recall: 0.76
- F1-Score: 0.74
```

**Confusion Matrix / Visualization:**  
[Insert gambar jika ada]

#### 7.2.2 Model 2 (Advanced/ML)

**Metrik:**
```
- Accuracy: 0.85
- Precision: 0.84
- Recall: 0.86
- F1-Score: 0.85
```

**Confusion Matrix / Visualization:**  
[Insert gambar jika ada]

**Feature Importance (jika applicable):**  
[Insert plot feature importance untuk tree-based models]

#### 7.2.3 Model 3 (Deep Learning)

**Metrik:**
```
- Accuracy: 0.89
- Precision: 0.88
- Recall: 0.90
- F1-Score: 0.89
```

**Confusion Matrix / Visualization:**  
[Insert gambar jika ada]

**Training History:**  
[Sudah diinsert di Section 6.3.6]

**Test Set Predictions:**  
[Tampilkan minimal 5 contoh prediksi benar dan salah]

### 7.3 Perbandingan Ketiga Model

**Tabel Perbandingan:**

| Model | Accuracy | Precision | Recall | F1-Score | Training Time | Inference Time |
|-------|----------|-----------|--------|----------|---------------|----------------|
| Baseline (Model 1) | 0.75 | 0.73 | 0.76 | 0.74 | 2s | 0.01s |
| Advanced (Model 2) | 0.85 | 0.84 | 0.86 | 0.85 | 30s | 0.05s |
| Deep Learning (Model 3) | 0.89 | 0.88 | 0.90 | 0.89 | 15min | 0.1s |

**Visualisasi Perbandingan:**  
[Insert bar chart atau plot perbandingan metrik]

### 7.4 Analisis Hasil

**Interpretasi:**

1. **Model Terbaik:**  
   [Sebutkan model mana yang terbaik dan mengapa]

2. **Perbandingan dengan Baseline:**  
   [Jelaskan peningkatan performa dari baseline ke model lainnya]

3. **Trade-off:**  
   [Jelaskan trade-off antara performa vs kompleksitas vs waktu training]

4. **Error Analysis:**  
   [Jelaskan jenis kesalahan yang sering terjadi, kasus yang sulit diprediksi]

5. **Overfitting/Underfitting & Generalization Gap:**  
   [Bandingkan performa train vs validation vs test; analisis apakah model overfitting atau underfitting]

6. **Kesesuaian Inductive Bias:**  
   [Apakah asumsi tiap model (Bab 6.x.2) terbukti sesuai dengan data? Jelaskan dengan bukti hasil]

### 7.5 Umpan Balik Lifecycle (Iterasi L → M → O)

Jelaskan minimal **satu** iterasi perbaikan berdasarkan hasil evaluasi:

| Temuan dari Evaluasi [P] | Tahap yang Diperbaiki | Tindakan | Dampak pada Metrik |
|--------------------------|-----------------------|----------|--------------------|
| [misal: recall kelas minoritas rendah] | [L] data | [misal: class weight / SMOTE] | [ ... ] |
| [misal: gap train-val besar] | [O] optimasi | [misal: tambah dropout, early stopping] | [ ... ] |
| [misal: model terlalu sederhana] | [M] desain | [misal: tambah layer / ganti arsitektur] | [ ... ] |

---

## 8. CONCLUSION

### 8.1 Kesimpulan Utama

**Model Terbaik:**  
[Sebutkan model terbaik berdasarkan evaluasi]

**Alasan:**  
[Jelaskan mengapa model tersebut lebih unggul]

**Pencapaian Goals:**  
[Apakah goals di Section 3.3 tercapai? Jelaskan]

### 8.2 Key Insights

**Insight dari Data:**
- [Insight 1]
- [Insight 2]
- [Insight 3]

**Insight dari Modeling:**
- [Insight 1]
- [Insight 2]

### 8.3 Ringkasan per Tahap Lifecycle

| Tahap | Keputusan Kunci | Pelajaran |
|-------|-----------------|-----------|
| **L** – Learning Problem | [ ... ] | [ ... ] |
| **M** – Model Design | [ ... ] | [ ... ] |
| **O** – Optimization | [ ... ] | [ ... ] |
| **P** – Predict & Evaluate | [ ... ] | [ ... ] |

### 8.4 Kontribusi Proyek

**Manfaat praktis:**  
[Jelaskan bagaimana proyek ini dapat digunakan di dunia nyata]

**Kontribusi terhadap SDGs:**  
[Jelaskan secara jujur dan terukur bagaimana hasil proyek mendukung target SDG yang dipilih (Bab 2.2), serta keterbatasan kontribusinya]

**Pembelajaran yang didapat:**  
[Jelaskan apa yang Anda pelajari dari proyek ini]

---

## 9. FUTURE WORK (Opsional)

Saran pengembangan untuk proyek selanjutnya:
** Centang Sesuai dengan saran anda **

**Data:**
- [ ] Mengumpulkan lebih banyak data
- [ ] Menambah variasi data
- [ ] Feature engineering lebih lanjut

**Model:**
- [ ] Mencoba arsitektur DL yang lebih kompleks
- [ ] Hyperparameter tuning lebih ekstensif
- [ ] Ensemble methods (combining models)
- [ ] Transfer learning dengan model yang lebih besar

**Deployment:**
- [ ] Membuat API (Flask/FastAPI)
- [ ] Membuat web application (Streamlit/Gradio)
- [ ] Containerization dengan Docker
- [ ] Deploy ke cloud (Heroku, GCP, AWS)

**Optimization:**
- [ ] Model compression (pruning, quantization)
- [ ] Improving inference speed
- [ ] Reducing model size

---

## 10. REPRODUCIBILITY (WAJIB)

### 10.1 GitHub Repository

**Link Repository:** [URL GitHub Anda]

**Repository harus berisi:**
- ✅ Notebook Jupyter/Colab dengan hasil running
- ✅ Script Python (jika ada)
- ✅ requirements.txt atau environment.yml
- ✅ README.md yang informatif
- ✅ Folder structure yang terorganisir
- ✅ .gitignore (jangan upload dataset besar)

**Saran struktur folder (mengikuti lifecycle):**
```
project/
├── data/                 # [L] dataset (jangan upload jika besar)
├── notebooks/
│   ├── 01_learning_problem_eda.ipynb      # [L]
│   ├── 02_data_preparation.ipynb          # [L]
│   ├── 03_model_design_baseline_ml.ipynb  # [M]
│   ├── 04_deep_learning_optimization.ipynb# [M+O]
│   └── 05_evaluation_comparison.ipynb     # [P]
├── src/                  # script modular
├── models/               # model tersimpan
├── reports/figures/
├── requirements.txt
└── README.md
```

### 10.2 Environment & Dependencies

**Python Version:** [3.8 / 3.9 / 3.10 / 3.11]

**Main Libraries & Versions:**
```
numpy==1.24.3
pandas==2.0.3
scikit-learn==1.3.0
matplotlib==3.7.2
seaborn==0.12.2

# Deep Learning Framework (pilih salah satu)
tensorflow==2.14.0  # atau
torch==2.1.0        # PyTorch

# Additional libraries (sesuaikan)
xgboost==1.7.6
lightgbm==4.0.0
opencv-python==4.8.0  # untuk computer vision
nltk==3.8.1           # untuk NLP
transformers==4.30.0  # untuk BERT, dll
```

### 10.3 Reproducibility Checklist
- [ ] Random seed ditetapkan (misal 42) di semua library
- [ ] Notebook dapat dijalankan ulang dari awal sampai akhir
- [ ] Test set tidak dipakai saat training/tuning
- [ ] Versi library tercatat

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
| Nama / NIM | [ ... ] |
| Judul ide | [ ... ] |
| SDG & target yang dipilih | [ ... ] |
| Masalah nyata yang diangkat | [ ... ] |
| Tugas ML (Target & jenis tugas) | [ ... ] |
| Objective & metrik utama | [ ... ] |
| Dataset (sumber, URL, ukuran, jenis data) | [ ... ] |
| Rencana tiga model (baseline / advanced / deep learning) | [ ... ] |
| Risiko & pertimbangan etika (bias, privasi) | [ ... ] |
| Referensi awal (minimal 2) | [ ... ] |

**Kriteria persetujuan dosen:**
- [ ] Ide berasal dari mahasiswa dan tidak duplikat
- [ ] Selaras jelas dengan satu SDG dan targetnya
- [ ] Dapat dirumuskan sebagai masalah ML dengan target yang jelas
- [ ] Dataset tersedia, legal/etis digunakan, dan cukup besar
- [ ] Layak untuk tiga model termasuk deep learning dalam 6 minggu
