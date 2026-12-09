# Strategi Penurunan Risiko Kredit Macet Berdasarkan Segmentasi Perilaku Finansial Pelanggan

**Tech Stack & Domain:** <code>Python 3.11+ (diuji 3.14)</code> | <code>Fintech / Credit Risk</code> | <code>K-Means, 3 Model per Segmen (Cluster-then-Predict), Model Global, Global + Kebijakan per Segmen</code>

### Anggota Tim (Data Science IF-A)

| No | Nama | NIM | USN GitHub | Kelas Praktikum |
| :---: | :--- | :---: | :---: | :---:|
| 1 | **Ananda Rizky Setya Nugroho** | `123240070` | Yaboku29 | IF-B |
| 2 | **Fahmi Firdaus** | `123240055` | FahmiFirdaus7 | IF-F |
| 3 | **Nailah Hana Nur'aisyah** | `123240088` | nailahhana | IF-A |
| 4 | **Muhamad Ifsal Fadhillah** | `123240138` | Mesalllnya | IF-F |

### Ringkasan Eksekutif

Baseline proksi NPL portofolio (data uji) adalah **44,1%**. Target penurunan relatif 15% berarti proksi NPL pada nasabah yang disetujui harus **≤ 37,5%**.

* **Global agregat (tanpa guardrail, bukan varian a–d):** threshold `0,99` → approval **83,9%**, proksi NPL jumlah nasabah **33,5%**, proksi NPL berbobot nilai **34,6%**. Di bawah kebijakan ini, Cluster 1 memiliki proksi NPL jumlah **53,4%** dan berbobot nilai **60,9%**, jauh di atas target 37,5%; hasil agregat menyembunyikan risiko segmen rawan.
* **Kebijakan rekomendasi (b), Global + threshold per segmen:** threshold C0 `0,99`, C1 `0,86`, C2 `0,99` → approval **73,7%**, proksi NPL jumlah **25,1%** (1.821 dari 7.241 nasabah disetujui), dan berbobot nilai **27,3%**.

* **Target 15% tidak mengikat pada kebijakan global agregat:** threshold tetap 0,99 untuk target relatif 5%–20%; C0 dan C2 juga tetap 0,99 pada kebijakan per segmen. Yang bekerja pada rentang ini adalah hard rule PD ≥ 0,99 dan pengetatan Cluster 1, bukan target agregat 15% itu sendiri.
* **Perbandingan adil:** varian (a), (b), dan (c) memiliki ROC-AUC/Brier masing-masing 0,962/0,077, 0,962/0,077, dan 0,960/0,079; perbedaan prediksi antara (b) dan (c) kecil tetapi terdeteksi pada paired bootstrap 1.000 resample. Varian (b) memberi approval 73,7% dengan proksi NPL jumlah 25,1%; (c) 74,6% dan 25,9%. Varian (d) dengan fitur klaster one-hot tidak meningkatkan ROC-AUC atau Brier dibanding (a).
* **Rekomendasi:** gunakan satu Model Global untuk skoring dan hasil K-Means hanya sebagai variabel kebijakan. Data uji tidak menunjukkan Model per Segmen lebih akurat; nilai segmentasi ada pada kebijakan dan interpretasi, bukan akurasi.

* **Catatan:** optimasi biaya FN = 3 × FP adalah asumsi ilustratif yang **berbeda** dari target NPL 15%. Keduanya dilaporkan terpisah; lihat Bab 4.4 dan 5.

---

## Struktur Repositori

```text
.
├── dashboard/
│   ├── dashboard.py                    # Aplikasi Streamlit
│   ├── data_dashboard.csv              # Data latih (OOF) + uji, probabilitas terkalibrasi
│   ├── policy_npl_target.csv           # Threshold & capaian untuk target NPL 5%–30%
│   ├── policy_frontier.csv             # Frontier target relatif/absolut, agregat dan per segmen
│   ├── model_metadata.json             # Versi library, threshold, metrik, PSI, nested CV, eksperimen
│   └── requirements.txt                # Dependensi dashboard
├── models/
│   ├── __init__.py                      # Paket artefak dan utilitas model
│   ├── scoring.py                       # Fungsi skor_nasabah(df_baru)
│   └── credit_risk_pipeline.joblib      # Pipeline akhir, dibuat oleh notebook
├── notebook/
│   ├── notebook.ipynb                  # Notebook utama (EDA → modelling → kebijakan NPL)
│   ├── analysis_extensions.py          # Analisis frontier, fairness, sensitivitas, bootstrap, simulasi
│   └── *.png                           # Visualisasi hasil notebook
├── tests/
│   └── test_artifacts.py               # Smoke test, artefak, threshold, dan fungsi skoring
├── data/
│   └── data.csv                        # Dataset mentah (50.000 baris, 20 kolom)
├── requirements.txt                    # Dependensi lengkap proyek
└── README.md
```

---

## 1. Business Understanding

### 1.1 Latar Belakang & Masalah

Kredit macet (*Non-Performing Loan* / NPL) merupakan ancaman terbesar bagi stabilitas institusi keuangan. Kebijakan persetujuan seragam (*one-size-fits-all*) terlalu ketat akan menghilangkan peluang bisnis, sedangkan terlalu longgar memicu gagal bayar massal. Proyek ini membangun sistem mitigasi risiko dua tahap:

1. **Segmentasi Perilaku:** Mengelompokkan nasabah dengan K-Means berdasarkan profil demografi dan keuangan.
2. **Prediksi Risiko:** Membandingkan Model per Segmen (Cluster-then-Predict) dengan satu Model Global; hasil klaster juga diuji sebagai variabel kebijakan.

Tahap akhir proyek tidak berhenti pada metrik klasifikasi. Notebook menghitung **kebijakan threshold yang secara eksplisit mengejar target penurunan NPL 15%**, beserta konsekuensinya terhadap *approval rate*.

### 1.2 Pertanyaan Bisnis

1. Karakteristik finansial dan demografi apa yang paling membedakan nasabah macet dan lancar?
2. Bagaimana memetakan nasabah ke segmen perilaku yang bermakna secara bisnis?
3. Apakah Model per Segmen (Cluster-then-Predict) lebih baik daripada satu Model Global?
4. Kebijakan threshold, limit, bunga, dan tenor apa yang tepat untuk tiap segmen agar target NPL tercapai?

### 1.3 Tujuan Bisnis & Definisi Metrik

* **Target bisnis:** menurunkan proksi NPL **minimal 15% secara relatif** dari baseline portofolio.
* **Proksi NPL (bad rate nasabah disetujui)** = proporsi nasabah macet di antara pengajuan yang disetujui; ini bukan definisi NPL perbankan berbasis nilai eksposur atau tunggakan 90+ hari.
* **Proksi NPL berbobot nilai** = `sum(jumlah_pinjaman × macet) / sum(jumlah_pinjaman)` pada nasabah yang disetujui.
* **Baseline proksi NPL** = bad rate seluruh nasabah (setujui semua).
* **Target 15%** berarti `proksi_NPL_kebijakan ≤ 0,85 × proksi_NPL_baseline`.
* **Approval rate** = persentase nasabah yang tetap disetujui.
* **Metrik teknis:** Recall (Macet) untuk menekan False Negative, didukung Precision, F1, ROC-AUC, PR-AUC, dan Brier score.
* **Metrik clustering:** Silhouette Score dan Inertia (Elbow).

> **Penting:** threshold "biaya optimal" dengan asumsi **FN = 3 × FP** bersifat ilustratif dan **tidak otomatis sama** dengan threshold yang memenuhi target NPL 15%. Keduanya dilaporkan terpisah di notebook dan dashboard.

---

## 2. Struktur Dataset & Kamus Data

Dataset berasal dari Kaggle: [Faisal Surya Saputra (2025) - Dataset Klasifikasi Status Pinjaman](https://www.kaggle.com/datasets/faisalwp/dataset-klasifikasi-status-pinjaman).

| No | Nama Kolom | Tipe Data | Deskripsi & Makna Bisnis |
| :---: | :--- | :---: | :--- |
| 1 | `id_pelanggan` | String | ID unik nasabah (dihapus sebelum modelling). |
| 2 | `usia` | Numerik | Usia saat pengajuan (tahun). |
| 3 | `status_pekerjaan` | Kategorikal | Status kepegawaian. |
| 4 | `lama_bekerja_tahun` | Numerik | Pengalaman kerja (tahun). |
| 5 | `pendapatan_tahunan` | Numerik | Penghasilan kotor tahunan. |
| 6 | `skor_kredit` | Numerik | Skor kredit FICO 300–850. |
| 7 | `lama_riwayat_kredit_tahun` | Numerik | Durasi riwayat kredit (tahun). |
| 8 | `aset_tabungan` | Numerik | Saldo simpanan likuid. |
| 9 | `hutang_saat_ini` | Numerik | Total utang aktif. |
| 10 | `gagal_bayar_tercatat` | Biner | Riwayat gagal bayar (1 = Ya). |
| 11 | `tunggakan_2thn_terakhir` | Numerik | Frekuensi keterlambatan 2 tahun terakhir. |
| 12 | `catatan_negatif` | Biner | Catatan reputasi keuangan buruk (1 = Ada). |
| 13 | `tipe_produk` | Kategorikal | Instrumen pembiayaan. |
| 14 | `tujuan_pinjaman` | Kategorikal | Keperluan pinjaman. |
| 15 | `jumlah_pinjaman` | Numerik | Pokok pinjaman yang diajukan. |
| 16 | `suku_bunga` | Numerik | Suku bunga tahunan (%). |
| 17 | `rasio_hutang_terhadap_pendapatan` | Numerik | Debt-to-Income (DTI). |
| 18 | `rasio_pinjaman_terhadap_pendapatan` | Numerik | Loan-to-Income (LTI). |
| 19 | `rasio_pembayaran_terhadap_pendapatan` | Numerik | Payment-to-Income (PTI). |
| 20 | `status_pinjaman` | Biner | Target: `1 = Lancar` (55,0%), `0 = Macet` (45,0%). Dibalik menjadi `1 = Macet` untuk klasifikasi. |

---

## 3. Data Cleaning, Feature Engineering & Preprocessing

### 3.1 Data Cleaning & Validasi Domain

1. **Eliminasi kolom ID & whitespace:** `id_pelanggan` dihapus; spasi kategorikal dirapikan.
2. **Validasi aturan domain:** membuang **869 baris** yang melanggar logika, seluruhnya karena kolom biner/target bukan 0/1. Pemeriksaan lain (nilai negatif, usia 17–100, skor kredit 300–850, lama bekerja > usia − 15) tidak menemukan pelanggaran. Ukuran bersih: **49.131 baris**.
3. **Imputasi setelah split (bukan sebelum):** setelah cleaning tersisa 146 `usia` dan 151 `status_pekerjaan` yang kosong (251 di data latih). `usia` diimputasi median per `status_pekerjaan`; `status_pekerjaan` diimputasi modus. **Median/modus hanya dipelajari dari data latih**, lalu diterapkan ke data uji. Ini mencegah *imputation leakage*.

### 3.2 Feature Engineering

* **`rasio_tabungan_terhadap_pinjaman`:** `aset_tabungan / (jumlah_pinjaman + 1)` — bantalan likuiditas.
* **`beban_finansial_total`:** `DTI + LTI` — eksposur leverage total terhadap pendapatan.

### 3.3 Train-Test Split, Outlier, dan Preprocessing

* **Split:** 80:20 stratified pada target, `random_state=42` → 39.304 latih / 9.827 uji.
* **Capping IQR:** batas Q1/Q3 hanya dihitung dari data latih untuk `pendapatan_tahunan`, `aset_tabungan`, `hutang_saat_ini`, `skor_kredit`, `rasio_tabungan_terhadap_pinjaman`, dan `beban_finansial_total`.
* **Transformasi:** `StandardScaler` untuk numerik kontinu, `OneHotEncoder(drop='first')` untuk kategorikal, `passthrough` untuk biner.

### 3.4 Feature Selection

Konsensus tiga metode:

1. **Penyaringan multikolinearitas** `|r| > 0.85` menghapus:
   * `rasio_pinjaman_terhadap_pendapatan` (r = 1.000 dengan PTI),
   * `rasio_pembayaran_terhadap_pendapatan` (r = 0.946 dengan `beban_finansial_total`).
2. **Voting:** Mutual Information, Random Forest Importance, dan RFE Logistic Regression.
3. **Keputusan:** 14 fitur dengan minimal 2 suara.

Fitur terpilih: `skor_kredit`, `rasio_hutang_terhadap_pendapatan`, `beban_finansial_total`, `suku_bunga`, `lama_riwayat_kredit_tahun`, `gagal_bayar_tercatat`, `tunggakan_2thn_terakhir`, `usia`, `lama_bekerja_tahun`, `rasio_tabungan_terhadap_pinjaman`, `pendapatan_tahunan`, `aset_tabungan`, `tujuan_pinjaman_Konsolidasi Hutang`, `catatan_negatif`.

---

## 4. Pemodelan & Hasil Evaluasi

> Backend dikunci ke Random Forest (`random_state=42`) agar hasil dapat direproduksi. Versi library yang diuji tercatat di `dashboard/model_metadata.json`.

### 4.1 Segmentasi Nasabah (K-Means)

K = 3 dipilih berdasarkan Elbow/Silhouette dan kebermaknaan bisnis. **Silhouette K=3 hanya 0.150** (K=2: 0.197; K=4–6: 0.112–0.118), sehingga struktur klaster lemah dan segmen saling tumpang tindih. Segmentasi dipakai sebagai **alat kebijakan**, bukan bukti segmen alami yang terpisah sempurna.

> **Label klaster dikanonikalisasi.** K-Means memberi nomor klaster secara arbitrer. Setelah model di-fit, notebook menetapkan ulang label secara deterministik: klaster dengan default rate tertinggi menjadi **Cluster 1 (High Risk)**, lalu di antara dua sisanya klaster dengan rata-rata aset tabungan tertinggi menjadi **Cluster 2 (Mapan)**, dan sisanya **Cluster 0 (Menengah)**. Tanpa langkah ini, nomor klaster dapat bertukar setiap kali pipeline berubah.

| Segmen | % Nasabah Latih | Tingkat Macet (Latih / Uji) | Usia | Skor Kredit | Suku Bunga | Riwayat Kredit | Aset Tabungan |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cluster 1 (Rawan / High Risk)** | 45,6% | **65,1% / 65,0%** | 26,7 | 610,5 | 16,9% | 3,7 thn | 490 |
| **Cluster 0 (Menengah / Standar)** | 32,0% | 26,3% / 26,3% | 42,1 | 682,9 | 13,5% | 10,3 thn | 964 |
| **Cluster 2 (Mapan / Established)** | 22,4% | 26,9% / 26,4% | 42,0 | 660,5 | 15,2% | 14,4 thn | 13.743 |

**Cluster 2 tidak diberi label "Low Risk".** Default rate-nya setara Cluster 0 (26,9% vs 26,3% latih; 26,4% vs 26,3% uji). Label "Mapan" menggambarkan profil aset dan riwayat kredit yang lebih kuat, **bukan** risiko yang lebih rendah.

### 4.2 Evaluasi Model (Data Uji, Threshold 0.50, Sebelum Kalibrasi)

| Model / Segmen | n Uji | Default Rate Uji | Precision (Macet) | Recall (Macet) | F1 | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cluster 1 (High Risk)** | 4.514 | 0.650 | 0.933 | 0.821 | 0.873 | 0.934 | 0.965 |
| **Cluster 0 (Menengah)** | 3.128 | 0.263 | 0.735 | 0.874 | 0.798 | 0.955 | 0.908 |
| **Cluster 2 (Mapan)** | 2.185 | 0.264 | 0.767 | 0.877 | 0.818 | 0.963 | 0.919 |
| **Model per Segmen (gabungan)** | 9.827 | 0.441 | 0.861 | 0.838 | 0.850 | 0.946 | 0.940 |
| **Model Global** | 9.827 | 0.441 | 0.859 | 0.876 | 0.867 | 0.956 | 0.948 |

Dari akurasi murni, Model Global lebih baik daripada Model per Segmen pada metrik agregat awal. Nilai segmentasi ada pada interpretasi segmen dan kebijakan terdiferensiasi, bukan klaim akurasi yang lebih tinggi.

Jumlah komponen pemodelan inti adalah **1 K-Means + 3 Random Forest per segmen + 1 Random Forest global = 5 model**. Kalibrator isotonic menyertai setiap Random Forest sebagai komponen tambahan untuk mengubah skor menjadi probabilitas yang lebih layak ditafsirkan; kalibrator bukan model terpisah.

Istilah **Model per Segmen (Cluster-then-Predict)** merujuk pada tiga Random Forest terpisah; **Model Global** merujuk pada satu Random Forest. Pemakaian skor Model Global dengan threshold berbeda per klaster disebut **Global + Kebijakan per Segmen**.

### 4.3 Kalibrasi Probabilitas

Random Forest dengan `class_weight='balanced'` mengoptimasi ranking, bukan kalibrasi. Notebook menambahkan **isotonic regression** yang di-fit pada prediksi **out-of-fold data latih** per segmen dan global. Data uji tidak dipakai untuk fitting.

Kalibrasi tidak mengubah ROC-AUC (ranking tetap), tetapi:
* membuat skor layak ditafsirkan sebagai probabilitas macet,
* mengubah nilai threshold optimal,
* memperbaiki Brier score dan reliability curve (lihat `notebook/reliability_curve.png`).

Semua threshold pada Bab 8 dan dashboard memakai probabilitas **terkalibrasi**.

### 4.4 Hasil Akhir pada Data Uji

Tabel berikut memakai probabilitas terkalibrasi dan threshold yang dipilih dari OOF data latih. Semua kolom NPL pada tabel ini adalah **proksi NPL (bad rate nasabah disetujui)**; penurunan dihitung relatif terhadap baseline uji. `Biaya/1000` (tidak ditampilkan) memakai asumsi ilustratif FN = 3 × FP.

| Skenario (data uji) | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier | Approval | Proksi NPL jumlah | Penurunan proksi |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Model per Segmen terkalibrasi (thr 0.50) | 0.886 | 0.855 | 0.870 | 0.960 | 0.952 | 0.079 | 57.5% | 11.1% | 74.7% |
| Model per Segmen terkalibrasi + biaya per segmen | 0.801 | 0.934 | 0.862 | 0.960 | 0.952 | 0.079 | 48.5% | 6.0% | 86.4% |
| Model per Segmen terkalibrasi + target NPL 15% per segmen | 0.978 | 0.562 | 0.714 | 0.960 | 0.952 | 0.079 | 74.6% | 25.9% | 41.3% |
| Model Global terkalibrasi (thr 0.50) | 0.880 | 0.877 | 0.878 | 0.962 | 0.953 | 0.077 | 56.0% | 9.7% | 78.0% |
| Model Global terkalibrasi + biaya | 0.795 | 0.941 | 0.862 | 0.962 | 0.953 | 0.077 | 47.8% | 5.4% | 87.7% |
| Model Global terkalibrasi + target NPL 15% | 0.996 | 0.363 | 0.532 | 0.962 | 0.953 | 0.077 | 83.9% | 33.5% | 24.1% |

#### Perbandingan adil model dan kebijakan

Varian (a)–(d) memakai probabilitas terkalibrasi, hard rule PD ≥ 0,99, aturan bisnis yang sama, guardrail per klaster, dan threshold hasil OOF data latih. Target 15% pada tabel ini merupakan penurunan **relatif** dari baseline proksi NPL. (a) memakai satu threshold Model Global (0,86); (b) Model Global dengan threshold per klaster; (c) Model per Segmen dengan threshold per klaster. (d) menambah label klaster one-hot sebagai fitur pada Model Global dan dibandingkan dengan (a). Data uji hanya untuk evaluasi.

| Varian | Threshold OOF | Disetujui (bad) | Approval | Proksi NPL jumlah | Proksi NPL berbobot nilai | Penurunan proksi jumlah | ROC-AUC | Brier |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| (a) Model Global + satu threshold | 0,86 | 6.874 (1.469) | 70,0% | 21,4% | 22,7% | 51,6% | 0,962 | 0,077 |
| (b) Model Global + threshold per segmen **(rekomendasi)** | C0 0,99 / C1 0,86 / C2 0,99 | 7.241 (1.821) | 73,7% | 25,1% | 27,3% | 43,0% | 0,962 | 0,077 |
| (c) Model per Segmen + threshold per segmen | C0 0,99 / C1 0,86 / C2 0,99 | 7.335 (1.898) | 74,6% | 25,9% | 27,6% | 41,3% | 0,960 | 0,079 |
| (d) Model Global + fitur klaster one-hot | Sama dengan (a) | 6.836 (1.429) | 69,6% | 20,9% | 22,1% | 52,6% | 0,961 | 0,077 |

Angka dalam tanda kurung pada kolom jumlah adalah nasabah macet yang disetujui; penyebutnya jumlah seluruh nasabah disetujui. Varian (a) dan (b) memakai skor Model Global yang sama, sehingga ROC-AUC dan Brier sama; perbedaan hasil operasional berasal dari kebijakan threshold. Dibanding (a), fitur klaster pada (d) mengubah ROC-AUC sebesar **−0,00037** dan Brier **+0,00018**, jadi tidak meningkatkan kedua metrik.

Paired bootstrap (1.000 resample, delta A−B; approval dan NPL dalam poin persentase):

| Pasangan | Metrik | Delta rata-rata | CI 95% | p bootstrap |
| :--- | :--- | ---: | :---: | ---: |
| (a) − (b) | ROC-AUC | 0,00000 | [0,00000; 0,00000] | 1,000 |
| (a) − (b) | Brier | 0,00000 | [0,00000; 0,00000] | 1,000 |
| (a) − (b) | Approval | −3,73 | [−4,09; −3,35] | < 0,002 |
| (a) − (b) | Proksi NPL jumlah | −3,77 | [−4,16; −3,38] | < 0,002 |
| (a) − (c) | ROC-AUC | +0,00212 | [+0,00104; +0,00326] | < 0,002 |
| (a) − (c) | Brier | −0,00216 | [−0,00344; −0,00085] | 0,004 |
| (a) − (c) | Approval | −4,70 | [−5,21; −4,20] | < 0,002 |
| (a) − (c) | Proksi NPL jumlah | −4,51 | [−5,04; −3,98] | < 0,002 |
| (b) − (c) | ROC-AUC | +0,00214 | [+0,00098; +0,00332] | < 0,002 |
| (b) − (c) | Brier | −0,00217 | [−0,00355; −0,00081] | < 0,002 |
| (b) − (c) | Approval | −0,96 | [−1,38; −0,55] | < 0,002 |
| (b) − (c) | Proksi NPL jumlah | −0,74 | [−1,15; −0,34] | < 0,002 |

Semua p bootstrap yang mencapai resolusi minimum 1.000 resample dilaporkan sebagai **< 0,002**, bukan 0,002 tepat. CI ROC-AUC dan Brier untuk (b) versus (c) menunjukkan perbedaan yang signifikan secara statistik tetapi kecil secara praktis; Model Global sedikit lebih baik. Selisih approval/proksi NPL terutama merefleksikan kebijakan threshold, bukan akurasi model.

#### Kebijakan global agregat dan subsidi silang

**Global agregat tanpa guardrail** (threshold 0,99; bukan varian (a)) mencapai approval uji 83,9%, tetapi menyembunyikan variasi berikut. Proksi NPL berbobot nilai menimbang besarnya pinjaman nasabah macet yang disetujui.

| Klaster | Jumlah uji | Approval | Proksi NPL jumlah | Proksi NPL berbobot nilai | Default rate segmen |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Cluster 0 | 3.128 | 91,59% | 19,55% | 21,64% | 26,31% |
| Cluster 1 | 4.514 | 74,75% | **53,41%** | **60,85%** | 65,04% |
| Cluster 2 | 2.185 | 91,85% | 19,83% | 23,38% | 26,36% |

Proksi NPL Cluster 1 berada di atas target absolut 37,5%, sementara Cluster 0 dan 2 berada di bawahnya. Ini menunjukkan subsidi silang pada angka agregat; tabel ini adalah referensi kebijakan terpisah, bukan varian (a) yang memakai guardrail seragam.

---

## 5. Kebijakan Target Proksi NPL 15%

Target 15% **bukan** angka bad rate absolut 15%. Target ini adalah penurunan relatif: jika baseline proksi NPL 44,1%, maka target kebijakan adalah proksi NPL pada nasabah disetujui ≤ 37,5%.

Notebook memilih threshold dari OOF data latih untuk memaksimalkan approval rate sambil memenuhi target proksi NPL, dengan dua aturan bisnis:

1. **Hard rule:** nasabah dengan probabilitas macet terkalibrasi di atas atau sama dengan batas otomatis ditolak. Batas utama 0,99; sensitivitas terhadap 0,95 dan 0,97 ditampilkan di bawah.
2. **Guardrail per segmen:** proksi NPL jumlah nasabah yang disetujui di setiap klaster harus ≤ target. Ini mencegah segmen aman "mensubsidi" segmen rawan.

Frontier berikut memisahkan kebijakan **Global agregat** (tanpa guardrail per klaster) dari **Global per segmen** (guardrail untuk setiap klaster). Threshold, approval, dan kedua proksi dihitung dengan probabilitas Model Global; hasil data uji hanya dipakai untuk evaluasi. Kolom efisiensi adalah poin approval yang hilang per satu poin persentase penurunan proksi NPL jumlah relatif terhadap baseline. Nilai selengkapnya juga tersedia di `dashboard/policy_frontier.csv`.

### 5.1 Frontier target penurunan relatif

| Target relatif | Kebijakan | Threshold OOF C0/C1/C2 | Approval % | Proksi jumlah % | Proksi nilai % | Approval hilang/poin turun | Mengikat? |
|---:|---|---|---:|---:|---:|---:|:---:|
| 5% | Agregat | 0,99 | 83,91 | 33,47 | 34,62 | 1,51 | Tidak |
| 5% | Per segmen | 0,99/0,91/0,99 | 76,18 | 27,18 | 29,15 | 1,41 | Ya |
| 10% | Agregat | 0,99 | 83,91 | 33,47 | 34,62 | 1,51 | Tidak |
| 10% | Per segmen | 0,99/0,86/0,99 | 73,68 | 25,15 | 27,35 | 1,39 | Ya |
| 15% | Agregat | 0,99 | 83,91 | 33,47 | 34,62 | 1,51 | Tidak |
| 15% | Per segmen | 0,99/0,86/0,99 | 73,68 | 25,15 | 27,35 | 1,39 | Ya |
| 20% | Agregat | 0,99 | 83,91 | 33,47 | 34,62 | 1,51 | Tidak |
| 20% | Per segmen | 0,99/0,82/0,99 | 72,34 | 23,93 | 26,20 | 1,37 | Ya |
| 25% | Agregat | 0,98 | 80,80 | 30,98 | 32,32 | 1,46 | Ya |
| 25% | Per segmen | 0,99/0,76/0,99 | 70,33 | 22,37 | 24,74 | 1,36 | Ya |
| 30% | Agregat | 0,95 | 77,50 | 28,14 | 29,58 | 1,41 | Ya |
| 30% | Per segmen | 0,99/0,76/0,99 | 70,33 | 22,37 | 24,74 | 1,36 | Ya |
| 35% | Agregat | 0,94 | 75,44 | 26,35 | 27,61 | 1,38 | Ya |
| 35% | Per segmen | 0,99/0,75/0,99 | 69,63 | 21,85 | 24,27 | 1,36 | Ya |
| 40% | Agregat | 0,91 | 73,24 | 24,34 | 25,62 | 1,35 | Ya |
| 40% | Per segmen | 0,99/0,67/0,99 | 68,21 | 20,96 | 23,60 | 1,37 | Ya |
| 45% | Agregat | 0,88 | 69,95 | 21,37 | 22,70 | 1,32 | Ya |
| 45% | Per segmen | 0,99/0,62/0,99 | 67,33 | 20,54 | 23,20 | 1,39 | Ya |
| 50% | Agregat | 0,85 | 69,51 | 20,93 | 22,22 | 1,32 | Ya |
| 50% | Per segmen | 0,99/0,57/0,99 | 66,83 | 20,28 | 23,03 | 1,39 | Ya |
| 55% | Agregat | 0,79 | 64,90 | 16,57 | 17,41 | 1,27 | Ya |
| 55% | Per segmen | 0,98/0,51/0,98 | 64,19 | 18,25 | 21,18 | 1,38 | Ya |
| 60% | Agregat | 0,75 | 63,77 | 15,53 | 16,13 | 1,27 | Ya |
| 60% | Per segmen | 0,94/0,51/0,95 | 63,12 | 16,91 | 19,46 | 1,36 | Ya |

Untuk kebijakan agregat, target mulai mengikat pada penurunan relatif **25%**; di rentang 5%–20% threshold selalu 0,99. Pada kebijakan per segmen, guardrail sudah mengikat pada titik terendah 5% karena threshold C1 turun menjadi 0,91; C0 dan C2 tetap 0,99 hingga target lebih ketat. Maka target 15% tidak mengikat bagi kebijakan agregat, sedangkan hard rule dan pengetatan Cluster 1 adalah batas operasional.

### 5.2 Frontier target absolut

Kolom threshold pada kebijakan per segmen berurutan C0/C1/C2. Target absolut mulai mengikat di seluruh rentang yang diuji.

| Target absolut | Kebijakan | Threshold OOF C0/C1/C2 | Approval % | Proksi jumlah % | Proksi nilai % | Approval hilang/poin turun | Mengikat? |
|---:|---|---|---:|---:|---:|---:|:---:|
| 30% | Agregat | 0,95 | 77,50 | 28,14 | 29,58 | 1,41 | Ya |
| 30% | Per segmen | 0,99/0,75/0,99 | 69,63 | 21,85 | 24,27 | 1,36 | Ya |
| 25% | Agregat | 0,90 | 72,35 | 23,60 | 24,92 | 1,35 | Ya |
| 25% | Per segmen | 0,99/0,67/0,99 | 68,21 | 20,96 | 23,60 | 1,37 | Ya |
| 20% | Agregat | 0,79 | 64,90 | 16,57 | 17,41 | 1,27 | Ya |
| 20% | Per segmen | 0,98/0,51/0,98 | 64,19 | 18,25 | 21,18 | 1,38 | Ya |
| 15% | Agregat | 0,68 | 61,59 | 13,81 | 14,47 | 1,27 | Ya |
| 15% | Per segmen | 0,83/0,46/0,86 | 60,06 | 13,86 | 16,08 | 1,32 | Ya |

Semakin ketat target, approval menurun. Nilai proksi berbobot nilai tidak selalu bergerak seiring proksi jumlah karena besaran pinjaman nasabah berbeda. Pada frontier target absolut, beberapa titik per segmen menunjukkan proksi jumlah di bawah target sementara proksi berbobot nilai dapat lebih tinggi; guardrail di eksperimen ini memang ditetapkan pada proksi jumlah nasabah.

### 5.3 Sensitivitas guardrail dan hard rule

Bootstrap 1.000 resample pada proksi NPL jumlah nasabah yang disetujui di bawah kebijakan (b):

| Klaster | Disetujui / uji | Proksi NPL jumlah | CI 95% bootstrap |
|---|---:|---:|---:|
| C0 | 2.865 / 3.128 | 19,55% | [18,05%; 21,03%] |
| C1 | 2.369 / 4.514 | 36,43% | [34,49%; 38,36%] |
| C2 | 2.007 / 2.185 | 19,83% | [17,90%; 21,47%] |

CI C1 mencakup ambang target relatif 15% (37,50% dari baseline), sehingga hasil titik holdout tidak meniadakan ketidakpastian. Jika target diperketat dengan buffer 2,5 poin persentase, threshold C1 dari OOF berubah dari 0,86 menjadi 0,82; approval turun dari 73,68% menjadi 72,34%, proksi NPL jumlah dari 25,15% menjadi 23,93%, dan proksi berbobot nilai dari 27,35% menjadi 26,20%.

| Hard rule PD ≥ | Jumlah / persen nasabah uji dengan PD ≥ batas | Kebijakan | Threshold OOF kebijakan | Approval | Proksi NPL jumlah | Proksi NPL berbobot nilai |
|---:|---:|---|---|---:|---:|---:|
| 0,95 | 2.211 / 22,50% | Global agregat | 0,95 | 77,50% | 28,14% | 29,58% |
| 0,95 | 2.211 / 22,50% | Global + kebijakan per segmen (b) | 0,95/0,86/0,95 | 71,99% | 23,40% | 25,34% |
| 0,97 | 1.935 / 19,69% | Global agregat | 0,97 | 80,31% | 30,56% | 31,93% |
| 0,97 | 1.935 / 19,69% | Global + kebijakan per segmen (b) | 0,96/0,86/0,96 | 72,63% | 24,06% | 26,17% |
| 0,99 | 1.581 / 16,09% | Global agregat | 0,99 | 83,91% | 33,47% | 34,62% |
| 0,99 | 1.581 / 16,09% | Global + kebijakan per segmen (b) | 0,99/0,86/0,99 | 73,68% | 25,15% | 27,35% |

Sensitivitas ini memperlihatkan bahwa hard rule yang lebih ketat menurunkan approval dan proksi bad rate pada kedua kebijakan. Untuk kebijakan (b), threshold C1 tetap dibatasi guardrail, sedangkan batas C0/C2 berubah mengikuti batas hard rule.

### 5.4 Simulasi finansial — ASUMSI ILUSTRATIF, bukan target NPL

Eksposur diasumsikan sebesar `jumlah_pinjaman`; expected loss dihitung sebagai eksposur × probabilitas macet terkalibrasi × LGD. Pendapatan bunga ilustratif dihitung dari pokok × `suku_bunga` tahunan × tenor/12, untuk tenor 6–24 bulan dan skenario LGD 30%/45%/70%. Rentang berikut adalah minimum–maksimum lintas kombinasi asumsi pada data uji, bukan proyeksi laba riil atau target proksi NPL. Satuan mengikuti nilai `jumlah_pinjaman` dataset.

| Kebijakan | Expected loss (rentang) | Laba bersih ilustratif (rentang) |
|---|---:|---:|
| Global agregat tanpa guardrail | 27.636.840–64.485.959 | −44.279.349–53.189.600 |
| (a) Model Global + satu threshold | 15.013.065–35.030.485 | −18.575.455–50.807.054 |
| (b) Model Global + threshold per segmen | 19.268.132–44.958.976 | −27.306.614–51.341.315 |
| (c) Model per Segmen + threshold per segmen | 19.989.389–46.641.907 | −28.872.442–51.088.472 |

Rentang yang lebar dan laba bersih negatif pada beberapa skenario menegaskan bahwa keputusan bisnis memerlukan biaya dana, recovery, biaya operasional, serta parameter institusi yang sesungguhnya.

---

## 6. Validasi Robustness

* **Nested CV (3-fold):** ROC-AUC Model per Segmen dan Model Global dihitung ulang di setiap fold; hasil aktual dicatat pada tabel Bab 6.

| Fitur | PSI latih vs uji | Status |
| :--- | :---: | :---: |
| skor_kredit | 0.0018 | Stabil |
| pendapatan_tahunan | 0.0004 | Stabil |
| rasio_hutang_terhadap_pendapatan | 0.0011 | Stabil |
| suku_bunga | 0.0023 | Stabil |
| jumlah_pinjaman | 0.0006 | Stabil |
| usia | 0.0010 | Stabil |

* **Bootstrap CI & paired bootstrap:** delta adalah rata-rata selisih bootstrap, bukan titik tengah CI. CI 95% mengukur ketidakpastian; signifikansi statistik dibedakan dari dampak praktis.
* **Fairness deskriptif:** approval rate dan proksi NPL ditampilkan untuk kelompok usia di dalam tiap klaster serta untuk status pekerjaan. Ini audit deskriptif, bukan uji kepatuhan hukum.
* **PSI (Population Stability Index):** memantau pergeseran distribusi fitur antara latih dan uji. Ambang umum: <0,10 stabil; 0,10–0,25 pantau; >0,25 bergeser.
* **Stabilitas klaster:** Adjusted Rand Index (ARI) antar-seed K-Means. ARI tinggi berarti partisi stabil terhadap seed; tidak berarti segmen terpisah dengan baik. Silhouette tetap rendah.
* **Nested CV:** seleksi fitur, scaling, capping, dan clustering di-fit ulang di setiap fold untuk mengukur *optimism bias* yang tidak tertangkap CV biasa.

**Hasil paired bootstrap dan interpretasi:** perbandingan (a)–(c) pada tabel Bab 4.4 menggunakan 1.000 resample berpasangan. Untuk (a) versus (c), delta ROC-AUC adalah +0,00212 (CI 95% +0,00104 hingga +0,00326) dan delta Brier −0,00216 (CI −0,00344 hingga −0,00085): perbedaannya terdeteksi secara statistik, tetapi kecil secara praktis. Perbedaan approval dan NPL yang lebih besar terutama menunjukkan efek kebijakan threshold, bukan bukti bahwa Model per Segmen lebih akurat.

**Fairness usia** (kebijakan (b), Model Global + threshold per segmen):

| Klaster | Kelompok usia | n | Approval | Proksi NPL jumlah |
| :--- | :--- | ---: | ---: | ---: |
| 0 | <30 | 177 | 90,4% | 16,9% |
| 0 | 30–44 | 1.803 | 91,3% | 20,5% |
| 0 | 45–59 | 1.058 | 91,8% | 18,5% |
| 0 | 60+ | 90 | 96,7% | 17,2% |
| 1 | <30 | 2.977 | 51,0% | 36,1% |
| 1 | 30–44 | 1.458 | 55,1% | 36,7% |
| 1 | 45–59 | 79 | 60,8% | 41,7% |
| 1 | 60+ | 0 | — | — |
| 2 | <30 | 168 | 92,9% | 34,6% |
| 2 | 30–44 | 1.226 | 91,1% | 21,5% |
| 2 | 45–59 | 721 | 92,8% | 14,9% |
| 2 | 60+ | 70 | 92,9% | 6,2% |

| Perbandingan approval | n kelompok <30 | n kelompok pembanding | Approval <30 | Approval pembanding | Selisih |
|---|---:|---:|---:|---:|---:|
| Agregat aktual: <30 vs 60+ | 3.322 | 160 | 55,21% | 95,00% | −39,79 pp |
| Standardisasi langsung: <30 dengan bobot klaster nasabah 60+ vs 60+ aktual | — | — | 91,47% | 95,00% | −3,53 pp |

Standardisasi langsung memberi bobot approval <30 pada komposisi klaster kelompok 60+ (C0 56,25%; C2 43,75%; C1 tidak memiliki nasabah usia 60+). Ini mengurangi kesenjangan agregat, tetapi tidak menunjukkan bahwa disparitas hanya berasal dari komposisi klaster. Perbandingan <30 dengan 45+ **di dalam** klaster memperlihatkan selisih approval C0 −1,76 pp, C1 −9,77 pp, dan C2 +0,06 pp. Gradien usia tetap jelas di C1; jumlah kelompok 45+ di C1 hanya 79 dan tidak ada nasabah C1 berusia 60+, sehingga interpretasi tetap deskriptif dan ketidakpastian perlu diperhatikan.

**Fairness menurut status pekerjaan:**

| Status pekerjaan | n | Approval | Proksi NPL jumlah |
| :--- | ---: | ---: | ---: |
| Bekerja | 6.866 | 73,5% | 25,7% |
| Mahasiswa | 961 | 74,2% | 23,4% |
| Wiraswasta | 2.000 | 74,2% | 24,1% |

**Stabilitas dan generalisasi:** ARI K-Means antar-seed rata-rata **0,999** (minimum 0,997; maksimum 1,000). ARI tinggi berarti partisi stabil terhadap seed, bukan berarti klaster terpisah baik. Pada nested CV 3-fold, ROC-AUC rata-rata Model per Segmen **0,9463 ± 0,0023**, sedangkan Model Global **0,9550 ± 0,0017**.

**Sensitivitas `suku_bunga`:** setelah Model Global dilatih ulang tanpa fitur ini, ROC-AUC berubah dari **0,96167** menjadi **0,95967** (delta −0,00200) dan Brier dari **0,07700** menjadi **0,07888** (delta +0,00188). Dalam uji sensitivitas K-Means yang berbeda, model clustering dilatih ulang tanpa `suku_bunga`: ARI terhadap klaster asli pada data latih **0,7958**, silhouette **0,1671**, dan default rate pada data uji untuk klaster baru C0 **27,30%** (n=2.989), C1 **63,28%** (n=4.649), C2 **26,36%** (n=2.189). Komposisi klaster klasifikasi tanpa fitur bunga dipertahankan tetap; nilai ARI di atas berasal dari clustering ulang.

---

## 7. Keputusan Bisnis & Rekomendasi Manajerial

> Threshold di bawah mengacu pada kebijakan rekomendasi **(b), Global + Kebijakan per Segmen**, untuk target penurunan relatif proksi NPL 15% (probabilitas Model Global terkalibrasi). Nilai pastinya tersedia di `dashboard/model_metadata.json`.

1. **Cluster 1 (High Risk / Rawan):**
   * Threshold pada kebijakan per segmen lebih ketat daripada segmen lain; verifikasi manual diprioritaskan di sekitar threshold.
   * Batasi plafon baru, tenor pendek 6–12 bulan, dan terapkan *risk-based pricing*.
   * Wajibkan agunan likuid atau penjamin.
2. **Cluster 0 (Menengah / Standar):**
   * Jaga rasio cicilan terhadap pendapatan (PTI) < 25%.
   * Notifikasi H-3 jatuh tempo dan opsi restrukturisasi tenor.
   * Jangan mengetatkan berlebihan: segmen ini relatif aman dan menyumbang nasabah baik.
3. **Cluster 2 (Mapan / Established):**
   * Persetujuan cepat **hanya** untuk nasabah dengan probabilitas macet rendah, bukan seluruh segmen.
   * Jangan melonggarkan threshold hanya karena label "Mapan".
   * Plafon lebih tinggi dan insentif bunga untuk nasabah yang benar-benar lolos kriteria risiko.

**Batas kepercayaan:** rekomendasi bersifat asosiatif, bukan kausal. Perubahan limit, bunga, atau tenor dapat mengubah perilaku nasabah. Validasi kebijakan memerlukan uji terkontrol dan pemantauan drift.

**Batas penerapan:** `suku_bunga` mungkin telah ditetapkan berdasarkan risiko; disparitas approval usia perlu dipantau; baseline NPL data sintetis sekitar 44% tinggi; data tidak mendukung validasi out-of-time; dan rasio biaya tetap ilustratif sampai tersedia biaya aktual. Rincian batasan dan rencana validasinya ada di Bab 9–10.

---

## 8. Cara Menjalankan Proyek

1. **Clone dan install dependensi:**
   ```bash
   git clone <URL_REPOSITORI>
   cd credit-risk-mitigation-segmentation
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # Linux/macOS
   # source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Jalankan notebook end-to-end:**
   ```bash
   cd notebook
   python -m nbconvert --to notebook --execute --inplace notebook.ipynb
   cd ..
   ```
   Notebook akan menghasilkan:
   * `dashboard/data_dashboard.csv` (data latih OOF + uji, probabilitas terkalibrasi),
   * `dashboard/policy_npl_target.csv` (threshold & capaian target NPL 5%–30%),
   * `dashboard/model_metadata.json` (versi library, threshold, metrik, PSI, nested CV, dan perbandingan varian),
   * `models/credit_risk_pipeline.joblib` (preprocessing, K-Means, model, kalibrator, fitur dan urutan kolom).

   Contoh pemakaian API skoring setelah notebook selesai:
   ```python
   import pandas as pd
   from models.scoring import skor_nasabah

   pengajuan = pd.read_csv("data/data.csv").drop(columns=["status_pinjaman"]).head(5)
   hasil = skor_nasabah(pengajuan)
   print(hasil[["klaster", "probabilitas_macet_terkalibrasi", "keputusan"]])
   ```

3. **Jalankan dashboard:**
   ```bash
   streamlit run dashboard/dashboard.py
   ```
   Dashboard **tidak** memakai data mentah sebagai fallback. Jika artefak belum ada, dashboard berhenti dan menampilkan instruksi untuk menjalankan notebook Bab 8.7.

4. **Jalankan smoke test:**
   ```bash
   pytest -q
   ```

---

## 9. Keterbatasan

* **Struktur klaster lemah** (silhouette 0,150 untuk K=3); segmen tumpang tindih. Jangan menafsirkan klaster sebagai kelompok yang terpisah sempurna.
* **`suku_bunga` berpotensi endogen:** suku bunga kemungkinan ditetapkan pemberi pinjaman berdasarkan risiko, sehingga hubungannya dengan macet tidak boleh ditafsirkan sebagai efek kausal. Hasil sensitivitas classifier dan clustering tanpa fitur ini dilaporkan di Bab 6.
* **Disparitas approval usia:** audit approval dan NPL per kelompok usia di dalam klaster bersifat deskriptif dan dapat menunjukkan disparitas yang memerlukan peninjauan kebijakan.
* **Baseline proksi NPL 44% tergolong tinggi** pada data sintetis yang digunakan; metrik hasil tidak otomatis berlaku pada portofolio riil.
* **Tidak ada validasi out-of-time.** Dataset tidak memiliki dimensi waktu; split acak tidak mengukur kinerja pada periode mendatang. Validasi temporal baru dapat dilakukan bila tersedia data bertanggal.
* **Reject inference dan seleksi bias:** label pembayaran untuk pengajuan yang ditolak tidak tersedia dalam operasi nyata; model yang dilatih dari nasabah yang disetujui dapat mengalami bias seleksi. Dataset ini memiliki label sintetis untuk semua baris, tetapi tidak menghilangkan masalah tersebut pada deployment.
* **Proksi NPL bukan NPL perbankan:** metrik utama adalah bad rate nasabah disetujui berdasarkan label biner, bukan NPL berbobot nilai atau keterlambatan 90+ hari. Karena itu proksi jumlah dan proksi berbobot nilai dapat berbeda dan tidak boleh disebut ukuran NPL regulatori.
* **Asumsi biaya ilustratif.** Eksposur, LGD, tenor, dan pendapatan bunga harus diganti dengan angka riil institusi.
* **Audit fairness bersifat deskriptif**, bukan uji kepatuhan hukum.
* **Dataset sintetis/Kaggle** tidak sepenuhnya mewakili portofolio institusi nyata.
* **Bukan kausal:** model memprediksi asosiasi, bukan efek intervensi.

---

## 10. Pemetaan CRISP-DM dan Rencana Deployment

### 10.1 Pemetaan Enam Fase CRISP-DM

| Fase CRISP-DM | Bagian proyek | Hasil |
| :--- | :--- | :--- |
| Business Understanding | Bab 1 | Tujuan penurunan NPL, pertanyaan bisnis, metrik, dan batas interpretasi |
| Data Understanding | Bab 2 dan Bab 3.1 | Sumber data, kamus, pemeriksaan kualitas, EDA, dan profil risiko |
| Data Preparation | Bab 3.1–3.4 | Cleaning, rekayasa fitur, split, imputasi/capping dari data latih, encoding, scaling, seleksi fitur |
| Modeling | Bab 4.1–4.3 dan Bab 8.1–8.2 | K-Means, Random Forest, tuning, OOF, dan kalibrasi |
| Evaluation | Bab 4.4–6 | Metrik holdout, kebijakan, paired bootstrap, fairness, PSI, ARI, dan nested CV |
| Deployment | Bab 8 dan Bab 10.2–10.4 | Artefak joblib, `skor_nasabah`, dashboard, monitoring, dan rencana uji terkontrol |

### 10.2 Rencana Deployment

1. Jalankan notebook dari awal sampai Bab 8.7. Notebook menyimpan `models/credit_risk_pipeline.joblib`, urutan fitur input dan fitur model, serta kalibrator; kode inferensi tersedia melalui `models/scoring.py`.
2. Panggil `skor_nasabah(df_baru)` pada DataFrame pengajuan dengan kolom sumber yang sama seperti data pelatihan. Fungsi mengembalikan klaster kanonik, probabilitas macet terkalibrasi dari Model Global, threshold kebijakan per klaster, dan keputusan `setujui`/`tolak`. Terapkan hard rule PD ≥ 0,99.
3. Pisahkan artefak model dari dashboard. Dashboard menggunakan data ekspor dan metadata untuk analisis; sistem produksi memanggil fungsi skoring, bukan membaca target atau probabilitas uji dari CSV dashboard.

### 10.3 Monitoring, Retraining, dan Validasi

* Pantau **PSI per fitur** terhadap distribusi data latih; gunakan PSI > 0,25 sebagai pemicu investigasi dan kemungkinan retraining.
* Pantau **approval rate dan proksi NPL (bad rate nasabah disetujui) per segmen**, termasuk sampel, kelompok usia, serta perubahan kebijakan. Proksi NPL per segmen yang melampaui target memicu peninjauan threshold dan portofolio.
* Hitung ulang **ARI/stabilitas klaster** secara berkala. Perubahan besar dapat mengindikasikan profil pelanggan yang bergeser; ARI tinggi saja tidak membuktikan klaster bisnis yang baik.
* Sebelum retraining, lakukan diagnosis data, validasi skema, evaluasi kebijakan, dan persetujuan pemilik risiko. PSI > 0,25 atau proksi NPL disetujui di atas target adalah pemicu pemeriksaan, bukan perintah retraining otomatis.
* Jalankan **champion-challenger** atau pilot terkontrol dengan guardrail dan pemantauan dampak nasabah sebelum mengganti kebijakan. Bandingkan kualitas prediksi, approval, NPL, fairness, dan biaya aktual.
* Dataset saat ini tidak bertanggal. Begitu data bertanggal tersedia, lakukan validasi **out-of-time**: latih pada periode lama, uji pada periode yang lebih baru, dan ulangi pemantauan drift sebelum deployment.

### 10.4 Review Proyek

* **Yang berhasil:** alur memisahkan data latih/uji, threshold dan kalibrator bersumber dari OOF, hasil dapat direproduksi dengan `random_state=42`, dan pipeline akhir dapat dipakai kembali melalui fungsi skoring.
* **Yang tidak berhasil:** segmentasi K-Means memiliki keterpisahan lemah; Model per Segmen tidak mengungguli Model Global pada akurasi; dataset sintetis dan split acak membatasi validitas untuk keputusan produksi.
* **Pelajaran:** bandingkan model di bawah aturan keputusan yang sebanding; pisahkan efek model dari efek kebijakan; jangan menafsirkan suku bunga sebagai sebab risiko; dan ukur manfaat bisnis dengan biaya, fairness, serta validasi temporal sebelum deployment.
