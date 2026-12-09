# Strategi Penurunan Risiko Kredit Macet Berdasarkan Segmentasi Perilaku Finansial Pelanggan

**Tech Stack & Domain:** <code>Python 3.11+ (diuji 3.14)</code> | <code>Fintech / Credit Risk</code> | <code>K-Means, Model per Segmen (Cluster-then-Predict), Model Global</code>

### Anggota Tim (Data Science IF-A)

| No | Nama | NIM | USN GitHub | Kelas Praktikum |
| :---: | :--- | :---: | :---: | :---:|
| 1 | **Ananda Rizky Setya Nugroho** | `123240070` | Yaboku29 | IF-B |
| 2 | **Fahmi Firdaus** | `123240055` | FahmiFirdaus7 | IF-F |
| 3 | **Nailah Hana Nur'aisyah** | `123240088` | nailahhana | IF-A |
| 4 | **Muhamad Ifsal Fadhillah** | `123240138` | Mesalllnya | IF-F |

### Ringkasan Eksekutif

Baseline NPL portofolio (data uji) adalah **44.1%**. Target penurunan relatif 15% berarti NPL pada nasabah yang disetujui harus **≤ 37.5%**.

* **Kebijakan global (approval maksimum):** threshold `0.99` → approval uji **83.9%**, NPL disetujui **33.5%** (turun 24.1%).
* **Kebijakan per segmen (guardrail NPL per segmen):** threshold C0 `0.99`, C1 `0.86`, C2 `0.99` → approval uji **74.6%**, NPL disetujui **25.9%** (turun 41.3%).

* **Target 15% tidak mengikat pada kebijakan global agregat:** threshold tetap 0,99 untuk target 5%–20%; Cluster 0 dan Cluster 2 juga tetap di 0,99. Hard rule PD ≥ 0,99 yang menolak pinjaman berisiko sangat tinggi dan pengetatan Cluster 1 pada kebijakan per segmen menjadi pembatas yang relevan.
* **Perbandingan adil:** pada aturan yang sama, Model Global dengan satu threshold menghasilkan ROC-AUC 0,962 dan Brier 0,077; Model per Segmen menghasilkan 0,960 dan 0,079. Paired bootstrap menunjukkan selisih prediksi yang kecil tetapi terdeteksi secara statistik; perubahan approval/NPL lebih besar karena kebijakan threshold berbeda. Varian (a) memberi approval 70,0% dan NPL disetujui 21,4%, sedangkan (c) memberi 74,6% dan 25,9%; fitur klaster one-hot pada (d) tidak meningkatkan ROC-AUC atau Brier.
* **Rekomendasi:** gunakan satu Model Global untuk skoring dan hasil K-Means sebagai variabel kebijakan. Hasil uji ini tidak menunjukkan keunggulan akurasi Model per Segmen; segmentasi bernilai untuk menetapkan kebijakan dan interpretasi.

* **Catatan:** optimasi biaya FN = 3 × FP adalah asumsi ilustratif yang **berbeda** dari target NPL 15%. Keduanya dilaporkan terpisah; lihat Bab 4.4 dan 5.

---

## Struktur Repositori

```text
.
├── dashboard/
│   ├── dashboard.py                    # Aplikasi Streamlit
│   ├── data_dashboard.csv              # Data latih (OOF) + uji, probabilitas terkalibrasi
│   ├── policy_npl_target.csv           # Threshold & capaian untuk target NPL 5%–30%
│   ├── model_metadata.json             # Versi library, threshold, metrik, PSI, nested CV, eksperimen
│   └── requirements.txt                # Dependensi dashboard
├── models/
│   ├── __init__.py                      # Paket artefak dan utilitas model
│   ├── scoring.py                       # Fungsi skor_nasabah(df_baru)
│   └── credit_risk_pipeline.joblib      # Pipeline akhir, dibuat oleh notebook
├── notebook/
│   ├── notebook.ipynb                  # Notebook utama (EDA → modelling → kebijakan NPL)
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

* **Target bisnis:** menurunkan NPL **minimal 15% secara relatif** dari baseline portofolio.
* **NPL kebijakan** = default rate di antara nasabah yang **disetujui** (prediksi lancar).
* **Baseline NPL** = default rate seluruh nasabah (setujui semua).
* **Target 15%** berarti `NPL_kebijakan ≤ 0.85 × NPL_baseline`.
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

Tabel berikut memakai probabilitas terkalibrasi dan threshold yang dipilih dari OOF data latih. `Penurunan NPL` dihitung relatif terhadap baseline uji; `Biaya/1000` (tidak ditampilkan) memakai asumsi ilustratif FN = 3 × FP.

| Skenario (data uji) | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier | Approval | NPL disetujui | Penurunan NPL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Model per Segmen terkalibrasi (thr 0.50) | 0.886 | 0.855 | 0.870 | 0.960 | 0.952 | 0.079 | 57.5% | 11.1% | 74.7% |
| Model per Segmen terkalibrasi + biaya per segmen | 0.801 | 0.934 | 0.862 | 0.960 | 0.952 | 0.079 | 48.5% | 6.0% | 86.4% |
| Model per Segmen terkalibrasi + target NPL 15% per segmen | 0.978 | 0.562 | 0.714 | 0.960 | 0.952 | 0.079 | 74.6% | 25.9% | 41.3% |
| Model Global terkalibrasi (thr 0.50) | 0.880 | 0.877 | 0.878 | 0.962 | 0.953 | 0.077 | 56.0% | 9.7% | 78.0% |
| Model Global terkalibrasi + biaya | 0.795 | 0.941 | 0.862 | 0.962 | 0.953 | 0.077 | 47.8% | 5.4% | 87.7% |
| Model Global terkalibrasi + target NPL 15% | 0.996 | 0.363 | 0.532 | 0.962 | 0.953 | 0.077 | 83.9% | 33.5% | 24.1% |

#### Perbandingan adil model dan kebijakan

Semua varian memakai probabilitas terkalibrasi, hard rule PD ≥ 0,99, target NPL relatif 15%, guardrail NPL per klaster, dan threshold yang dipilih dari OOF data latih. Varian (a) memakai satu threshold global (0,86) yang memenuhi guardrail tiap klaster; (b) memakai Model Global dengan threshold per klaster; (c) memakai Model per Segmen dengan threshold per klaster. Data uji hanya dipakai untuk evaluasi.

| Varian | Threshold OOF | Approval | NPL disetujui | Penurunan NPL | ROC-AUC | Brier |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| (a) Model Global + satu threshold | 0,86 | 70,0% | 21,4% | 51,6% | 0,962 | 0,077 |
| (b) Model Global + threshold per segmen | C0 0,99 / C1 0,86 / C2 0,99 | 73,7% | 25,1% | 43,0% | 0,962 | 0,077 |
| (c) Model per Segmen + threshold per segmen | C0 0,99 / C1 0,86 / C2 0,99 | 74,6% | 25,9% | 41,3% | 0,960 | 0,079 |
| (d) Model Global + fitur klaster one-hot | threshold sama dengan (a) | 69,6% | 20,9% | 52,6% | 0,961 | 0,077 |

Varian (a) dan (b) memakai skor Model Global yang sama, sehingga ROC-AUC dan Brier sama; perbedaan hasil operasional berasal dari kebijakan threshold. Dibanding (a), penambahan fitur klaster pada (d) mengubah ROC-AUC sebesar **−0,00037** dan Brier sebesar **+0,00018**; fitur tersebut tidak meningkatkan kedua metrik.

Paired bootstrap (1.000 resample, delta A−B; approval dan NPL dalam poin persentase):

| Pasangan | Metrik | Delta rata-rata | CI 95% | p bootstrap |
| :--- | :--- | ---: | :---: | ---: |
| (a) − (b) | ROC-AUC | 0,00000 | [0,00000; 0,00000] | 1,000 |
| (a) − (b) | Brier | 0,00000 | [0,00000; 0,00000] | 1,000 |
| (a) − (b) | Approval | −3,73 | [−4,09; −3,35] | 0,002 |
| (a) − (b) | NPL disetujui | −3,77 | [−4,16; −3,38] | 0,002 |
| (a) − (c) | ROC-AUC | +0,00212 | [+0,00104; +0,00326] | 0,002 |
| (a) − (c) | Brier | −0,00216 | [−0,00344; −0,00085] | 0,004 |
| (a) − (c) | Approval | −4,70 | [−5,21; −4,20] | 0,002 |
| (a) − (c) | NPL disetujui | −4,51 | [−5,04; −3,98] | 0,002 |
| (b) − (c) | ROC-AUC | +0,00214 | [+0,00098; +0,00332] | 0,002 |
| (b) − (c) | Brier | −0,00217 | [−0,00355; −0,00081] | 0,002 |
| (b) − (c) | Approval | −0,96 | [−1,38; −0,55] | 0,002 |
| (b) − (c) | NPL disetujui | −0,74 | [−1,15; −0,34] | 0,002 |

CI untuk ROC-AUC dan Brier pada perbandingan model menunjukkan keunggulan Model Global yang kecil secara praktis tetapi konsisten pada bootstrap. Selisih approval/NPL juga terdeteksi, namun besarnya terutama merefleksikan perubahan kebijakan threshold; biaya/1.000 dan seluruh hasil bootstrap tersedia di notebook serta metadata.

#### Kebijakan global agregat dan subsidi silang

Kebijakan global agregat (threshold 0,99 tanpa guardrail tiap klaster) mencapai approval uji 83,9% dan NPL disetujui 33,5%, tetapi menyembunyikan variasi berikut:

| Klaster | Jumlah uji | Approval | NPL disetujui | Default rate segmen |
| :--- | ---: | ---: | ---: | ---: |
| Cluster 0 | 3.128 | 91,59% | 19,55% | 26,31% |
| Cluster 1 | 4.514 | 74,75% | 53,41% | 65,04% |
| Cluster 2 | 2.185 | 91,85% | 19,83% | 26,36% |

NPL Cluster 1 berada di atas target absolut 37,5%, sementara Cluster 0 dan 2 berada di bawahnya. Ini menunjukkan bahwa angka agregat dapat menyamarkan risiko segmen rawan; tabel ini adalah referensi kebijakan agregat, bukan varian (a) yang memakai guardrail seragam.

---

## 5. Kebijakan Target NPL 15%

Target 15% **bukan** angka default rate absolut 15%. Target ini adalah penurunan relatif: jika baseline NPL 44,1%, maka target kebijakan adalah NPL pada nasabah disetujui ≤ 37,5%.

Notebook mencari threshold yang **memaksimalkan approval rate** sambil memenuhi target NPL, dengan dua aturan bisnis:

1. **Hard rule:** nasabah dengan probabilitas macet terkalibrasi **≥ 0,99** otomatis ditolak. Tanpa aturan ini, optimasi murni dapat menyetujui nasabah yang hampir pasti macet asalkan rata-rata portofolio tetap di bawah target.
2. **Guardrail per segmen:** NPL pada nasabah yang disetujui di **setiap segmen** juga harus ≤ target. Ini mencegah segmen aman "mensubsidi" segmen rawan.

Dua kebijakan dibandingkan:

1. **Global:** satu threshold untuk semua nasabah (hanya aturan hard rule).
2. **Per segmen:** threshold berbeda untuk Cluster 0, 1, dan 2 (coordinate descent, hard rule + guardrail).

Threshold dipilih pada OOF data latih; data uji hanya untuk evaluasi.

**Threshold rekomendasi target NPL 15%:** global `0.99`; per segmen C0 `0.99`, C1 `0.86`, C2 `0.99`. Semua threshold dibatasi maksimum 0,99 (hard rule: PD ≥ 0,99 ditolak).

| Target penurunan | Kebijakan | Threshold | Approval uji | NPL uji | Capaian penurunan |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 5% | Global | 0.99 | 83.9% | 33.5% | 24.1% |
| 5% | Per segmen | C0 0.99 / C1 0.91 / C2 0.99 | 76.8% | 27.6% | 37.4% |
| 10% | Global | 0.99 | 83.9% | 33.5% | 24.1% |
| 10% | Per segmen | C0 0.99 / C1 0.90 / C2 0.99 | 75.7% | 26.7% | 39.4% |
| 15% | Global | 0.99 | 83.9% | 33.5% | 24.1% |
| 15% | Per segmen | C0 0.99 / C1 0.86 / C2 0.99 | 74.6% | 25.9% | 41.3% |
| 20% | Global | 0.99 | 83.9% | 33.5% | 24.1% |
| 20% | Per segmen | C0 0.99 / C1 0.80 / C2 0.99 | 73.4% | 24.8% | 43.7% |
| 25% | Global | 0.98 | 80.8% | 31.0% | 29.8% |
| 25% | Per segmen | C0 0.99 / C1 0.76 / C2 0.99 | 71.8% | 23.6% | 46.5% |
| 30% | Global | 0.95 | 77.5% | 28.1% | 36.2% |
| 30% | Per segmen | C0 0.99 / C1 0.72 / C2 0.99 | 71.2% | 23.2% | 47.4% |

Kurva *frontier* (`notebook/npl_target_frontier.png`) menunjukkan trade-off: semakin agresif menurunkan NPL, semakin banyak nasabah lancar yang ikut ditolak. Kebijakan **global agregat** memberi approval lebih tinggi karena boleh memakai margin keamanan segmen lain; kebijakan **per segmen** lebih konservatif dan tidak mengizinkan cross-subsidy. Pada eksperimen perbandingan adil Bab 4.4, guardrail diberlakukan pada semua varian. Untuk itu, kebijakan global agregat yang memperlihatkan subsidi silang dicatat sebagai referensi terpisah.

**Target global 15% tidak mengikat pada rentang target 5%–20%:** kebijakan agregat memilih threshold 0,99 di seluruh rentang itu; threshold Cluster 0 dan Cluster 2 juga tetap 0,99. Dengan demikian, hard rule PD ≥ 0,99 menjadi pembatas pada kebijakan agregat, sedangkan pengurangan tambahan pada Cluster 1 terjadi melalui kebijakan per segmen. Pada eksperimen perbandingan adil, guardrail diterapkan seragam pada (a), (b), dan (c), sehingga threshold satu-angka (a) dilaporkan terpisah dari kebijakan agregat lama.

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
* **Fairness deskriptif:** approval rate dan NPL disetujui ditampilkan untuk kelompok usia di dalam tiap klaster serta untuk status pekerjaan. Ini audit deskriptif, bukan uji kepatuhan hukum.
* **PSI (Population Stability Index):** memantau pergeseran distribusi fitur antara latih dan uji. Ambang umum: <0,10 stabil; 0,10–0,25 pantau; >0,25 bergeser.
* **Stabilitas klaster:** Adjusted Rand Index (ARI) antar-seed K-Means. ARI tinggi berarti partisi stabil terhadap seed; tidak berarti segmen terpisah dengan baik. Silhouette tetap rendah.
* **Nested CV:** seleksi fitur, scaling, capping, dan clustering di-fit ulang di setiap fold untuk mengukur *optimism bias* yang tidak tertangkap CV biasa.

**Hasil paired bootstrap dan interpretasi:** perbandingan (a)–(c) pada tabel Bab 4.4 menggunakan 1.000 resample berpasangan. Untuk (a) versus (c), delta ROC-AUC adalah +0,00212 (CI 95% +0,00104 hingga +0,00326) dan delta Brier −0,00216 (CI −0,00344 hingga −0,00085): perbedaannya terdeteksi secara statistik, tetapi kecil secara praktis. Perbedaan approval dan NPL yang lebih besar terutama menunjukkan efek kebijakan threshold, bukan bukti bahwa Model per Segmen lebih akurat.

**Fairness usia di dalam klaster** (kebijakan target NPL 15%):

| Klaster | Kelompok usia | n | Approval | NPL disetujui |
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

Secara agregat, approval kelompok <30 adalah 55,2% dan kelompok 60+ 95,0% (selisih −39,8 poin persentase). Selisih absolut tertimbang yang dapat dihitung di dalam klaster adalah 3,5 poin; hasil ini konsisten dengan sebagian besar disparitas agregat berasal dari komposisi klaster, tetapi tidak membuktikan ketiadaan disparitas residual. Cluster 1 tidak memiliki sampel usia 60+, dan sejumlah kelompok berukuran kecil.

**Fairness menurut status pekerjaan:**

| Status pekerjaan | n | Approval | NPL disetujui |
| :--- | ---: | ---: | ---: |
| Bekerja | 6.866 | 73,5% | 25,7% |
| Mahasiswa | 961 | 74,2% | 23,4% |
| Wiraswasta | 2.000 | 74,2% | 24,1% |

**Stabilitas dan generalisasi:** ARI K-Means antar-seed rata-rata **0,999** (minimum 0,997; maksimum 1,000). ARI tinggi berarti partisi stabil terhadap seed, bukan berarti klaster terpisah baik. Pada nested CV 3-fold, ROC-AUC rata-rata Model per Segmen **0,9463 ± 0,0023**, sedangkan Model Global **0,9550 ± 0,0017**.

**Sensitivitas `suku_bunga`:** setelah Model Global dilatih ulang tanpa fitur ini, ROC-AUC berubah dari **0,96167** menjadi **0,95967** (delta −0,00200) dan Brier dari **0,07700** menjadi **0,07888** (delta +0,00188). Komposisi segmen tidak berubah dalam eksperimen ini karena K-Means dipertahankan tetap; hasil ini bukan uji ulang segmentasi tanpa suku bunga.

---

## 7. Keputusan Bisnis & Rekomendasi Manajerial

> Threshold di bawah mengacu pada kebijakan **target NPL 15%** (probabilitas terkalibrasi). Nilai pastinya tersedia di `dashboard/model_metadata.json` dan dapat diubah melalui simulator dashboard.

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
* **`suku_bunga` berpotensi endogen:** suku bunga kemungkinan ditetapkan pemberi pinjaman berdasarkan risiko, sehingga hubungannya dengan macet tidak boleh ditafsirkan sebagai efek kausal. Hasil sensitivitas tanpa fitur ini dilaporkan di Bab 6.
* **Disparitas approval usia:** audit approval dan NPL per kelompok usia di dalam klaster bersifat deskriptif dan dapat menunjukkan disparitas yang memerlukan peninjauan kebijakan.
* **Baseline NPL 44% tergolong tinggi** pada data sintetis yang digunakan; metrik hasil tidak otomatis berlaku pada portofolio riil.
* **Tidak ada validasi out-of-time.** Dataset tidak memiliki dimensi waktu; split acak tidak mengukur kinerja pada periode mendatang. Validasi temporal baru dapat dilakukan bila tersedia data bertanggal.
* **Asumsi biaya ilustratif.** Eksposur, LGD, dan margin harus diganti dengan angka riil institusi.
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
* Pantau **approval rate dan NPL disetujui per segmen**, termasuk sampel, kelompok usia, serta perubahan kebijakan. NPL per segmen yang melampaui target memicu peninjauan threshold dan portofolio.
* Hitung ulang **ARI/stabilitas klaster** secara berkala. Perubahan besar dapat mengindikasikan profil pelanggan yang bergeser; ARI tinggi saja tidak membuktikan klaster bisnis yang baik.
* Sebelum retraining, lakukan diagnosis data, validasi skema, evaluasi kebijakan, dan persetujuan pemilik risiko. PSI > 0,25 atau NPL disetujui di atas target adalah pemicu pemeriksaan, bukan perintah retraining otomatis.
* Jalankan **champion-challenger** atau pilot terkontrol dengan guardrail dan pemantauan dampak nasabah sebelum mengganti kebijakan. Bandingkan kualitas prediksi, approval, NPL, fairness, dan biaya aktual.
* Dataset saat ini tidak bertanggal. Begitu data bertanggal tersedia, lakukan validasi **out-of-time**: latih pada periode lama, uji pada periode yang lebih baru, dan ulangi pemantauan drift sebelum deployment.

### 10.4 Review Proyek

* **Yang berhasil:** alur memisahkan data latih/uji, threshold dan kalibrator bersumber dari OOF, hasil dapat direproduksi dengan `random_state=42`, dan pipeline akhir dapat dipakai kembali melalui fungsi skoring.
* **Yang tidak berhasil:** segmentasi K-Means memiliki keterpisahan lemah; Model per Segmen tidak mengungguli Model Global pada akurasi; dataset sintetis dan split acak membatasi validitas untuk keputusan produksi.
* **Pelajaran:** bandingkan model di bawah aturan keputusan yang sebanding; pisahkan efek model dari efek kebijakan; jangan menafsirkan suku bunga sebagai sebab risiko; dan ukur manfaat bisnis dengan biaya, fairness, serta validasi temporal sebelum deployment.
