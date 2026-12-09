# Strategi Penurunan Risiko Kredit Macet Berdasarkan Segmentasi Perilaku Finansial Pelanggan

**Tech Stack & Domain:** <code>Python 3.11+ (diuji 3.14)</code> | <code>Fintech / Credit Risk</code> | <code>Clustering & Classification (Two-Stage Hybrid Framework)</code>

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

* **Rekomendasi:** target NPL 15% **terpenuhi oleh kedua kebijakan**. Kebijakan global memberi approval lebih tinggi tetapi membiarkan NPL segmen rawan di atas target (disubsidi segmen aman); kebijakan per segmen lebih konservatif dan mengetatkan segmen rawan secara langsung. Pilih sesuai *risk appetite*: portofolio saja (global) atau batas NPL per segmen (per segmen).

* **Catatan:** optimasi biaya FN = 3 × FP adalah asumsi ilustratif yang **berbeda** dari target NPL 15%. Keduanya dilaporkan terpisah; lihat Bab 4.4 dan 5.

---

## Struktur Repositori

```text
.
├── dashboard/
│   ├── dashboard.py                    # Aplikasi Streamlit
│   ├── data_dashboard.csv              # Data latih (OOF) + uji, probabilitas terkalibrasi
│   ├── policy_npl_target.csv           # Threshold & capaian untuk target NPL 5%–30%
│   ├── model_metadata.json             # Versi library, threshold, metrik, PSI, nested CV
│   └── requirements.txt                # Dependensi dashboard
├── notebook/
│   ├── notebook.ipynb                  # Notebook utama (EDA → modelling → kebijakan NPL)
│   └── *.png                           # Visualisasi hasil notebook
├── tests/
│   └── test_artifacts.py               # Smoke test artefak & konsistensi kebijakan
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
2. **Prediksi Risiko per Segmen:** Melatih Random Forest per segmen, lalu membandingkannya dengan satu model global.

Tahap akhir proyek tidak berhenti pada metrik klasifikasi. Notebook menghitung **kebijakan threshold yang secara eksplisit mengejar target penurunan NPL 15%**, beserta konsekuensinya terhadap *approval rate*.

### 1.2 Pertanyaan Bisnis

1. Karakteristik finansial dan demografi apa yang paling membedakan nasabah macet dan lancar?
2. Bagaimana memetakan nasabah ke segmen perilaku yang bermakna secara bisnis?
3. Apakah model per segmen (*hybrid*) lebih baik daripada satu model global?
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
| **Hybrid (gabungan)** | 9.827 | 0.441 | 0.861 | 0.838 | 0.850 | 0.946 | 0.940 |
| **Global tunggal** | 9.827 | 0.441 | 0.859 | 0.876 | 0.867 | 0.956 | 0.948 |

Dari akurasi murni, model global setara atau sedikit lebih baik. Model hybrid dipertahankan sebagai **kerangka mitigasi**: interpretasi segmen, kebijakan terdiferensiasi, dan threshold per segmen.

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
| Hybrid terkalibrasi (thr 0.50) | 0.886 | 0.855 | 0.870 | 0.960 | 0.952 | 0.079 | 57.5% | 11.1% | 74.7% |
| Hybrid terkalibrasi + biaya per segmen | 0.801 | 0.934 | 0.862 | 0.960 | 0.952 | 0.079 | 48.5% | 6.0% | 86.4% |
| Hybrid terkalibrasi + target NPL 15% per segmen | 0.978 | 0.562 | 0.714 | 0.960 | 0.952 | 0.079 | 74.6% | 25.9% | 41.3% |
| Global terkalibrasi (thr 0.50) | 0.880 | 0.877 | 0.878 | 0.962 | 0.953 | 0.077 | 56.0% | 9.7% | 78.0% |
| Global terkalibrasi + biaya | 0.795 | 0.941 | 0.862 | 0.962 | 0.953 | 0.077 | 47.8% | 5.4% | 87.7% |
| Global terkalibrasi + target NPL 15% | 0.996 | 0.363 | 0.532 | 0.962 | 0.953 | 0.077 | 83.9% | 33.5% | 24.1% |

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

Kurva *frontier* (`notebook/npl_target_frontier.png`) menunjukkan trade-off: semakin agresif menurunkan NPL, semakin banyak nasabah lancar yang ikut ditolak. Kebijakan **global** memberi approval lebih tinggi karena boleh memakai margin keamanan segmen lain, sedangkan kebijakan **per segmen** lebih konservatif: ia mengetatkan segmen rawan secara langsung dan tidak mengizinkan cross-subsidy. Pilihan di antara keduanya adalah keputusan *risk appetite*, bukan keputusan teknis semata.

---

## 6. Validasi Robustness

* **Nested CV (3-fold):** ROC-AUC hybrid 0.9463 ± 0.0023; global 0.9550 ± 0.0017.

| Fitur | PSI latih vs uji | Status |
| :--- | :---: | :---: |
| skor_kredit | 0.0018 | Stabil |
| pendapatan_tahunan | 0.0004 | Stabil |
| rasio_hutang_terhadap_pendapatan | 0.0011 | Stabil |
| suku_bunga | 0.0023 | Stabil |
| jumlah_pinjaman | 0.0006 | Stabil |
| usia | 0.0010 | Stabil |

* **Bootstrap CI & paired bootstrap:** mengukur ketidakpastian metrik pada satu holdout dan menguji apakah selisih hybrid−global signifikan. Jika CI mencakup 0, perbedaan belum bisa dianggap signifikan.
* **Fairness deskriptif:** approval rate dan NPL disetujui per kelompok usia dan status pekerjaan. Ini audit deskriptif, bukan uji kepatuhan hukum.
* **PSI (Population Stability Index):** memantau pergeseran distribusi fitur antara latih dan uji. Ambang umum: <0,10 stabil; 0,10–0,25 pantau; >0,25 bergeser.
* **Stabilitas klaster:** Adjusted Rand Index (ARI) antar-seed K-Means. ARI mendekati 1 = stabil; <0,5 = sensitif terhadap inisialisasi.
* **Nested CV:** seleksi fitur, scaling, capping, dan clustering di-fit ulang di setiap fold untuk mengukur *optimism bias* yang tidak tertangkap CV biasa.

---

## 7. Keputusan Bisnis & Rekomendasi Manajerial

> Threshold di bawah mengacu pada kebijakan **target NPL 15%** (probabilitas terkalibrasi). Nilai pastinya tersedia di `dashboard/model_metadata.json` dan dapat diubah melalui simulator dashboard.

1. **Cluster 1 (High Risk / Rawan):**
   * Threshold NPL-15% lebih ketat daripada segmen lain; verifikasi manual diprioritaskan di sekitar threshold.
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
   * `dashboard/model_metadata.json` (versi library, threshold, metrik, PSI, nested CV).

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
* **Split acak, bukan temporal.** Performa pada periode mendatang dapat berbeda; diperlukan validasi out-of-time.
* **Asumsi biaya ilustratif.** Eksposur, LGD, dan margin harus diganti dengan angka riil institusi.
* **Audit fairness bersifat deskriptif**, bukan uji kepatuhan hukum.
* **Dataset sintetis/Kaggle** tidak sepenuhnya mewakili portofolio institusi nyata.
* **Bukan kausal:** model memprediksi asosiasi, bukan efek intervensi.
