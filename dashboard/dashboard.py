# -*- coding: utf-8 -*-
"""
Dashboard Interaktif: Strategi Penurunan Risiko Kredit Macet Berdasarkan Segmentasi Perilaku Finansial Pelanggan
Tech Stack: Streamlit, Pandas, NumPy, Matplotlib, Seaborn, Scikit-Learn
Lokasi: dashboard/dashboard.py

Catatan metodologi:
- Probabilitas pada data_dashboard.csv sudah dikalibrasi (isotonic regression, OOF data latih).
- Threshold rekomendasi berasal dari target penurunan proksi NPL 15% (dipilih pada data latih/OOF),
  dengan hard rule PD >= 0.99 ditolak dan guardrail proksi NPL per segmen.
- Label klaster dikanonikalisasi: 1 = High Risk, 0 = Menengah, 2 = Mapan.
- Cluster 2 TIDAK diberi label "Low Risk": default rate-nya setara Cluster 0.
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)

# ==========================================
# 1. KONFIGURASI HALAMAN STREAMLIT
# ==========================================
st.set_page_config(
    page_title="Credit Risk Mitigation Dashboard",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .block-container { padding-top: 1.8rem; padding-bottom: 2rem; }
</style>
""",
    unsafe_allow_html=True,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CLUSTER_LABELS = {
    0: "Cluster 0 (Menengah / Standar)",
    1: "Cluster 1 (High Risk / Rawan)",
    2: "Cluster 2 (Mapan / Established)",
}
CLUSTER_COLORS = {0: "#1f77b4", 1: "#d62728", 2: "#2ca02c"}

# Threshold default (dipakai bila metadata belum tersedia; nilainya berasal dari notebook).
DEFAULT_NPL15_PER_CLUSTER = {0: 0.99, 1: 0.86, 2: 0.99}
DEFAULT_NPL15_GLOBAL = 0.99
DEFAULT_COST_PER_CLUSTER = {0: 0.25, 1: 0.25, 2: 0.24}
DEFAULT_COST_GLOBAL = 0.23


# ==========================================
# 2. PEMUATAN DATASET, KEBIJAKAN, DAN METADATA
# ==========================================
@st.cache_data
def load_data():
    """Muat data hasil ekspor notebook. Tidak ada fallback senyap ke data mentah."""
    candidates = [
        os.path.join(BASE_DIR, "data_dashboard.csv"),
        os.path.join("dashboard", "data_dashboard.csv"),
        os.path.join("..", "dashboard", "data_dashboard.csv"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return pd.read_csv(path), path
    return None, None


@st.cache_data
def load_policy():
    candidates = [
        os.path.join(BASE_DIR, "policy_npl_target.csv"),
        os.path.join("dashboard", "policy_npl_target.csv"),
        os.path.join("..", "dashboard", "policy_npl_target.csv"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return pd.read_csv(path)
    return None


@st.cache_data
def load_metadata():
    candidates = [
        os.path.join(BASE_DIR, "model_metadata.json"),
        os.path.join("dashboard", "model_metadata.json"),
        os.path.join("..", "dashboard", "model_metadata.json"),
    ]
    for path in candidates:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as handle:
                return json.load(handle)
    return None


df_master, DATA_PATH = load_data()
policy_df = load_policy()
metadata = load_metadata() or {}

if df_master is None:
    st.error(
        "**File `dashboard/data_dashboard.csv` tidak ditemukan.**\n\n"
        "Dashboard ini sengaja tidak memakai data mentah sebagai fallback, karena data mentah "
        "tidak memiliki cluster, probabilitas model, maupun kalibrasi.\n\n"
        "Jalankan notebook `notebook/notebook.ipynb` sampai sel **8.7 Ekspor Otomatis** untuk "
        "menghasilkan `data_dashboard.csv`, `policy_npl_target.csv`, dan `model_metadata.json`."
    )
    st.stop()

REQUIRED_COLUMNS = {
    "split", "cluster", "cluster_nama", "y_risk", "proba_macet",
    "proba_macet_global", "proba_macet_model_per_segmen",
    "threshold_kebijakan", "keputusan", "skor_kredit", "tujuan_pinjaman",
    "tipe_produk", "rasio_hutang_terhadap_pendapatan", "jumlah_pinjaman",
}
missing_columns = sorted(REQUIRED_COLUMNS - set(df_master.columns))
if missing_columns:
    st.error(
        "**Format `data_dashboard.csv` tidak sesuai.** Kolom yang hilang: "
        + ", ".join(f"`{c}`" for c in missing_columns)
        + ".\n\nJalankan ulang sel ekspor notebook (Bab 8.7)."
    )
    st.stop()

# Normalisasi label cluster agar file lama tetap terbaca.
df_master["cluster"] = df_master["cluster"].astype(int)
df_master["cluster_nama"] = df_master["cluster"].map(CLUSTER_LABELS).fillna(df_master["cluster_nama"])

thresholds_meta = metadata.get("thresholds", {})
NPL15_PER_CLUSTER = {
    int(k): float(v)
    for k, v in thresholds_meta.get("npl15_per_cluster", DEFAULT_NPL15_PER_CLUSTER).items()
}
NPL15_GLOBAL = float(thresholds_meta.get("npl15_global", DEFAULT_NPL15_GLOBAL))
experiment_thresholds = metadata.get("experiment_comparison", {}).get("thresholds", {})
GLOBAL_MODEL_PER_CLUSTER = {
    int(k): float(v)
    for k, v in thresholds_meta.get(
        "global_model_per_cluster", NPL15_PER_CLUSTER
    ).items()
}
GLOBAL_MODEL_SINGLE = float(
    experiment_thresholds.get("a_global_single_with_guardrail", NPL15_GLOBAL)
)
if not np.allclose(
    df_master["proba_macet"].to_numpy(dtype=float),
    df_master["proba_macet_global"].to_numpy(dtype=float),
    rtol=0,
    atol=1e-12,
):
    st.error("`proba_macet` harus sama dengan probabilitas Model Global.")
    st.stop()
threshold_expected = df_master["cluster"].map(GLOBAL_MODEL_PER_CLUSTER).to_numpy(dtype=float)
if not np.allclose(
    df_master["threshold_kebijakan"].to_numpy(dtype=float),
    threshold_expected,
    rtol=0,
    atol=1e-12,
):
    st.error("Threshold ekspor tidak konsisten dengan kebijakan Model Global per segmen.")
    st.stop()
COST_PER_CLUSTER = {
    int(k): float(v)
    for k, v in thresholds_meta.get("cost_optimal", DEFAULT_COST_PER_CLUSTER).items()
}
COST_GLOBAL = float(thresholds_meta.get("cost_optimal_global", DEFAULT_COST_GLOBAL))
BASELINE_NPL_META = float(metadata.get("baseline_npl_test", df_master["y_risk"].mean()))


# ==========================================
# 3. SIDEBAR: FILTER EKSPLORASI
# ==========================================
st.sidebar.image("https://img.icons8.com/fluency/96/bank-building.png", width=64)
st.sidebar.title("🎛️ Filter Eksplorasi Data")
st.sidebar.markdown("Filter berlaku pada visualisasi **dan** simulasi kebijakan di bawah.")

pilihan_split = st.sidebar.radio(
    "1. Subset Data:",
    options=["Data Uji (evaluasi model)", "Seluruh Data", "Data Latih"],
    index=0,
    help="Default data uji = nasabah yang tidak dipakai memilih model/threshold.",
)

if pilihan_split == "Data Uji (evaluasi model)":
    df_current_subset = df_master[df_master["split"] == "Data Uji"].copy()
elif pilihan_split == "Data Latih":
    df_current_subset = df_master[df_master["split"] == "Data Latih"].copy()
else:
    df_current_subset = df_master.copy()

daftar_segmen = sorted(df_master["cluster_nama"].dropna().unique().tolist())
segmen_terpilih = st.sidebar.multiselect(
    "2. Segmen Nasabah (Cluster):",
    options=daftar_segmen,
    default=daftar_segmen,
)

min_skor = int(df_master["skor_kredit"].min())
max_skor = int(df_master["skor_kredit"].max())
rentang_skor = st.sidebar.slider(
    "3. Rentang Skor Kredit (FICO):",
    min_value=min_skor,
    max_value=max_skor,
    value=(min_skor, max_skor),
    step=10,
)

daftar_tujuan = sorted(df_master["tujuan_pinjaman"].dropna().unique().tolist())
tujuan_terpilih = st.sidebar.multiselect(
    "4. Tujuan Pinjaman:",
    options=daftar_tujuan,
    default=daftar_tujuan,
)

daftar_produk = sorted(df_master["tipe_produk"].dropna().unique().tolist())
produk_terpilih = st.sidebar.multiselect(
    "5. Tipe Produk Pinjaman:",
    options=daftar_produk,
    default=daftar_produk,
)

dti_slider = st.sidebar.slider(
    "6. Maksimal Rasio Utang (DTI):",
    min_value=0.0,
    max_value=1.0,
    value=1.0,
    step=0.05,
)

df_filtered = df_current_subset[
    (df_current_subset["cluster_nama"].isin(segmen_terpilih))
    & (df_current_subset["skor_kredit"].between(rentang_skor[0], rentang_skor[1]))
    & (df_current_subset["tujuan_pinjaman"].isin(tujuan_terpilih))
    & (df_current_subset["tipe_produk"].isin(produk_terpilih))
    & (df_current_subset["rasio_hutang_terhadap_pendapatan"] <= dti_slider)
].copy()

if df_filtered.empty:
    st.error("⚠️ Filter menghasilkan 0 nasabah. Longgarkan parameter di sidebar.")
    st.stop()


# ==========================================
# 4. HEADER & KPI
# ==========================================
st.title("💳 Strategi Penurunan Risiko Kredit Macet Berdasarkan Segmentasi Perilaku Finansial")
st.markdown(
    "**Dashboard analisis interaktif:** segmentasi K-Means, model risiko per segmen, "
    "kalibrasi probabilitas, dan simulasi kebijakan target **NPL −15%**."
)
st.caption(
    "Metrik kebijakan adalah proksi NPL (bad rate nasabah disetujui), bukan NPL perbankan "
    "berbasis nilai atau tunggakan 90+ hari."
)

total_nasabah = len(df_filtered)
n_macet_riil = int(df_filtered["y_risk"].sum())
n_lancar_riil = total_nasabah - n_macet_riil
default_rate_pct = n_macet_riil / total_nasabah * 100
avg_skor_kredit = df_filtered["skor_kredit"].mean()
total_loan_amount = df_filtered["jumlah_pinjaman"].sum()

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
with kpi1:
    st.metric("👥 Total Nasabah Terfilter", f"{total_nasabah:,} orang",
              delta=f"{total_nasabah / max(len(df_current_subset), 1) * 100:.1f}% dari subset")
with kpi2:
    st.metric("⚠️ Tingkat Macet (seluruh nasabah)", f"{default_rate_pct:.2f}%",
              delta=f"{n_macet_riil:,} nasabah macet", delta_color="inverse")
with kpi3:
    st.metric("📊 Rata-Rata Skor Kredit", f"{avg_skor_kredit:.1f}", delta="Standar FICO 300–850")
with kpi4:
    st.metric("💰 Total Pokok Pinjaman", f"Rp {total_loan_amount * 1000:,.0f}",
              delta=f"Rata-rata Rp {df_filtered['jumlah_pinjaman'].mean() * 1000:,.0f}")

st.markdown("---")


# ==========================================
# 5. PROFILING & SEGMENTASI
# ==========================================
st.subheader("📈 1. Profiling & Segmentasi Nasabah (K-Means)")
st.caption("Visualisasi berikut merespons filter segmen, skor kredit, tujuan pinjaman, produk, dan DTI.")

col_fig1, col_fig2 = st.columns(2)

with col_fig1:
    fig1, ax1 = plt.subplots(figsize=(6, 4))
    counts_target = [n_lancar_riil, n_macet_riil]
    labels_target = [
        f"Lancar (0)\n{n_lancar_riil:,} ({100 - default_rate_pct:.1f}%)",
        f"Macet (1)\n{n_macet_riil:,} ({default_rate_pct:.1f}%)",
    ]
    ax1.pie(counts_target, labels=labels_target, colors=["#2ca02c", "#d62728"],
            autopct="%1.1f%%", startangle=140, explode=(0.04, 0.04),
            textprops={"fontsize": 10, "weight": "bold"})
    ax1.set_title("Proporsi Status Pinjaman pada Data Terfilter", fontsize=11, fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig1)

with col_fig2:
    fig2, ax2 = plt.subplots(figsize=(7, 4))
    segmen_summary = (
        df_filtered.groupby(["cluster", "cluster_nama"])["y_risk"]
        .agg(["count", "mean"])
        .reset_index()
        .sort_values("cluster")
    )
    segmen_summary["mean"] *= 100
    bar_colors = [CLUSTER_COLORS.get(int(c), "#6baed6") for c in segmen_summary["cluster"]]
    bars = ax2.bar(segmen_summary["cluster_nama"], segmen_summary["mean"],
                   color=bar_colors, width=0.55)
    ax2.set_title("Tingkat Gagal Bayar per Segmen", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Default Rate (%)")
    ax2.set_ylim(0, max(100, segmen_summary["mean"].max() + 15))
    ax2.grid(axis="y", linestyle="--", alpha=0.5)
    plt.xticks(rotation=15, ha="right", fontsize=9)
    for bar in bars:
        height = bar.get_height()
        ax2.annotate(f"{height:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, height),
                     xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                     fontweight="bold", fontsize=9)
    plt.tight_layout()
    st.pyplot(fig2)

col_fig3, col_fig4 = st.columns(2)

with col_fig3:
    fig3, ax3 = plt.subplots(figsize=(7, 4))
    tujuan_risk = (
        df_filtered.groupby("tujuan_pinjaman")["y_risk"].mean().sort_values(ascending=False) * 100
    )
    colors_tujuan = ["#d62728" if x > 25 else "#1f77b4" for x in tujuan_risk.values]
    ax3.barh(tujuan_risk.index, tujuan_risk.values, color=colors_tujuan, height=0.6)
    ax3.set_title("Risiko Macet (%) Berdasarkan Tujuan Pinjaman", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Default Rate (%)")
    ax3.axvline(x=default_rate_pct, color="gray", linestyle="--",
                label=f"Rata-rata subset ({default_rate_pct:.1f}%)")
    ax3.grid(axis="x", linestyle="--", alpha=0.5)
    ax3.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    st.pyplot(fig3)

with col_fig4:
    fig4, ax4 = plt.subplots(figsize=(7, 4))
    sns.boxplot(
        x="cluster_nama", y="skor_kredit", data=df_filtered, hue="cluster_nama",
        palette=[CLUSTER_COLORS.get(int(c), "#6baed6")
                 for c in sorted(df_filtered["cluster"].unique())],
        legend=False, ax=ax4,
    )
    ax4.set_title("Distribusi Skor Kredit per Segmen", fontsize=11, fontweight="bold")
    ax4.set_xlabel("Segmen")
    ax4.set_ylabel("Skor Kredit (FICO)")
    ax4.grid(axis="y", linestyle="--", alpha=0.5)
    plt.xticks(rotation=15, ha="right", fontsize=9)
    plt.tight_layout()
    st.pyplot(fig4)

st.markdown("---")


# ==========================================
# 6. SIMULATOR KEBIJAKAN
# ==========================================
st.subheader("🎯 2. Simulator Kebijakan & Target Proksi NPL 15%")
st.markdown(
    "Target awal proyek adalah **menurunkan proksi NPL 15% secara relatif**. Proksi ini adalah "
    "bad rate pada nasabah yang **disetujui** (prediksi lancar), bukan NPL seluruh portofolio. "
    "Threshold rekomendasi dipilih pada OOF data latih; data uji hanya untuk evaluasi."
)
st.caption(
    "Pada kebijakan global agregat, threshold tetap 0,99 untuk target 5%–20%; "
    "pengetatan tambahan terjadi pada Cluster 1 dalam kebijakan per segmen."
)

if metadata:
    st.caption(
        f"Metadata model: dibuat {metadata.get('generated_at', '—')} · "
        f"kalibrasi: {metadata.get('calibration', 'isotonic')} · "
        f"baseline proksi NPL uji: {BASELINE_NPL_META:.3f}"
    )
else:
    st.warning("`model_metadata.json` tidak ditemukan. Dashboard memakai threshold default dari notebook.")

sim_col1, sim_col2 = st.columns([1, 2])

with sim_col1:
    st.markdown("##### Parameter Simulasi")
    pilihan_model_skor = st.radio(
        "Model skoring:",
        ["Model Global", "Model per Segmen (Cluster-then-Predict)"],
        index=0,
    )
    gunakan_model_global = pilihan_model_skor == "Model Global"
    sumber_threshold = st.radio(
        "Dasar threshold:",
        ["Rekomendasi target NPL 15%", "Manual"],
        help="Rekomendasi NPL 15% berasal dari kebijakan yang dipilih pada data latih/OOF.",
    )
    per_segmen = st.toggle("Threshold berbeda per segmen", value=True)

    if per_segmen:
        if sumber_threshold.startswith("Rekomendasi"):
            default_thr = (
                GLOBAL_MODEL_PER_CLUSTER if gunakan_model_global else NPL15_PER_CLUSTER
            )
        elif gunakan_model_global:
            default_thr = {
                int(c): COST_GLOBAL for c in df_master["cluster"].unique()
            }
        else:
            default_thr = COST_PER_CLUSTER
        thresholds = {}
        for c in sorted(df_master["cluster"].unique()):
            thresholds[int(c)] = st.slider(
                f"Threshold Cluster {int(c)}",
                min_value=0.05, max_value=1.00,
                value=float(np.clip(default_thr.get(int(c), 0.50), 0.05, 1.00)), step=0.01,
                key=f"thr_cluster_{int(c)}_{sumber_threshold}_{pilihan_model_skor}",
            )
        global_threshold = NPL15_GLOBAL
        threshold_desc = " · ".join(f"C{c}={t:.2f}" for c, t in thresholds.items())
    else:
        if sumber_threshold.startswith("Rekomendasi"):
            default_global = GLOBAL_MODEL_SINGLE if gunakan_model_global else NPL15_GLOBAL
        else:
            default_global = COST_GLOBAL
        global_threshold = st.slider(
            "Threshold global", min_value=0.05, max_value=1.00,
            value=float(np.clip(default_global, 0.05, 1.00)), step=0.01,
            key=f"thr_global_{sumber_threshold}_{pilihan_model_skor}",
        )
        thresholds = None
        threshold_desc = f"Global={global_threshold:.2f}"

    st.info(
        f"**Threshold aktif:** {threshold_desc}\n\n"
        f"Probabilitas macet ≥ threshold → **BERISIKO / DITOLAK**; "
        f"probabilitas < threshold → **LANCAR / DISETUJUI**."
    )

    st.markdown("##### Asumsi Kerugian & Peluang")
    avg_exposure = float(df_filtered["jumlah_pinjaman"].mean() * 1000)
    eksposur = st.number_input(
        "Rata-rata eksposur pinjaman (Rp)", min_value=1_000_000,
        value=int(max(avg_exposure, 1_000_000)), step=5_000_000, format="%d",
        help="Default dihitung dari rata-rata pokok pinjaman subset terfilter.",
    )
    lgd_pct = st.slider(
        "LGD — porsi eksposur yang hilang saat macet (%)", 0, 100, 45, 5,
        help="Loss Given Default. Kerugian bersih per kasus macet = eksposur × LGD.",
    )
    margin_lancar = st.number_input(
        "Margin keuntungan per nasabah lancar (Rp)", min_value=0,
        value=3_000_000, step=500_000, format="%d",
        help="Biaya peluang (opportunity cost) ketika nasabah lancar ditolak.",
    )

# Prediksi memakai probabilitas dari model yang dipilih.
nama_kolom_proba = (
    "proba_macet_global" if gunakan_model_global else "proba_macet_model_per_segmen"
)
proba_col = df_filtered[nama_kolom_proba].astype(float)
if thresholds is not None:
    threshold_observation = (
        df_filtered["cluster"].map(thresholds).fillna(global_threshold).astype(float)
    )
else:
    threshold_observation = pd.Series(global_threshold, index=df_filtered.index)

y_true_sim = df_filtered["y_risk"].astype(int).values
y_prob_sim = proba_col.values
y_pred_sim = (y_prob_sim >= threshold_observation.values).astype(int)

cm = confusion_matrix(y_true_sim, y_pred_sim, labels=[0, 1])
tn, fp, fn, tp = cm.ravel()
prec, rec, f1, _ = precision_recall_fscore_support(
    y_true_sim, y_pred_sim, labels=[1], zero_division=0
)
prec_val, rec_val, f1_val = float(prec[0]), float(rec[0]), float(f1[0])
auc_val = roc_auc_score(y_true_sim, y_prob_sim) if len(np.unique(y_true_sim)) > 1 else np.nan
ap_val = (
    average_precision_score(y_true_sim, y_prob_sim)
    if len(np.unique(y_true_sim)) > 1 else np.nan
)
brier_val = brier_score_loss(y_true_sim, y_prob_sim)

approved_mask = y_pred_sim == 0
approval_rate = float(approved_mask.mean())
npl_approved = float(y_true_sim[approved_mask].mean()) if approved_mask.any() else np.nan
baseline_npl = float(y_true_sim.mean())
npl_reduction = 1 - npl_approved / baseline_npl if baseline_npl > 0 else np.nan

with sim_col2:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Approval Rate", f"{approval_rate * 100:.1f}%",
              help="Persentase nasabah yang tetap disetujui.")
    m2.metric("Proksi NPL (bad rate disetujui)", f"{npl_approved * 100:.1f}%" if not np.isnan(npl_approved) else "N/A",
              help="Proporsi nasabah macet di antara nasabah yang disetujui.")
    m3.metric("Penurunan proksi NPL", f"{npl_reduction * 100:.1f}%" if not np.isnan(npl_reduction) else "N/A",
              delta="Target 15%" if npl_reduction >= 0.15 else "Di bawah target",
              delta_color="normal" if npl_reduction >= 0.15 else "inverse")
    m4.metric("Recall Macet", f"{rec_val * 100:.1f}%",
              help="Persentase nasabah macet yang berhasil ditandai.")

    n1, n2, n3, n4 = st.columns(4)
    n1.metric("Precision Macet", f"{prec_val * 100:.1f}%")
    n2.metric("F1-Score", f"{f1_val * 100:.1f}%")
    n3.metric("ROC-AUC", f"{auc_val:.3f}" if not np.isnan(auc_val) else "N/A")
    n4.metric("PR-AUC", f"{ap_val:.3f}" if not np.isnan(ap_val) else "N/A")

    fig_sim, (ax_cm, ax_roc) = plt.subplots(1, 2, figsize=(11, 4))
    sns.heatmap(
        np.array([[tn, fp], [fn, tp]]), annot=True, fmt=",d", cmap="Blues", cbar=False,
        ax=ax_cm, xticklabels=["Pred Lancar", "Pred Macet"],
        yticklabels=["Aktual Lancar", "Aktual Macet"],
        annot_kws={"fontsize": 11, "weight": "bold"},
    )
    ax_cm.set_title(f"Confusion Matrix (threshold {threshold_desc})", fontsize=10, fontweight="bold")

    if len(np.unique(y_true_sim)) > 1:
        fpr, tpr, _ = roc_curve(y_true_sim, y_prob_sim)
        ax_roc.plot(fpr, tpr, color="#1f77b4", lw=2, label=f"ROC (AUC = {auc_val:.3f})")
        ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.4)
        current_fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        ax_roc.plot(current_fpr, rec_val, marker="o", markersize=9, color="#d62728",
                    label="Titik kebijakan aktif")
        ax_roc.set_title("ROC & Titik Operasi", fontsize=10, fontweight="bold")
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate (Recall)")
        ax_roc.legend(loc="lower right", fontsize=8)
        ax_roc.grid(True, linestyle="--", alpha=0.4)
    else:
        ax_roc.text(0.5, 0.5, "Data hanya berisi satu kelas target", ha="center", va="center")
    plt.tight_layout()
    st.pyplot(fig_sim)

# ------------------------------------------------------------
# Estimasi dampak finansial: FN memakai LGD, FP memakai margin
# ------------------------------------------------------------
loss_per_default = eksposur * lgd_pct / 100
cost_fn = fn * loss_per_default
cost_fp = fp * margin_lancar
total_cost = cost_fn + cost_fp
cost_ratio = loss_per_default / margin_lancar if margin_lancar > 0 else np.nan

st.markdown("##### 💰 Estimasi Dampak Finansial")
f1, f2, f3, f4 = st.columns(4)
f1.metric("Kerugian Macet Lolos (FN)", f"Rp {cost_fn:,.0f}",
          delta=f"{fn:,} nasabah × Rp {loss_per_default:,.0f}")
f2.metric("Biaya Peluang (FP)", f"Rp {cost_fp:,.0f}",
          delta=f"{fp:,} nasabah lancar ditolak × Rp {margin_lancar:,.0f}")
f3.metric("Total Biaya Kesalahan", f"Rp {total_cost:,.0f}",
          delta=f"Rasio FN:FP ≈ {cost_ratio:.1f}×" if not np.isnan(cost_ratio) else None)
f4.metric("Brier Score", f"{brier_val:.4f}",
          help="Kualitas probabilitas terkalibrasi; semakin kecil semakin baik.")

st.caption(
    "Rasio biaya FN:FP dihitung dari asumsi di atas (eksposur × LGD ÷ margin). "
    "Angka ini **berbeda** dari target NPL 15%: optimasi biaya memaksimalkan efisiensi, "
    "sedangkan target NPL membatasi default rate pada nasabah yang disetujui. "
    "Keduanya dilaporkan terpisah agar tidak tertukar."
)

# ------------------------------------------------------------
# Perbandingan model dan kebijakan pada target NPL 15%
# ------------------------------------------------------------
st.markdown("##### 🔍 Pembanding: Model Global dan Kebijakan per Segmen (target NPL 15%)")


def ringkas_kebijakan(y, proba, cluster, thresholds_map, global_thr):
    if thresholds_map is not None:
        cutoff = cluster.map(thresholds_map).fillna(global_thr).astype(float).values
    else:
        cutoff = np.full(len(y), float(global_thr))
    pred = (np.asarray(proba) >= cutoff).astype(int)
    approved = pred == 0
    npl = float(np.asarray(y)[approved].mean()) if approved.any() else np.nan
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=[1], zero_division=0)
    return {
        "Approval (%)": round(float(approved.mean()) * 100, 2),
        "Proksi NPL jumlah (%)": round(npl * 100, 2),
        "Penurunan proksi NPL (%)": round((1 - npl / np.mean(y)) * 100, 2) if np.mean(y) > 0 else np.nan,
        "Precision (%)": round(float(p[0]) * 100, 2),
        "Recall (%)": round(float(r[0]) * 100, 2),
        "F1 (%)": round(float(f[0]) * 100, 2),
        "ROC-AUC": round(roc_auc_score(y, proba), 4) if len(np.unique(y)) > 1 else np.nan,
    }


perbandingan = pd.DataFrame(
    {
        "Model per Segmen (Cluster-then-Predict) + kebijakan per segmen": ringkas_kebijakan(
            y_true_sim, df_filtered["proba_macet_model_per_segmen"].values,
            df_filtered["cluster"], NPL15_PER_CLUSTER, NPL15_GLOBAL
        ),
        "Global + Kebijakan per Segmen": ringkas_kebijakan(
            y_true_sim, df_filtered["proba_macet_global"].values,
            df_filtered["cluster"], GLOBAL_MODEL_PER_CLUSTER, NPL15_GLOBAL
        ),
    }
).T
st.dataframe(perbandingan, use_container_width=True)

experiment_comparison = metadata.get("experiment_comparison", {})
variant_metrics = experiment_comparison.get("variants", {})
variant_labels = {
    "a_global_satu_threshold": "a) Model Global + satu threshold",
    "b_global_threshold_per_segmen": "b) Model Global + threshold per segmen",
    "c_model_per_segmen_threshold_per_segmen": (
        "c) Model per Segmen + threshold per segmen"
    ),
    "d_global_plus_fitur_klaster": "d) Model Global + fitur klaster one-hot",
}
if variant_metrics:
    st.markdown("##### Perbandingan adil pada data uji")
    rows = []
    for key, label in variant_labels.items():
        metrics = variant_metrics.get(key)
        if metrics is not None:
            rows.append({
                "Varian": label,
                "Approval (%)": 100 * metrics.get("Approval", 0),
                "Proksi NPL jumlah (%)": 100 * metrics.get("Proksi NPL jumlah nasabah", 0),
                "Penurunan proksi NPL (%)": 100 * metrics.get("Penurunan proksi NPL", 0),
                "ROC-AUC": metrics.get("ROC-AUC"),
                "Brier": metrics.get("Brier"),
            })
    if rows:
        st.dataframe(pd.DataFrame(rows).set_index("Varian"), use_container_width=True)

if policy_df is not None and not policy_df.empty:
    st.markdown("##### 📉 Frontier: Approval Rate vs Target Penurunan NPL (data uji)")
    fig_frontier, ax_frontier = plt.subplots(figsize=(8.5, 4))
    for policy_name, label, color, marker in [
        ("global", "Global (satu threshold)", "#ff7f0e", "o"),
        ("per_cluster", "Per segmen (threshold berbeda)", "#1f77b4", "s"),
    ]:
        sub = policy_df[policy_df["policy"] == policy_name].sort_values("target_reduction")
        if not sub.empty:
            ax_frontier.plot(
                sub["target_reduction"] * 100, sub["approval_test"] * 100,
                marker=marker, lw=2, color=color, label=label,
            )
    ax_frontier.axvline(15, color="gray", ls="--", label="Target awal 15%")
    ax_frontier.set_xlabel("Target penurunan NPL (%)")
    ax_frontier.set_ylabel("Approval rate (%)")
    ax_frontier.set_title("Semakin agresif menurunkan NPL, semakin banyak nasabah ditolak",
                          fontsize=11, fontweight="bold")
    ax_frontier.grid(True, linestyle="--", alpha=0.4)
    ax_frontier.legend(fontsize=8)
    plt.tight_layout()
    st.pyplot(fig_frontier)

    st.markdown("**Rekomendasi threshold pada target 15%:**")
    rekomendasi = policy_df[np.isclose(policy_df["target_reduction"], 0.15)].copy()
    kolom_tampil = ["policy", "threshold_global", "thr_0", "thr_1", "thr_2",
                    "approval_test", "npl_test", "npl_reduction_test"]
    st.dataframe(rekomendasi[kolom_tampil].round(3), use_container_width=True)

    with st.expander("Lihat seluruh target penurunan NPL (5%–30%)"):
        st.dataframe(
            policy_df[["target_reduction"] + kolom_tampil].round(3).sort_values(
                ["target_reduction", "policy"]
            ),
            use_container_width=True,
        )

st.markdown("---")


# ==========================================
# 7. KINERJA & PANDUAN PER SEGMEN
# ==========================================
st.subheader("📋 3. Kinerja dan Panduan Kebijakan per Segmen")
st.caption(f"Menggunakan threshold aktif: {threshold_desc}")

kinerja_segmen = []
for c in sorted(df_filtered["cluster"].unique()):
    idx = df_filtered["cluster"] == c
    y_c = df_filtered.loc[idx, "y_risk"].astype(int).values
    pred_c = y_pred_sim[idx.values]
    p_c, r_c, f_c, _ = precision_recall_fscore_support(
        y_c, pred_c, labels=[1], zero_division=0
    )
    approved_c = pred_c == 0
    npl_c = float(y_c[approved_c].mean()) if approved_c.any() else np.nan
    kinerja_segmen.append({
        "Segmen": CLUSTER_LABELS.get(int(c), str(c)),
        "n": int(idx.sum()),
        "Default Rate (%)": round(float(y_c.mean()) * 100, 1),
        "Approval (%)": round(float(approved_c.mean()) * 100, 1),
        "Proksi NPL jumlah (%)": round(npl_c * 100, 1) if not np.isnan(npl_c) else np.nan,
        "Recall (%)": round(float(r_c[0]) * 100, 1),
        "Precision (%)": round(float(p_c[0]) * 100, 1),
        "F1 (%)": round(float(f_c[0]) * 100, 1),
    })
st.dataframe(pd.DataFrame(kinerja_segmen), use_container_width=True)

tab1, tab2, tab3 = st.tabs([
    "🔴 Cluster 1 (High Risk)",
    "🔵 Cluster 0 (Menengah)",
    "🟢 Cluster 2 (Mapan / Established)",
])

with tab1:
    st.markdown(f"""
    **Profil: Segmen Rawan / High Risk.** Default rate sekitar 65% (latih) dan 65% (uji).
    Segmen terbesar dan penyumbang mayoritas kredit macet.

    * **Threshold rekomendasi NPL 15%:** `{NPL15_PER_CLUSTER.get(1, 0.86):.2f}`.
      Threshold biaya optimal (FN = 3×FP) adalah `{COST_PER_CLUSTER.get(1, 0.25):.2f}`.
      Keduanya perlu dibedakan: yang pertama mengejar target NPL, yang kedua mengejar rasio biaya ilustratif.
    * **Plafon dan tenor:** batasi plafon baru, terapkan tenor pendek 6–12 bulan, dan *risk-based pricing*.
    * **Jaminan:** wajibkan agunan likuid atau penjamin sebelum persetujuan.
    * **Pemantauan:** prioritaskan verifikasi manual untuk nasabah yang berada di sekitar threshold.
    """)

with tab2:
    st.markdown(f"""
    **Profil: Segmen Menengah / Peminjam Standar.** Default rate sekitar 26% (latih dan uji).
    Skor kredit rata-rata tertinggi dan suku bunga terendah.

    * **Threshold rekomendasi NPL 15%:** `{NPL15_PER_CLUSTER.get(0, 0.99):.2f}`.
      Threshold biaya optimal: `{COST_PER_CLUSTER.get(0, 0.25):.2f}`.
    * **Limit proporsional:** jaga rasio cicilan terhadap pendapatan (PTI) < 25%.
    * **Peringatan dini:** notifikasi H-3 jatuh tempo dan opsi restrukturisasi tenor.
    * **Efisiensi:** segmen ini relatif aman, sehingga pengetatan berlebihan akan mengorbankan nasabah baik.
    """)

with tab3:
    st.markdown(f"""
    **Profil: Segmen Mapan / Established.** Default rate sekitar 27% (latih) dan 26% (uji) —
    **setara Cluster 0**, bukan segmen berisiko rendah. Keunggulannya adalah aset tabungan
    dan riwayat kredit yang lebih panjang.

    * **Threshold rekomendasi NPL 15%:** `{NPL15_PER_CLUSTER.get(2, 0.99):.2f}`.
      Threshold biaya optimal: `{COST_PER_CLUSTER.get(2, 0.24):.2f}`.
    * **Jangan melonggarkan threshold hanya karena label "Mapan".** Default rate segmen tetap tinggi.
    * **Persetujuan cepat selektif:** hanya untuk nasabah dengan probabilitas macet rendah menurut model terkalibrasi.
    * **Retensi:** tawarkan plafon lebih tinggi dan insentif bunga bagi nasabah yang benar-benar lolos kriteria risiko.
    """)

with st.expander("📌 Catatan metodologi dan batas interpretasi"):
    st.markdown("""
    * **Kalibrasi:** probabilitas `proba_macet` adalah hasil isotonic regression yang di-fit pada
      prediksi out-of-fold data latih. Tanpa kalibrasi, threshold seperti 0.23 tidak dapat
      ditafsirkan sebagai "risiko 23%".
    * **Threshold:** dipilih hanya dari data latih/OOF. Data uji dipakai untuk evaluasi akhir,
      sehingga angka approval/NPL di dashboard adalah estimasi out-of-sample.
    * **Hard rule kebijakan NPL:** nasabah dengan probabilitas macet terkalibrasi **≥ 0,99**
      otomatis ditolak, berapa pun target agregatnya.
    * **Guardrail per segmen:** pada kebijakan NPL-15% per segmen, NPL nasabah disetujui di
      **tiap segmen** juga harus ≤ target. Karena itu approval-nya lebih rendah daripada
      kebijakan global yang boleh "mensubsidi" segmen rawan dengan segmen aman.
    * **Struktur klaster lemah:** silhouette K=3 hanya sekitar 0.150 (K=2 sekitar 0.197).
      Segmentasi dipakai sebagai alat kebijakan, bukan bukti segmen alami yang terpisah sempurna.
    * **Cluster 2 bukan "Low Risk":** default rate-nya setara Cluster 0. Label "Mapan" hanya
      menggambarkan profil aset dan riwayat kredit.
    * **Simulasi biaya bersifat ilustratif:** ganti eksposur, LGD, dan margin dengan angka riil
      institusi. Rasio FN:FP tidak otomatis sama dengan target NPL.
    * **Bukan kausal:** kebijakan berbasis korelasi/prediksi. Perubahan limit, bunga, atau tenor
      dapat mengubah perilaku nasabah dan memerlukan uji terkontrol serta pemantauan drift.
    """)

st.caption(
    "Dashboard Proyek Data Science: Strategi Penurunan Risiko Kredit Macet "
    "Berdasarkan Segmentasi Perilaku Finansial Pelanggan © 2026"
)
