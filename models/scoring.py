"""Skoring nasabah memakai artefak model yang dihasilkan notebook."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd


MODEL_PATH = Path(__file__).with_name("credit_risk_pipeline.joblib")


def skor_nasabah(df_baru: pd.DataFrame) -> pd.DataFrame:
    """Kembalikan segmen, probabilitas macet terkalibrasi, dan keputusan kredit."""
    if not isinstance(df_baru, pd.DataFrame):
        raise TypeError("df_baru harus berupa pandas.DataFrame.")
    if df_baru.empty:
        raise ValueError("df_baru tidak boleh kosong.")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Artefak model tidak ditemukan: {MODEL_PATH}. Jalankan notebook sampai Bab 8.7."
        )

    bundle = joblib.load(MODEL_PATH)
    kolom_wajib = bundle["kolom_input"]
    hilang = sorted(set(kolom_wajib) - set(df_baru.columns))
    if hilang:
        raise ValueError(f"Kolom input wajib tidak tersedia: {hilang}")

    X = df_baru.loc[:, kolom_wajib].copy()
    for kolom in X.select_dtypes(include=["object", "string"]).columns:
        X[kolom] = X[kolom].str.strip()

    fitur_turunan = bundle["fitur_turunan"]
    X[fitur_turunan["rasio_tabungan_terhadap_pinjaman"]] = (
        X["aset_tabungan"] / (X["jumlah_pinjaman"] + 1)
    )
    X[fitur_turunan["beban_finansial_total"]] = (
        X["rasio_hutang_terhadap_pendapatan"]
        + X["rasio_pinjaman_terhadap_pendapatan"]
    )
    X = X.reindex(columns=bundle["kolom_model_input"])

    mode_pekerjaan = bundle["modus_status_pekerjaan"]
    X["status_pekerjaan"] = X["status_pekerjaan"].fillna(mode_pekerjaan)
    median_usia = bundle["median_usia_per_pekerjaan"]
    usia_global = bundle["median_usia_global"]
    X["usia"] = (
        X["usia"]
        .fillna(X["status_pekerjaan"].map(median_usia))
        .fillna(usia_global)
        .round()
        .astype(int)
    )

    for kolom, (batas_bawah, batas_atas) in bundle["batas_iqr"].items():
        X[kolom] = X[kolom].clip(batas_bawah, batas_atas)

    X_prep = bundle["preprocessor"].transform(X)
    X_prep = pd.DataFrame(
        X_prep,
        columns=bundle["kolom_prep"],
        index=X.index,
    )
    X_final = X_prep.loc[:, bundle["fitur_terpilih"]]

    label_kmeans = bundle["kmeans"].predict(X_final)
    klaster = pd.Series(label_kmeans, index=X.index).map(bundle["peta_kanonik"])
    proba_raw = bundle["model_global"].predict_proba(X_final)[:, 1]
    proba_macet = bundle["kalibrator_global"].predict(proba_raw)
    threshold = klaster.map(bundle["threshold_per_klaster"]).to_numpy(dtype=float)
    hard_rule_pd = float(bundle["hard_rule_pd"])

    keputusan = np.where(
        (proba_macet >= hard_rule_pd) | (proba_macet >= threshold),
        "tolak",
        "setujui",
    )
    return pd.DataFrame(
        {
            "klaster": klaster.astype(int),
            "probabilitas_macet_terkalibrasi": proba_macet.astype(float),
            "threshold_kebijakan": threshold,
            "keputusan": keputusan,
        },
        index=df_baru.index,
    )
