"""Smoke test artefak notebook dan konsistensi kebijakan.

Jalankan dari root repositori: `pytest -q`
Tes ini tidak melatih ulang model; ia memeriksa artefak yang dihasilkan notebook.
"""

import json
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DASHBOARD = ROOT / "dashboard"
DATA_PATH = DASHBOARD / "data_dashboard.csv"
POLICY_PATH = DASHBOARD / "policy_npl_target.csv"
META_PATH = DASHBOARD / "model_metadata.json"
MODELS_PATH = ROOT / "models"
MODEL_ARTIFACT_PATH = MODELS_PATH / "credit_risk_pipeline.joblib"


def test_data_dashboard_schema():
    assert DATA_PATH.exists(), "Jalankan notebook Bab 8.7 untuk membuat data_dashboard.csv"
    df = pd.read_csv(DATA_PATH)

    required = {
        "split", "cluster", "cluster_nama", "y_risk", "proba_macet",
        "proba_macet_global", "skor_kredit", "tujuan_pinjaman", "tipe_produk",
        "rasio_hutang_terhadap_pendapatan", "jumlah_pinjaman",
    }
    assert required <= set(df.columns), required - set(df.columns)
    assert set(df["y_risk"].unique()) <= {0, 1}
    assert set(df["cluster"].unique()) <= {0, 1, 2}
    assert set(df["split"].unique()) == {"Data Latih", "Data Uji"}
    assert df["proba_macet"].between(0, 1).all()
    assert df["proba_macet_global"].between(0, 1).all()
    assert df["proba_macet"].notna().all()
    assert df["proba_macet_global"].notna().all()
    assert len(df) == 49_131


def test_cluster_labels_are_canonical():
    df = pd.read_csv(DATA_PATH)
    te = df[df["split"] == "Data Uji"]
    rates = te.groupby("cluster")["y_risk"].mean()

    # Konvensi proyek: Cluster 1 = High Risk (default rate tertinggi).
    assert int(rates.idxmax()) == 1
    assert rates.loc[1] > 0.5
    assert rates.loc[0] < 0.35
    assert rates.loc[2] < 0.35

    name1 = df.loc[df["cluster"] == 1, "cluster_nama"].dropna().iloc[0]
    assert "high risk" in name1.lower()


def test_cluster_two_is_not_low_risk():
    df = pd.read_csv(DATA_PATH)
    names = df.loc[df["cluster"] == 2, "cluster_nama"].dropna().unique()
    assert len(names) >= 1
    assert all("low risk" not in name.lower() for name in names)
    assert all("mapan" in name.lower() for name in names)


def test_policy_npl_target():
    assert POLICY_PATH.exists(), "Jalankan notebook Bab 8.7 untuk membuat policy_npl_target.csv"
    policy = pd.read_csv(POLICY_PATH)
    required = {
        "target_reduction", "policy", "threshold_global",
        "thr_0", "thr_1", "thr_2",
        "approval_test", "npl_test", "npl_reduction_test",
    }
    assert required <= set(policy.columns), required - set(policy.columns)
    assert set(policy["policy"].unique()) == {"global", "per_cluster"}

    target = policy[np.isclose(policy["target_reduction"], 0.15)]
    assert len(target) == 2  # global + per_cluster
    assert target["approval_test"].between(0, 1).all()
    assert target["npl_test"].between(0, 1).all()
    # NPL kebijakan harus di bawah baseline (target reduksi positif).
    assert (target["npl_reduction_test"] > 0.05).all()

    per_cluster = target[target["policy"] == "per_cluster"].iloc[0]
    for col in ["thr_0", "thr_1", "thr_2"]:
        assert 0 < per_cluster[col] <= 1


def test_policy_meets_npl15_on_test():
    policy = pd.read_csv(POLICY_PATH)
    df = pd.read_csv(DATA_PATH)
    te = df[df["split"] == "Data Uji"]
    baseline = te["y_risk"].mean()
    target_npl = baseline * 0.85

    rows = policy[np.isclose(policy["target_reduction"], 0.15)]
    assert (rows["npl_test"] <= target_npl + 1e-9).all()

    # Guardrail per segmen: NPL nasabah disetujui di tiap segmen <= target
    # (dengan toleransi sampling kecil pada data uji).
    per = rows[rows["policy"] == "per_cluster"].iloc[0]
    thr = {0: per["thr_0"], 1: per["thr_1"], 2: per["thr_2"]}
    approved = te["proba_macet"].values < te["cluster"].map(thr).values
    for c in [0, 1, 2]:
        mask = (te["cluster"].values == c) & approved
        if mask.any():
            assert te.loc[mask, "y_risk"].mean() <= target_npl + 0.02


def test_metadata_thresholds():
    assert META_PATH.exists(), "Jalankan notebook Bab 8.7 untuk membuat model_metadata.json"
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))

    assert meta["npl_target_reduction"] == 0.15
    thresholds = meta["thresholds"]
    for key in ["npl15_per_cluster", "cost_optimal"]:
        assert set(thresholds[key]) == {"0", "1", "2"}
        assert all(0 < float(v) <= 1 for v in thresholds[key].values())
    assert 0 < float(thresholds["npl15_global"]) <= 1
    assert 0 < float(thresholds["cost_optimal_global"]) <= 1
    assert 0 < float(meta["baseline_npl_test"]) < 1
    assert meta["cluster_names"]["1"].lower().startswith("cluster 1 (high risk")
    assert set(thresholds["global_model_per_cluster"]) == {"0", "1", "2"}
    assert all(0 < float(v) <= 0.99 for v in thresholds["global_model_per_cluster"].values())
    experiment_thresholds = meta["experiment_comparison"]["thresholds"]
    assert thresholds["global_model_per_cluster"] == experiment_thresholds["b_global_per_cluster"]
    assert thresholds["npl15_per_cluster"] == experiment_thresholds["c_segment_models"]
    assert float(thresholds["npl15_global"]) == float(
        experiment_thresholds["global_aggregate_reference"]
    )
    assert 0 < float(experiment_thresholds["a_global_single_with_guardrail"]) <= 0.99
    assert meta["model_count"]["total_models"] == 5
    assert meta["model_naming"]["per_segment"] == "Model per Segmen (Cluster-then-Predict)"
    assert set(meta["experiment_comparison"]["variants"]) == {
        "a_global_satu_threshold",
        "b_global_threshold_per_segmen",
        "c_model_per_segmen_threshold_per_segmen",
        "d_global_plus_fitur_klaster",
    }


def test_persisted_model_and_scorer():
    assert MODELS_PATH.is_dir(), "Jalankan notebook Bab 8.7 untuk membuat models/"
    assert MODEL_ARTIFACT_PATH.is_file(), "Artefak pipeline model belum dibuat."
    spec = importlib.util.spec_from_file_location(
        "credit_risk_scoring", MODELS_PATH / "scoring.py"
    )
    scoring = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scoring)

    sample = pd.read_csv(ROOT / "data" / "data.csv").drop(
        columns=["status_pinjaman"], errors="ignore"
    ).head(5)
    scored = scoring.skor_nasabah(sample)

    assert len(scored) == len(sample)
    assert {
        "klaster",
        "probabilitas_macet_terkalibrasi",
        "threshold_kebijakan",
        "keputusan",
    } <= set(scored.columns)
    assert scored["klaster"].isin([0, 1, 2]).all()
    assert scored["probabilitas_macet_terkalibrasi"].between(0, 1).all()
    assert scored["keputusan"].isin(["setujui", "tolak"]).all()
    assert scored["threshold_kebijakan"].between(0, 0.99).all()
    expected_decision = np.where(
        (scored["probabilitas_macet_terkalibrasi"] >= 0.99)
        | (
            scored["probabilitas_macet_terkalibrasi"]
            >= scored["threshold_kebijakan"]
        ),
        "tolak",
        "setujui",
    )
    assert np.array_equal(scored["keputusan"].to_numpy(), expected_decision)

    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    assert scored["threshold_kebijakan"].map(float).isin(
        [float(v) for v in meta["thresholds"]["global_model_per_cluster"].values()]
    ).all()


def test_dashboard_has_no_silent_raw_fallback():
    source = (DASHBOARD / "dashboard.py").read_text(encoding="utf-8")
    assert "Cluster 2 (Low Risk" not in source
    assert "data_dashboard.csv" in source
    assert "st.stop()" in source
