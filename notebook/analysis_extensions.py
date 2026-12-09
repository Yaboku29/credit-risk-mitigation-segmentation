"""Analisis lanjutan untuk eksperimen kebijakan kredit pada notebook."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    adjusted_rand_score,
    average_precision_score,
    brier_score_loss,
    precision_recall_fscore_support,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import cross_val_predict


@dataclass(frozen=True)
class AnalysisInputs:
    y_train: np.ndarray
    y_test: np.ndarray
    proba_train_global_oof: np.ndarray
    proba_test_global: np.ndarray
    proba_train_segment_oof: np.ndarray
    proba_test_segment: np.ndarray
    cluster_train: np.ndarray
    cluster_test: np.ndarray
    X_train_final: pd.DataFrame
    X_test_final: pd.DataFrame
    loan_train: np.ndarray
    loan_test: np.ndarray
    rate_test: np.ndarray
    age_employment_test: pd.DataFrame
    global_model_template: Any
    cv_tuning: Any
    baseline_npl_train: float
    baseline_npl_test: float
    random_state: int = 42
    hard_rule_pd: float = 0.99
    n_bootstrap: int = 1000


def _policy_metrics(
    y: np.ndarray, pred: np.ndarray, loan: np.ndarray
) -> dict[str, float | int]:
    approved = np.asarray(pred, dtype=int) == 0
    y = np.asarray(y, dtype=int)
    loan = np.asarray(loan, dtype=float)
    n_approved = int(approved.sum())
    approved_amount = float(loan[approved].sum())
    if n_approved:
        bad_count_rate = float(y[approved].mean())
        bad_value_rate = (
            float(np.dot(loan[approved], y[approved]) / approved_amount)
            if approved_amount > 0
            else float("nan")
        )
        bad_approved = int(y[approved].sum())
    else:
        bad_count_rate = float("nan")
        bad_value_rate = float("nan")
        bad_approved = 0
    return {
        "n_approved": n_approved,
        "n_bad_approved": bad_approved,
        "approval_rate": float(approved.mean()),
        "bad_rate_count": bad_count_rate,
        "bad_rate_value": bad_value_rate,
        "approved_amount": approved_amount,
    }


def _predict(
    probabilities: np.ndarray, clusters: np.ndarray, threshold: float | dict[int, float]
) -> np.ndarray:
    probabilities = np.asarray(probabilities, dtype=float)
    clusters = np.asarray(clusters, dtype=int)
    if isinstance(threshold, dict):
        cutoff = pd.Series(clusters).map(threshold).to_numpy(dtype=float)
    else:
        cutoff = np.full(len(probabilities), float(threshold))
    return (probabilities >= cutoff).astype(int)


def _threshold_global(
    y: np.ndarray, probability: np.ndarray, target: float, hard_rule: float
) -> float:
    grid = np.round(np.arange(0.0, hard_rule + 0.001, 0.01), 2)
    candidates = []
    for threshold in grid:
        approved = probability < threshold
        if approved.any() and y[approved].mean() <= target:
            candidates.append((float(approved.mean()), float(threshold)))
    return max(candidates)[1] if candidates else 0.0


def _threshold_global_guardrail(
    y: np.ndarray,
    probability: np.ndarray,
    clusters: np.ndarray,
    target: float,
    hard_rule: float,
) -> float:
    grid = np.round(np.arange(0.0, hard_rule + 0.001, 0.01), 2)
    best: tuple[float, float] | None = None
    for threshold in grid:
        approved = probability < threshold
        if not approved.any() or y[approved].mean() > target:
            continue
        if any(
            (approved & (clusters == cluster)).any()
            and y[approved & (clusters == cluster)].mean() > target
            for cluster in np.unique(clusters)
        ):
            continue
        candidate = (float(approved.mean()), float(threshold))
        if best is None or candidate[0] > best[0]:
            best = candidate
    return best[1] if best else 0.0


def _threshold_per_cluster(
    y: np.ndarray,
    probability: np.ndarray,
    clusters: np.ndarray,
    target: float,
    hard_rule: float,
) -> dict[int, float]:
    grid = np.round(np.arange(0.0, hard_rule + 0.001, 0.01), 2)
    cluster_ids = sorted(int(value) for value in np.unique(clusters))
    thresholds = {cluster: 0.0 for cluster in cluster_ids}
    for _ in range(10):
        changed = False
        for cluster in cluster_ids:
            in_cluster = clusters == cluster
            best_threshold = thresholds[cluster]
            best_approval = -1.0
            for threshold in grid:
                approved_cluster = probability[in_cluster] < threshold
                if (
                    approved_cluster.any()
                    and y[in_cluster][approved_cluster].mean() > target
                ):
                    continue
                candidate = dict(thresholds)
                candidate[cluster] = float(threshold)
                cutoff = pd.Series(clusters).map(candidate).to_numpy(dtype=float)
                approved = probability < cutoff
                if not approved.any() or y[approved].mean() > target:
                    continue
                if approved.mean() > best_approval:
                    best_threshold = float(threshold)
                    best_approval = float(approved.mean())
            if best_approval >= 0 and best_threshold != thresholds[cluster]:
                changed = True
            thresholds[cluster] = best_threshold
        if not changed:
            break
    return thresholds


def _frontier_row(
    inputs: AnalysisInputs,
    kind: str,
    value: float,
    train_target: float,
    policy: str,
    threshold: float | dict[int, float],
) -> dict[str, Any]:
    if policy == "global_aggregate":
        pred_train = _predict(
            inputs.proba_train_global_oof, inputs.cluster_train, threshold
        )
        pred_test = _predict(inputs.proba_test_global, inputs.cluster_test, threshold)
        binding = float(threshold) < inputs.hard_rule_pd - 1e-9
    else:
        pred_train = _predict(
            inputs.proba_train_global_oof, inputs.cluster_train, threshold
        )
        pred_test = _predict(inputs.proba_test_global, inputs.cluster_test, threshold)
        binding = any(
            float(value) < inputs.hard_rule_pd - 1e-9
            for value in threshold.values()
        )
    train_metrics = _policy_metrics(inputs.y_train, pred_train, inputs.loan_train)
    test_metrics = _policy_metrics(inputs.y_test, pred_test, inputs.loan_test)
    npl_count = test_metrics["bad_rate_count"]
    npl_value = test_metrics["bad_rate_value"]
    baseline_pct = inputs.baseline_npl_test * 100
    npl_count_pct = npl_count * 100 if np.isfinite(npl_count) else float("nan")
    lost_approval_pp = (1 - test_metrics["approval_rate"]) * 100
    drop_pp = baseline_pct - npl_count_pct
    return {
        "jenis_target": kind,
        "target": float(value),
        "target_npl_train_abs": float(train_target),
        "kebijakan": policy,
        "threshold_oof": (
            {str(key): float(item) for key, item in threshold.items()}
            if isinstance(threshold, dict)
            else float(threshold)
        ),
        "approval_uji_pct": test_metrics["approval_rate"] * 100,
        "proksi_npl_jumlah_uji_pct": npl_count_pct,
        "proksi_npl_nilai_uji_pct": (
            npl_value * 100 if np.isfinite(npl_value) else float("nan")
        ),
        "jumlah_disetujui_uji": test_metrics["n_approved"],
        "jumlah_macet_disetujui_uji": test_metrics["n_bad_approved"],
        "penurunan_npl_rel_uji_pct": (
            (1 - npl_count / inputs.baseline_npl_test) * 100
            if np.isfinite(npl_count)
            else float("nan")
        ),
        "approval_hilang_per_poin_npl_turun": (
            lost_approval_pp / drop_pp if drop_pp > 0 else float("nan")
        ),
        "target_mengikat_oof": bool(binding),
        "target_tercapai_oof": bool(
            train_metrics["bad_rate_count"] <= train_target
        )
        if np.isfinite(train_metrics["bad_rate_count"])
        else False,
    }


def _bootstrap_paired(
    inputs: AnalysisInputs,
    predictions: dict[str, np.ndarray],
    probabilities: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(inputs.random_state)
    pairs = [
        ("a_global_satu_threshold", "b_global_threshold_per_segmen"),
        ("a_global_satu_threshold", "c_model_per_segmen_threshold_per_segmen"),
        ("b_global_threshold_per_segmen", "c_model_per_segmen_threshold_per_segmen"),
    ]
    metrics = ["ROC-AUC", "Brier", "Approval (%)", "Proksi NPL jumlah (%)"]
    rows = []
    n = len(inputs.y_test)
    for name_a, name_b in pairs:
        draws: dict[str, list[float]] = {metric: [] for metric in metrics}
        for _ in range(inputs.n_bootstrap):
            index = rng.integers(0, n, n)
            y = inputs.y_test[index]
            if len(np.unique(y)) < 2:
                continue
            for name, output in ((name_a, "a"), (name_b, "b")):
                pred = predictions[name][index]
                probability = probabilities[name][index]
                approved = pred == 0
                values = {
                    "ROC-AUC": roc_auc_score(y, probability),
                    "Brier": brier_score_loss(y, probability),
                    "Approval (%)": approved.mean() * 100,
                    "Proksi NPL jumlah (%)": (
                        y[approved].mean() * 100 if approved.any() else float("nan")
                    ),
                }
                if output == "a":
                    values_a = values
                else:
                    values_b = values
            for metric in metrics:
                if np.isfinite(values_a[metric]) and np.isfinite(values_b[metric]):
                    draws[metric].append(values_a[metric] - values_b[metric])
        for metric, raw in draws.items():
            values = np.asarray(raw, dtype=float)
            p_value = min(
                1.0,
                2
                * min(
                    (int(np.sum(values <= 0)) + 1) / (len(values) + 1),
                    (int(np.sum(values >= 0)) + 1) / (len(values) + 1),
                ),
            )
            rows.append(
                {
                    "pasangan": f"{name_a} - {name_b}",
                    "metrik": metric,
                    "delta_rata_rata_A_minus_B": float(np.mean(values)),
                    "ci95_bawah": float(np.percentile(values, 2.5)),
                    "ci95_atas": float(np.percentile(values, 97.5)),
                    "p_value_bootstrap": float(p_value),
                    "p_value_display": (
                        "< 0,002"
                        if p_value <= 2 / (inputs.n_bootstrap + 1) + 1e-12
                        else f"{p_value:.3f}"
                    ),
                    "resample_valid": int(len(values)),
                }
            )
    return rows


def _bootstrap_cluster_npl(
    y: np.ndarray,
    pred: np.ndarray,
    clusters: np.ndarray,
    n_bootstrap: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    rows = []
    for cluster in sorted(int(value) for value in np.unique(clusters)):
        index = np.flatnonzero(clusters == cluster)
        approved = pred[index] == 0
        values = []
        for _ in range(n_bootstrap):
            sample = rng.choice(index, size=len(index), replace=True)
            approved_sample = pred[sample] == 0
            if approved_sample.any():
                values.append(float(y[sample][approved_sample].mean()))
        rows.append(
            {
                "klaster": cluster,
                "n_uji": int(len(index)),
                "n_disetujui": int(approved.sum()),
                "proksi_npl_jumlah": (
                    float(y[index][approved].mean()) if approved.any() else float("nan")
                ),
                "ci95_bawah": (
                    float(np.percentile(values, 2.5)) if values else float("nan")
                ),
                "ci95_atas": (
                    float(np.percentile(values, 97.5)) if values else float("nan")
                ),
                "jumlah_resample_valid": len(values),
            }
        )
    return rows


def _fairness_tables(
    inputs: AnalysisInputs, pred_b: np.ndarray
) -> dict[str, Any]:
    frame = inputs.age_employment_test.copy()
    frame["y_risk"] = inputs.y_test
    frame["cluster"] = inputs.cluster_test
    frame["approved"] = pred_b == 0
    frame["kelompok_usia"] = pd.cut(
        frame["usia"],
        bins=[0, 30, 45, 60, 120],
        labels=["<30", "30-44", "45-59", "60+"],
        right=False,
    )
    rows = []
    for (cluster, group), part in frame.groupby(
        ["cluster", "kelompok_usia"], observed=True
    ):
        approved = part["approved"]
        rows.append(
            {
                "Klaster": int(cluster),
                "Kelompok usia": str(group),
                "n": int(len(part)),
                "Approval (%)": float(approved.mean() * 100),
                "Proksi NPL jumlah nasabah (%)": (
                    float(part.loc[approved, "y_risk"].mean() * 100)
                    if approved.any()
                    else float("nan")
                ),
            }
        )
    age_table = pd.DataFrame(rows)
    within_rows = []
    for cluster, part in frame.groupby("cluster"):
        lt30 = part[part["usia"] < 30]
        age45plus = part[part["usia"] >= 45]
        lt30_rate = float(lt30["approved"].mean() * 100) if len(lt30) else float("nan")
        age45plus_rate = (
            float(age45plus["approved"].mean() * 100)
            if len(age45plus)
            else float("nan")
        )
        within_rows.append(
            {
                "klaster": int(cluster),
                "n_lt30": int(len(lt30)),
                "approval_lt30_pct": lt30_rate,
                "n_45plus": int(len(age45plus)),
                "approval_45plus_pct": age45plus_rate,
                "selisih_lt30_minus_45plus_pp": (
                    lt30_rate - age45plus_rate
                    if np.isfinite(lt30_rate) and np.isfinite(age45plus_rate)
                    else float("nan")
                ),
            }
        )
    n60 = frame[frame["usia"] >= 60].groupby("cluster").size()
    weights = n60 / n60.sum() if n60.sum() else pd.Series(dtype=float)
    lt30_cluster_rate = frame[frame["usia"] < 30].groupby("cluster")["approved"].mean()
    standardized = (
        float(
            sum(
                float(weights.get(cluster, 0.0))
                * float(lt30_cluster_rate.loc[cluster])
                for cluster in weights.index
            )
            * 100
        )
        if len(weights)
        else float("nan")
    )
    observed_lt30 = (
        float(frame.loc[frame["usia"] < 30, "approved"].mean() * 100)
        if (frame["usia"] < 30).any()
        else float("nan")
    )
    observed_60plus = (
        float(frame.loc[frame["usia"] >= 60, "approved"].mean() * 100)
        if (frame["usia"] >= 60).any()
        else float("nan")
    )
    work_rows = []
    for group, part in frame.groupby("status_pekerjaan", observed=True):
        approved = part["approved"]
        work_rows.append(
            {
                "status_pekerjaan": str(group),
                "n": int(len(part)),
                "approval_pct": float(approved.mean() * 100),
                "proksi_npl_jumlah_pct": (
                    float(part.loc[approved, "y_risk"].mean() * 100)
                    if approved.any()
                    else float("nan")
                ),
            }
        )
    return {
        "age_within_cluster": age_table.to_dict(orient="records"),
        "age_within_lt30_vs_45plus": within_rows,
        "age_standardization": {
            "approval_lt30_observed_pct": observed_lt30,
            "approval_60plus_observed_pct": observed_60plus,
            "cluster_weights_60plus": {
                str(key): float(value) for key, value in weights.items()
            },
            "approval_lt30_standardized_to_60plus_cluster_mix_pct": standardized,
            "standardized_lt30_minus_60plus_pp": (
                standardized - observed_60plus
                if np.isfinite(standardized) and np.isfinite(observed_60plus)
                else float("nan")
            ),
            "interpretation": (
                "Standardisasi langsung memakai komposisi klaster nasabah 60+; "
                "selisih usia di dalam klaster dilaporkan terpisah."
            ),
        },
        "employment": work_rows,
    }


def run_extended_analysis(inputs: AnalysisInputs) -> dict[str, Any]:
    y_train = np.asarray(inputs.y_train, dtype=int)
    y_test = np.asarray(inputs.y_test, dtype=int)
    p_train_global = np.asarray(inputs.proba_train_global_oof, dtype=float)
    p_test_global = np.asarray(inputs.proba_test_global, dtype=float)
    p_train_segment = np.asarray(inputs.proba_train_segment_oof, dtype=float)
    p_test_segment = np.asarray(inputs.proba_test_segment, dtype=float)
    cluster_train = np.asarray(inputs.cluster_train, dtype=int)
    cluster_test = np.asarray(inputs.cluster_test, dtype=int)
    target = inputs.baseline_npl_train * 0.85

    threshold_a = _threshold_global_guardrail(
        y_train, p_train_global, cluster_train, target, inputs.hard_rule_pd
    )
    threshold_b = _threshold_per_cluster(
        y_train, p_train_global, cluster_train, target, inputs.hard_rule_pd
    )
    threshold_c = _threshold_per_cluster(
        y_train, p_train_segment, cluster_train, target, inputs.hard_rule_pd
    )
    pred_a = _predict(p_test_global, cluster_test, threshold_a)
    pred_b = _predict(p_test_global, cluster_test, threshold_b)
    pred_c = _predict(p_test_segment, cluster_test, threshold_c)

    cluster_columns = [f"cluster_{cluster}" for cluster in sorted(np.unique(cluster_train))]
    ohe_train = pd.get_dummies(
        pd.Series(
            cluster_train, index=inputs.X_train_final.index, name="cluster"
        ),
        prefix="cluster",
        dtype=int,
    ).reindex(columns=cluster_columns, fill_value=0)
    ohe_test = pd.get_dummies(
        pd.Series(cluster_test, index=inputs.X_test_final.index, name="cluster"),
        prefix="cluster",
        dtype=int,
    ).reindex(columns=cluster_columns, fill_value=0)
    X_train_with_cluster = inputs.X_train_final.join(ohe_train)
    X_test_with_cluster = inputs.X_test_final.join(ohe_test)
    model_with_cluster = clone(inputs.global_model_template)
    model_with_cluster.fit(X_train_with_cluster, y_train)
    oof_raw = cross_val_predict(
        clone(inputs.global_model_template),
        X_train_with_cluster,
        y_train,
        cv=inputs.cv_tuning,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]
    calibrator_with_cluster = IsotonicRegression(out_of_bounds="clip").fit(
        oof_raw, y_train
    )
    p_test_with_cluster = calibrator_with_cluster.predict(
        model_with_cluster.predict_proba(X_test_with_cluster)[:, 1]
    )
    pred_d = _predict(p_test_with_cluster, cluster_test, threshold_a)

    names = {
        "a_global_satu_threshold": "a) Model Global + satu threshold",
        "b_global_threshold_per_segmen": "b) Model Global + threshold per segmen",
        "c_model_per_segmen_threshold_per_segmen": (
            "c) Model per Segmen + threshold per segmen"
        ),
        "d_global_plus_fitur_klaster": "d) Model Global + fitur klaster one-hot",
    }
    probabilities = {
        "a_global_satu_threshold": p_test_global,
        "b_global_threshold_per_segmen": p_test_global,
        "c_model_per_segmen_threshold_per_segmen": p_test_segment,
        "d_global_plus_fitur_klaster": np.asarray(p_test_with_cluster),
    }
    predictions = {
        "a_global_satu_threshold": pred_a,
        "b_global_threshold_per_segmen": pred_b,
        "c_model_per_segmen_threshold_per_segmen": pred_c,
        "d_global_plus_fitur_klaster": pred_d,
    }
    policies = {
        "global_aggregate_without_guardrail": (pred_a, p_test_global),
        "a_global_single_guardrail": (pred_a, p_test_global),
        "b_global_per_cluster_recommended": (pred_b, p_test_global),
        "c_segment_models_per_cluster": (pred_c, p_test_segment),
    }
    # Kebijakan agregat memiliki threshold OOF sendiri tanpa guardrail per klaster.
    threshold_aggregate = _threshold_global(
        y_train, p_train_global, target, inputs.hard_rule_pd
    )
    policies["global_aggregate_without_guardrail"] = (
        _predict(p_test_global, cluster_test, threshold_aggregate),
        p_test_global,
    )

    test_metrics = {
        name: _policy_metrics(y_test, pred, inputs.loan_test)
        for name, (pred, _) in policies.items()
    }
    variant_metrics = {}
    metric_table = {}
    policy_for_variant = {
        "a_global_satu_threshold": "a_global_single_guardrail",
        "b_global_threshold_per_segmen": "b_global_per_cluster_recommended",
        "c_model_per_segmen_threshold_per_segmen": "c_segment_models_per_cluster",
        "d_global_plus_fitur_klaster": "a_global_single_guardrail",
    }
    for key, label in names.items():
        probability = probabilities[key]
        pred = predictions[key]
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, pred, labels=[1], zero_division=0
        )
        metrics = (
            _policy_metrics(y_test, pred, inputs.loan_test)
            if key == "d_global_plus_fitur_klaster"
            else test_metrics[policy_for_variant[key]]
        )
        variant_metrics[key] = {
            "Precision": float(precision[0]),
            "Recall": float(recall[0]),
            "F1": float(f1[0]),
            "ROC-AUC": float(roc_auc_score(y_test, probability)),
            "PR-AUC": float(average_precision_score(y_test, probability)),
            "Brier": float(brier_score_loss(y_test, probability)),
            "Approval": metrics["approval_rate"],
            "Proksi NPL jumlah nasabah": metrics["bad_rate_count"],
            "Proksi NPL berbobot nilai": metrics["bad_rate_value"],
            "Penurunan proksi NPL": (
                1 - metrics["bad_rate_count"] / inputs.baseline_npl_test
                if np.isfinite(metrics["bad_rate_count"])
                else float("nan")
            ),
            "n_approved": metrics["n_approved"],
            "n_bad_approved": metrics["n_bad_approved"],
        }
        metric_table[label] = {
            "Approval (%)": metrics["approval_rate"] * 100,
            "Proksi NPL jumlah nasabah (%)": metrics["bad_rate_count"] * 100,
            "Proksi NPL berbobot nilai (%)": metrics["bad_rate_value"] * 100,
            "ROC-AUC": variant_metrics[key]["ROC-AUC"],
            "Brier": variant_metrics[key]["Brier"],
        }

    aggregate_pred, _ = policies["global_aggregate_without_guardrail"]
    aggregate_cluster = []
    for cluster in sorted(np.unique(cluster_test)):
        index = cluster_test == cluster
        approved = aggregate_pred[index] == 0
        y_cluster = y_test[index]
        loan_cluster = inputs.loan_test[index]
        amount = float(loan_cluster[approved].sum())
        aggregate_cluster.append(
            {
                "Klaster": int(cluster),
                "Jumlah uji": int(index.sum()),
                "Approval (%)": float(approved.mean() * 100),
                "Proksi NPL jumlah nasabah (%)": (
                    float(y_cluster[approved].mean() * 100)
                    if approved.any()
                    else float("nan")
                ),
                "Proksi NPL berbobot nilai (%)": (
                    float(np.dot(loan_cluster[approved], y_cluster[approved]) / amount * 100)
                    if amount > 0
                    else float("nan")
                ),
                "Default rate segmen (%)": float(y_cluster.mean() * 100),
            }
        )

    frontier = []
    for reduction in np.round(np.arange(0.05, 0.601, 0.05), 2):
        train_target = inputs.baseline_npl_train * (1 - float(reduction))
        global_threshold = _threshold_global(
            y_train, p_train_global, train_target, inputs.hard_rule_pd
        )
        cluster_threshold = _threshold_per_cluster(
            y_train, p_train_global, cluster_train, train_target, inputs.hard_rule_pd
        )
        frontier.append(
            _frontier_row(
                inputs,
                "penurunan_relatif",
                float(reduction),
                train_target,
                "global_aggregate",
                global_threshold,
            )
        )
        frontier.append(
            _frontier_row(
                inputs,
                "penurunan_relatif",
                float(reduction),
                train_target,
                "global_per_cluster",
                cluster_threshold,
            )
        )
    for absolute_target in [0.30, 0.25, 0.20, 0.15]:
        global_threshold = _threshold_global(
            y_train, p_train_global, absolute_target, inputs.hard_rule_pd
        )
        cluster_threshold = _threshold_per_cluster(
            y_train, p_train_global, cluster_train, absolute_target, inputs.hard_rule_pd
        )
        frontier.append(
            _frontier_row(
                inputs,
                "npl_absolut",
                absolute_target,
                absolute_target,
                "global_aggregate",
                global_threshold,
            )
        )
        frontier.append(
            _frontier_row(
                inputs,
                "npl_absolut",
                absolute_target,
                absolute_target,
                "global_per_cluster",
                cluster_threshold,
            )
        )
    frontier_table = pd.DataFrame(frontier)

    hard_sensitivity = []
    for hard_rule in [0.95, 0.97, 0.99]:
        high_count = int((p_test_global >= hard_rule).sum())
        global_threshold = _threshold_global(y_train, p_train_global, target, hard_rule)
        cluster_threshold = _threshold_per_cluster(
            y_train, p_train_global, cluster_train, target, hard_rule
        )
        for name, threshold in [
            ("global_aggregate_without_guardrail", global_threshold),
            ("b_global_per_cluster_recommended", cluster_threshold),
        ]:
            pred = _predict(p_test_global, cluster_test, threshold)
            hard_sensitivity.append(
                {
                    "hard_rule_pd": hard_rule,
                    "jumlah_pd_ge_batas_uji": high_count,
                    "persen_pd_ge_batas_uji": high_count / len(p_test_global) * 100,
                    "kebijakan": name,
                    "threshold_oof": (
                        {str(k): float(v) for k, v in threshold.items()}
                        if isinstance(threshold, dict)
                        else float(threshold)
                    ),
                    **_policy_metrics(y_test, pred, inputs.loan_test),
                }
            )

    no_rate_result = None
    if "suku_bunga" not in inputs.X_train_final.columns:
        raise ValueError("suku_bunga tidak ditemukan di fitur terpilih.")
    X_train_no_rate = inputs.X_train_final.drop(columns=["suku_bunga"])
    X_test_no_rate = inputs.X_test_final.drop(columns=["suku_bunga"])
    kmeans_no_rate = KMeans(
        n_clusters=3, n_init=10, random_state=inputs.random_state
    )
    clusters_train_no_rate = kmeans_no_rate.fit_predict(X_train_no_rate)
    clusters_test_no_rate = kmeans_no_rate.predict(X_test_no_rate)
    no_rate_rows = []
    for cluster in sorted(np.unique(clusters_test_no_rate)):
        mask = clusters_test_no_rate == cluster
        no_rate_rows.append(
            {
                "klaster_baru": int(cluster),
                "n_uji": int(mask.sum()),
                "default_rate_uji": float(y_test[mask].mean()),
            }
        )
    no_rate_result = {
        "ari_train_vs_klaster_asli_train": float(
            adjusted_rand_score(cluster_train, clusters_train_no_rate)
        ),
        "silhouette_train": float(
            silhouette_score(
                X_train_no_rate,
                clusters_train_no_rate,
                sample_size=10000,
                random_state=inputs.random_state,
            )
        ),
        "default_rate_uji_per_klaster_baru": no_rate_rows,
        "narrative": (
            "K-Means di-fit ulang pada data latih tanpa suku_bunga; random_state=42. "
            "Default rate klaster baru diukur pada data uji."
        ),
    }
    no_rate_classifier = clone(inputs.global_model_template)
    no_rate_classifier.fit(X_train_no_rate, y_train)
    no_rate_oof_raw = cross_val_predict(
        clone(inputs.global_model_template),
        X_train_no_rate,
        y_train,
        cv=inputs.cv_tuning,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]
    no_rate_calibrator = IsotonicRegression(out_of_bounds="clip").fit(
        no_rate_oof_raw, y_train
    )
    probability_no_rate = no_rate_calibrator.predict(
        no_rate_classifier.predict_proba(X_test_no_rate)[:, 1]
    )
    rate_sensitivity = {
        "dengan_suku_bunga": {
            "ROC-AUC": float(roc_auc_score(y_test, p_test_global)),
            "Brier": float(brier_score_loss(y_test, p_test_global)),
        },
        "tanpa_suku_bunga": {
            "ROC-AUC": float(roc_auc_score(y_test, probability_no_rate)),
            "Brier": float(brier_score_loss(y_test, probability_no_rate)),
        },
        "delta_tanpa_minus_dengan": {
            "ROC-AUC": float(
                roc_auc_score(y_test, probability_no_rate)
                - roc_auc_score(y_test, p_test_global)
            ),
            "Brier": float(
                brier_score_loss(y_test, probability_no_rate)
                - brier_score_loss(y_test, p_test_global)
            ),
        },
        "komposisi_klaster": (
            "Komposisi tetap karena K-Means tidak diubah pada eksperimen klasifikasi."
        ),
    }

    buffer_target = max(0.0, target - 0.025)
    buffer_threshold = _threshold_per_cluster(
        y_train, p_train_global, cluster_train, buffer_target, inputs.hard_rule_pd
    )
    pred_buffer = _predict(p_test_global, cluster_test, buffer_threshold)
    buffer_results = {
        "target_npl_train_abs": buffer_target,
        "threshold_oof": {
            str(key): float(value) for key, value in buffer_threshold.items()
        },
        "tanpa_buffer": test_metrics["b_global_per_cluster_recommended"],
        "dengan_buffer": _policy_metrics(y_test, pred_buffer, inputs.loan_test),
    }

    bootstrap_guardrail = _bootstrap_cluster_npl(
        y_test,
        pred_b,
        cluster_test,
        inputs.n_bootstrap,
        inputs.random_state,
    )

    financial_scenarios = []
    for policy_name, (pred, probability) in policies.items():
        approved = np.asarray(pred) == 0
        exposure = inputs.loan_test[approved]
        rate = np.asarray(inputs.rate_test, dtype=float)[approved] / 100.0
        pd_approved = np.asarray(probability, dtype=float)[approved]
        for tenor in [6, 12, 24]:
            interest = float(np.sum(exposure * rate * tenor / 12))
            for lgd in [0.30, 0.45, 0.70]:
                expected_loss = float(np.sum(exposure * pd_approved * lgd))
                financial_scenarios.append(
                    {
                        "kebijakan": policy_name,
                        "tenor_asumsi_bulan": tenor,
                        "lgd_asumsi": lgd,
                        "pendapatan_bunga_asumsi": interest,
                        "expected_loss_asumsi": expected_loss,
                        "laba_bersih_asumsi": interest - expected_loss,
                    }
                )
    scenarios = pd.DataFrame(financial_scenarios)
    financial_ranges = []
    for name, part in scenarios.groupby("kebijakan"):
        financial_ranges.append(
            {
                "kebijakan": name,
                "tenor_min_bulan": int(part["tenor_asumsi_bulan"].min()),
                "tenor_max_bulan": int(part["tenor_asumsi_bulan"].max()),
                "lgd_skenario": [0.30, 0.45, 0.70],
                "expected_loss_min": float(part["expected_loss_asumsi"].min()),
                "expected_loss_max": float(part["expected_loss_asumsi"].max()),
                "laba_bersih_min": float(part["laba_bersih_asumsi"].min()),
                "laba_bersih_max": float(part["laba_bersih_asumsi"].max()),
            }
        )

    age_data = _fairness_tables(inputs, pred_b)
    auc_delta_d_a = float(
        roc_auc_score(y_test, probabilities["d_global_plus_fitur_klaster"])
        - roc_auc_score(y_test, probabilities["a_global_satu_threshold"])
    )
    brier_delta_d_a = float(
        brier_score_loss(y_test, probabilities["d_global_plus_fitur_klaster"])
        - brier_score_loss(y_test, probabilities["a_global_satu_threshold"])
    )
    return {
        "hard_rule_pd": inputs.hard_rule_pd,
        "target_npl_train_abs": target,
        "thresholds": {
            "a_global_single_with_guardrail": float(threshold_a),
            "global_aggregate_reference": float(threshold_aggregate),
            "b_global_per_cluster": threshold_b,
            "c_segment_models": threshold_c,
        },
        "predictions": predictions,
        "probabilities": probabilities,
        "policy_predictions": policies,
        "policy_test_metrics": test_metrics,
        "variant_metrics": variant_metrics,
        "variant_metric_table": metric_table,
        "approval_npl_per_cluster_under_global_aggregate": aggregate_cluster,
        "paired_bootstrap": _bootstrap_paired(inputs, predictions, probabilities),
        "frontier": frontier_table,
        "hard_rule_sensitivity": hard_sensitivity,
        "cluster_without_interest_rate": no_rate_result,
        "classifier_without_interest_rate": rate_sensitivity,
        "guardrail_bootstrap_ci": bootstrap_guardrail,
        "buffer_policy": buffer_results,
        "financial_scenarios": financial_scenarios,
        "financial_ranges": financial_ranges,
        "fairness": age_data,
        "global_plus_cluster_feature_delta_vs_a": {
            "roc_auc": auc_delta_d_a,
            "brier": brier_delta_d_a,
        },
        "model_global_plus_cluster": model_with_cluster,
        "calibrator_global_plus_cluster": calibrator_with_cluster,
        "cluster_onehot_columns": cluster_columns,
    }
