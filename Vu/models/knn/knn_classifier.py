"""K-Nearest Neighbors (KNN) Classification Pipeline for FDA AEMS (FAERS) Data.

Implements Section 8 (Classification) for predicting recorded Death or
Hospitalization (target_DE_HO) on surviving FDA AEMS reports from 2024Q3-2025Q2:
- Chronological fda_dt train / validation / test split (no random leakage).
- Leakage-free feature engineering restricted to Section 2.3 candidate predictors.
- Majority-class baseline comparison.
- Exact brute-force KNN hyperparameter search (k, weights, feature scaling) on
  the chronological validation quarter (2025Q1).
- Held-out test evaluation (2025Q2): ROC-AUC, PR-AUC, Accuracy, F1, Precision,
  Recall, Brier score, confusion matrix, ROC/PR/calibration curves.
- Permutation feature importance mapped back to source predictors.
- Subgroup and outcome-profile error analysis (False Positives vs False Negatives).
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


# Palette aligned with existing Vu/ figures
MAROON = "#500000"
SLATE = "#2E4057"
TEAL = "#048A81"
AMBER = "#F4A261"
GRAY = "#7F8C8D"

SOURCE_PREDICTORS = (
    "age_years",
    "age_grp",
    "sex",
    "wt_kg",
    "n_drugs",
    "n_suspect_drugs",
    "n_drug_rows",
    "n_route_codes",
    "route_codes",
    "occp_cod",
    "reporter_country",
    "rpsr_codes",
)

OUTCOME_COLUMNS = (
    "outc_DE",
    "outc_HO",
    "outc_LT",
    "outc_DS",
    "outc_CA",
    "outc_RI",
    "outc_OT",
)

WEIGHT_FACTORS = {"KG": 1.0, "LBS": 0.45359237, "GMS": 0.001}
AGE_CLIP_BOUNDS = (0.0, 120.0)
LOG1P_COUNT_COLS = ("n_drugs", "n_suspect_drugs", "n_drug_rows", "n_route_codes")
CONTINUOUS_COLS = ("age_years", "wt_kg") + LOG1P_COUNT_COLS


def load_classification_data(
    data_path: str | Path = "exports/views/REPORT_ANALYSIS.csv",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load REPORT_ANALYSIS view, exclude unlabeled reports, and parse predictors.

    Reports without a valid outcome code (target_DE_HO is missing) are excluded
    per Section 2.3 and Section 8; exact exclusion counts are returned for audit.
    """
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Export file not found at {path.resolve()}")

    usecols = [
        "primaryid",
        "fda_dt",
        "target_DE_HO",
        "age_years",
        "age_grp",
        "sex",
        "wt",
        "wt_cod",
        "n_drugs",
        "n_suspect_drugs",
        "n_drug_rows",
        "n_route_codes",
        "route_codes",
        "occp_cod",
        "reporter_country",
        "rpsr_codes",
        *OUTCOME_COLUMNS,
    ]
    raw = pd.read_csv(
        path,
        usecols=usecols,
        dtype="string",
        keep_default_na=False,
        na_values=[""],
        low_memory=False,
    )
    total_retained = len(raw)

    labeled = raw[raw["target_DE_HO"].notna()].copy()
    excluded_unlabeled = total_retained - len(labeled)

    labeled["fda_dt"] = pd.to_datetime(labeled["fda_dt"], format="%Y-%m-%d", errors="coerce")
    missing_fda_dt = int(labeled["fda_dt"].isna().sum())
    if missing_fda_dt > 0:
        labeled = labeled[labeled["fda_dt"].notna()].copy()

    labeled["target_DE_HO"] = pd.to_numeric(labeled["target_DE_HO"], errors="raise").astype(np.int8)
    for col in ("age_years", "wt", "n_drugs", "n_suspect_drugs", "n_drug_rows", "n_route_codes"):
        labeled[col] = pd.to_numeric(labeled[col], errors="coerce")

    wt_factor = labeled["wt_cod"].str.upper().map(WEIGHT_FACTORS)
    labeled["wt_kg"] = labeled["wt"] * wt_factor

    n_pos = int(labeled["target_DE_HO"].sum())
    n_neg = int((labeled["target_DE_HO"] == 0).sum())
    audit = {
        "total_retained_reports": total_retained,
        "excluded_no_valid_outcome": excluded_unlabeled,
        "excluded_no_valid_outcome_pct": round(excluded_unlabeled / total_retained * 100.0, 2),
        "excluded_missing_fda_dt": missing_fda_dt,
        "modeled_reports": len(labeled),
        "positive_DE_HO": n_pos,
        "negative_other_outcome": n_neg,
        "positive_rate_pct": round(n_pos / len(labeled) * 100.0, 2),
    }
    return labeled, audit


def chronological_split(
    df: pd.DataFrame,
    val_start: str = "2025-01-01",
    test_start: str = "2025-04-01",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split labeled reports chronologically by fda_dt into Train / Val / Test."""
    val_dt = pd.Timestamp(val_start)
    test_dt = pd.Timestamp(test_start)

    train_df = df[df["fda_dt"] < val_dt].copy()
    val_df = df[(df["fda_dt"] >= val_dt) & (df["fda_dt"] < test_dt)].copy()
    test_df = df[df["fda_dt"] >= test_dt].copy()

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError("One or more chronological splits are empty.")
    if train_df["fda_dt"].max() >= val_df["fda_dt"].min():
        raise ValueError("Train and validation dates overlap.")
    if val_df["fda_dt"].max() >= test_df["fda_dt"].min():
        raise ValueError("Validation and test dates overlap.")

    train_val_df = df[df["fda_dt"] < test_dt].copy()
    total_n = len(df)
    summary_rows = []
    for name, frame in (
        ("Train (<=2024Q4)", train_df),
        ("Validation (2025Q1)", val_df),
        ("Train+Val (<=2025Q1)", train_val_df),
        ("Test (2025Q2)", test_df),
        ("All Labeled", df),
    ):
        n_rows = len(frame)
        n_pos = int(frame["target_DE_HO"].sum())
        n_neg = n_rows - n_pos
        summary_rows.append({
            "Split": name,
            "Min fda_dt": frame["fda_dt"].min().strftime("%Y-%m-%d"),
            "Max fda_dt": frame["fda_dt"].max().strftime("%Y-%m-%d"),
            "Reports": n_rows,
            "Share of Labeled (%)": round(n_rows / total_n * 100.0, 2),
            "Positive (DE/HO)": n_pos,
            "Negative (Other Valid)": n_neg,
            "Positive Rate (%)": round(n_pos / n_rows * 100.0, 2),
        })
    split_summary = pd.DataFrame(summary_rows)
    return train_df, val_df, test_df, split_summary


@dataclass
class FeaturePreprocessor:
    """Leakage-free feature transformer fit strictly on training data.

    Converts Section 2.3 candidate predictors into a compact float32 matrix
    suitable for distance-based KNN without outcome leakage.
    """

    top_n_countries: int = 15
    top_n_routes: int = 15
    scale_binary: bool = False

    age_median_: float = 60.0
    wt_lower_: float = 1.0
    wt_upper_: float = 250.0
    wt_median_: float = 70.0
    top_countries_: list[str] = field(default_factory=list)
    top_routes_: list[str] = field(default_factory=list)
    rpsr_tokens_: list[str] = field(default_factory=list)
    scaler_: StandardScaler = field(default_factory=StandardScaler)
    feature_names_: list[str] = field(default_factory=list)

    @staticmethod
    def _count_tokens(series: pd.Series) -> Counter:
        counts: Counter = Counter()
        for value in series.dropna():
            if isinstance(value, tuple):
                counts.update(value)
            else:
                counts.update(tok for tok in str(value).split(";") if tok)
        return counts

    @staticmethod
    def _token_sets(series: pd.Series) -> list[set[str]]:
        out: list[set[str]] = []
        for value in series.fillna(""):
            if not value:
                out.append(set())
            elif isinstance(value, tuple):
                out.append(set(value))
            else:
                out.append({tok for tok in str(value).split(";") if tok})
        return out

    def fit(self, df: pd.DataFrame) -> FeaturePreprocessor:
        age_clipped = df["age_years"].clip(*AGE_CLIP_BOUNDS)
        self.age_median_ = float(age_clipped.median())

        wt_valid = df["wt_kg"].dropna()
        self.wt_lower_ = float(wt_valid.quantile(0.001))
        self.wt_upper_ = float(wt_valid.quantile(0.999))
        wt_clipped = df["wt_kg"].clip(self.wt_lower_, self.wt_upper_)
        self.wt_median_ = float(wt_clipped.median())

        self.top_countries_ = (
            df["reporter_country"].dropna().value_counts().head(self.top_n_countries).index.tolist()
        )
        route_counts = self._count_tokens(df["route_codes"])
        self.top_routes_ = [tok for tok, _ in route_counts.most_common(self.top_n_routes)]

        rpsr_counts = self._count_tokens(df["rpsr_codes"])
        self.rpsr_tokens_ = [tok for tok, cnt in rpsr_counts.most_common() if cnt >= 10]

        raw_matrix = self._build_raw_frame(df)
        self.feature_names_ = list(raw_matrix.columns)
        scale_cols = self.feature_names_ if self.scale_binary else list(CONTINUOUS_COLS)
        self.scaler_ = StandardScaler().fit(raw_matrix[scale_cols].to_numpy(dtype=np.float64))
        return self

    def _build_raw_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        cols: dict[str, np.ndarray] = {}

        age = df["age_years"].clip(*AGE_CLIP_BOUNDS)
        cols["age_missing"] = age.isna().to_numpy(dtype=np.float32)
        cols["age_years"] = age.fillna(self.age_median_).to_numpy(dtype=np.float32)

        wt = df["wt_kg"].clip(self.wt_lower_, self.wt_upper_)
        cols["wt_missing"] = wt.isna().to_numpy(dtype=np.float32)
        cols["wt_kg"] = wt.fillna(self.wt_median_).to_numpy(dtype=np.float32)

        for count_col in LOG1P_COUNT_COLS:
            vals = df[count_col].fillna(0).clip(lower=0).to_numpy(dtype=np.float32)
            cols[count_col] = np.log1p(vals)

        for cat_col, allowed in (
            ("sex", ("F", "M")),
            ("age_grp", ("N", "I", "C", "T", "A", "E")),
            ("occp_cod", ("CN", "MD", "HP", "PH", "LW")),
        ):
            series = df[cat_col].fillna("Missing")
            for val in allowed:
                cols[f"{cat_col}_{val}"] = (series == val).to_numpy(dtype=np.float32)
            cols[f"{cat_col}_Missing"] = (series == "Missing").to_numpy(dtype=np.float32)

        country = df["reporter_country"].fillna("Missing")
        for code in self.top_countries_:
            cols[f"country_{code}"] = (country == code).to_numpy(dtype=np.float32)
        cols["country_Other"] = (
            (~country.isin(self.top_countries_)) & (country != "Missing")
        ).to_numpy(dtype=np.float32)
        cols["country_Missing"] = (country == "Missing").to_numpy(dtype=np.float32)

        route_sets = self._token_sets(df["route_codes"])
        top_route_set = set(self.top_routes_)
        cols["route_Missing"] = np.array([len(s) == 0 for s in route_sets], dtype=np.float32)
        for tok in self.top_routes_:
            cols[f"route_{tok}"] = np.array([tok in s for s in route_sets], dtype=np.float32)
        cols["route_Other"] = np.array(
            [bool(s - top_route_set) for s in route_sets], dtype=np.float32
        )

        rpsr_sets = self._token_sets(df["rpsr_codes"])
        known_rpsr = set(self.rpsr_tokens_)
        cols["rpsr_Missing"] = np.array([len(s) == 0 for s in rpsr_sets], dtype=np.float32)
        for tok in self.rpsr_tokens_:
            cols[f"rpsr_{tok}"] = np.array([tok in s for s in rpsr_sets], dtype=np.float32)
        cols["rpsr_Other"] = np.array(
            [bool(s - known_rpsr) for s in rpsr_sets], dtype=np.float32
        )

        return pd.DataFrame(cols, index=df.index)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        frame = self._build_raw_frame(df)
        scale_cols = self.feature_names_ if self.scale_binary else list(CONTINUOUS_COLS)
        scaled_vals = self.scaler_.transform(frame[scale_cols].to_numpy(dtype=np.float64)).astype(
            np.float32
        )
        if self.scale_binary:
            return scaled_vals
        frame = frame.copy()
        for idx, col in enumerate(scale_cols):
            frame[col] = scaled_vals[:, idx]
        return frame.to_numpy(dtype=np.float32)


def get_feature_catalog() -> pd.DataFrame:
    """Return the Section 8.3 feature table documenting non-circular predictors."""
    rows = [
        ("age_years", "Patient Demographics", "Float64 (clipped [0, 120] + missing flag)",
         "Standardized numeric age in years; records patient age prior to/at event, not outcome."),
        ("age_grp", "Patient Demographics", "Categorical (one-hot + Missing)",
         "FDA age group code (N, I, C, T, A, E); demographic stratum, not an outcome."),
        ("sex", "Patient Demographics", "Categorical (one-hot + Missing)",
         "Patient sex (F, M, Missing); baseline demographic attribute, not an outcome."),
        ("wt_kg (wt + wt_cod)", "Patient Demographics", "Float64 (KG-standardized + missing flag)",
         "Patient weight converted to kg using wt_cod; physical baseline, not an outcome."),
        ("n_drugs", "Drug Profile", "Int64 (log1p + scaled)",
         "Distinct drug_seq entries per report; reflects medication count, not outcome codes."),
        ("n_suspect_drugs", "Drug Profile", "Int64 (log1p + scaled)",
         "Distinct PS/SS suspect drug sequences; reflects reporter attribution, not outcome."),
        ("n_drug_rows", "Drug Profile", "Int64 (log1p + scaled)",
         "Source DRUG row volume per report; captures regimen detail, not outcome."),
        ("n_route_codes", "Drug Profile", "Int64 (log1p + scaled)",
         "Distinct nonmissing administration route count; drug delivery attribute, not outcome."),
        ("route_codes", "Drug Profile", "Tuple -> multi-hot (top 15 + Other + Missing)",
         "Distinct administration routes (e.g., Oral, IV, Subcutaneous); delivery pathway, not outcome."),
        ("occp_cod", "Report Metadata", "Categorical (one-hot + Missing)",
         "Submitter occupation (CN, MD, HP, PH, LW); identifies who filed the report, not outcome."),
        ("reporter_country", "Report Metadata", "Categorical -> one-hot (top 15 + Other + Missing)",
         "Country of reporter; geographic reporting origin, not outcome."),
        ("rpsr_codes", "Report Metadata", "Tuple -> multi-hot (HP, CSM, FGN + Other + Missing)",
         "Report source codes from RPSR table; administrative channel, not outcome."),
    ]
    return pd.DataFrame(
        rows,
        columns=["Feature", "Category", "Data Type & Encoding", "Non-Circularity Confirmation"],
    )


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute primary (ROC-AUC) and secondary classification metrics."""
    return {
        "ROC-AUC": float(roc_auc_score(y_true, y_prob)),
        "PR-AUC": float(average_precision_score(y_true, y_prob)),
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "Brier": float(brier_score_loss(y_true, y_prob)),
    }


def _batched_kneighbors(
    nn_model: NearestNeighbors,
    X_query: np.ndarray,
    batch_size: int = 25000,
) -> tuple[np.ndarray, np.ndarray]:
    """Query exact neighbors in chunks to keep memory overhead low."""
    n_samples = len(X_query)
    k = nn_model.n_neighbors
    dists = np.empty((n_samples, k), dtype=np.float32)
    indices = np.empty((n_samples, k), dtype=np.int32)
    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        d_chunk, idx_chunk = nn_model.kneighbors(X_query[start:end], return_distance=True)
        dists[start:end] = d_chunk
        indices[start:end] = idx_chunk
    return dists, indices


def _probs_from_neighbors(
    y_ref: np.ndarray,
    dists: np.ndarray,
    indices: np.ndarray,
    k: int,
    weights: str,
    exclude_self: bool = False,
) -> np.ndarray:
    """Compute positive-class probability estimates from precomputed neighbors."""
    start_col = 1 if exclude_self else 0
    end_col = k + start_col
    neigh_y = y_ref[indices[:, start_col:end_col]].astype(np.float32)
    if weights == "uniform":
        return neigh_y.mean(axis=1)
    if weights == "distance":
        w = 1.0 / np.maximum(dists[:, start_col:end_col], 1e-6)
        return (neigh_y * w).sum(axis=1) / w.sum(axis=1)
    raise ValueError(f"Unsupported weights: {weights}")


def evaluate_baseline(
    y_train: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
) -> tuple[dict[str, float], dict[str, float]]:
    """Evaluate majority-class baseline on chronological validation and test sets."""
    dummy = DummyClassifier(strategy="most_frequent").fit(
        np.zeros((len(y_train), 1), dtype=np.float32), y_train
    )
    results = {}
    for split_name, y_split in (("Validation", y_val), ("Test", y_test)):
        probs = dummy.predict_proba(np.zeros((len(y_split), 1)))[:, 1]
        preds = dummy.predict(np.zeros((len(y_split), 1)))
        results[split_name] = compute_classification_metrics(y_split, probs, preds)
    return results["Validation"], results["Test"]


def tune_knn_chronological(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    k_grid: tuple[int, ...] = (5, 11, 21, 35, 51, 75, 101, 151),
    weights_grid: tuple[str, ...] = ("uniform", "distance"),
    scaling_grid: tuple[bool, ...] = (False, True),
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Tune scaling, k, and neighbor weighting on the chronological 2025Q1 validation set."""
    y_tr = train_df["target_DE_HO"].to_numpy(dtype=np.int8)
    y_va = val_df["target_DE_HO"].to_numpy(dtype=np.int8)
    max_k = max(k_grid)

    records = []
    for scale_binary in scaling_grid:
        scaling_label = "all_features" if scale_binary else "continuous_only"
        prep = FeaturePreprocessor(scale_binary=scale_binary).fit(train_df)
        X_tr = prep.transform(train_df)
        X_va = prep.transform(val_df)

        nn = NearestNeighbors(
            n_neighbors=max_k, algorithm="brute", metric="euclidean", n_jobs=-1
        ).fit(X_tr)
        dists, indices = _batched_kneighbors(nn, X_va)

        for weights in weights_grid:
            for k in k_grid:
                y_prob = _probs_from_neighbors(y_tr, dists, indices, k=k, weights=weights)
                y_pred = (y_prob >= 0.5).astype(np.int8)
                metrics = compute_classification_metrics(y_va, y_prob, y_pred)
                records.append({
                    "scaling": scaling_label,
                    "scale_binary": scale_binary,
                    "weights": weights,
                    "n_neighbors": k,
                    **{f"Val {m}": round(v, 6) for m, v in metrics.items()},
                })

    tuning_df = pd.DataFrame(records).sort_values("Val ROC-AUC", ascending=False).reset_index(drop=True)
    best_row = tuning_df.iloc[0]
    best_cfg = {
        "scaling": str(best_row["scaling"]),
        "scale_binary": bool(best_row["scale_binary"]),
        "weights": str(best_row["weights"]),
        "n_neighbors": int(best_row["n_neighbors"]),
        "val_roc_auc": float(best_row["Val ROC-AUC"]),
        "val_accuracy": float(best_row["Val Accuracy"]),
        "val_f1": float(best_row["Val F1"]),
        "val_pr_auc": float(best_row["Val PR-AUC"]),
        "val_precision": float(best_row["Val Precision"]),
        "val_recall": float(best_row["Val Recall"]),
        "val_brier": float(best_row["Val Brier"]),
    }
    return tuning_df, best_cfg


def evaluate_final_knn(
    train_val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    best_cfg: dict[str, Any],
    train_sample_size: int = 50000,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit final preprocessor + KNN on Train+Val (<=2025Q1) and evaluate on Test (2025Q2)."""
    k = best_cfg["n_neighbors"]
    weights = best_cfg["weights"]
    scale_binary = best_cfg["scale_binary"]

    prep = FeaturePreprocessor(scale_binary=scale_binary).fit(train_val_df)
    X_tv = prep.transform(train_val_df)
    y_tv = train_val_df["target_DE_HO"].to_numpy(dtype=np.int8)

    X_test = prep.transform(test_df)
    y_test = test_df["target_DE_HO"].to_numpy(dtype=np.int8)

    nn = NearestNeighbors(
        n_neighbors=k + 1, algorithm="brute", metric="euclidean", n_jobs=-1
    ).fit(X_tv)

    # In-sample training score (both standard including self and exact LOO excluding self)
    rng = np.random.default_rng(seed)
    sample_idx = rng.choice(len(X_tv), size=min(train_sample_size, len(X_tv)), replace=False)
    tr_dists, tr_indices = _batched_kneighbors(nn, X_tv[sample_idx])
    y_tr_sample = y_tv[sample_idx]
    tr_prob_incl = _probs_from_neighbors(y_tv, tr_dists, tr_indices, k=k, weights=weights, exclude_self=False)

    # Exact LOO: remove self index if present among k+1 neighbors, else drop farthest neighbor
    not_self = tr_indices != sample_idx[:, None]
    # Keep first k non-self positions per row
    loo_dists = np.empty((len(sample_idx), k), dtype=np.float32)
    loo_indices = np.empty((len(sample_idx), k), dtype=np.int32)
    for r in range(len(sample_idx)):
        kept = np.flatnonzero(not_self[r])[:k]
        loo_dists[r] = tr_dists[r, kept]
        loo_indices[r] = tr_indices[r, kept]
    tr_prob_loo = _probs_from_neighbors(y_tv, loo_dists, loo_indices, k=k, weights=weights, exclude_self=False)
    train_metrics_incl = compute_classification_metrics(y_tr_sample, tr_prob_incl, (tr_prob_incl >= 0.5).astype(np.int8))
    train_metrics_loo = compute_classification_metrics(y_tr_sample, tr_prob_loo, (tr_prob_loo >= 0.5).astype(np.int8))

    # Held-out test evaluation
    te_dists, te_indices = _batched_kneighbors(nn, X_test)
    test_prob = _probs_from_neighbors(y_tv, te_dists, te_indices, k=k, weights=weights, exclude_self=False)
    test_pred = (test_prob >= 0.5).astype(np.int8)
    test_metrics = compute_classification_metrics(y_test, test_prob, test_pred)

    cm = confusion_matrix(y_test, test_pred, labels=[0, 1])
    cm_df = pd.DataFrame({
        "Actual": ["Other Valid Outcome (0)", "Death/Hosp (1)"],
        "Pred 0 (Count)": [int(cm[0, 0]), int(cm[1, 0])],
        "Pred 1 (Count)": [int(cm[0, 1]), int(cm[1, 1])],
        "Pred 0 (%)": [round(cm[0, 0] / cm[0].sum() * 100.0, 2), round(cm[1, 0] / cm[1].sum() * 100.0, 2)],
        "Pred 1 (%)": [round(cm[0, 1] / cm[0].sum() * 100.0, 2), round(cm[1, 1] / cm[1].sum() * 100.0, 2)],
    })

    return {
        "preprocessor": prep,
        "nn_model": nn,
        "y_train_val": y_tv,
        "train_metrics_incl": train_metrics_incl,
        "train_metrics_loo": train_metrics_loo,
        "test_metrics": test_metrics,
        "y_test": y_test,
        "y_test_prob": test_prob,
        "y_test_pred": test_pred,
        "confusion_matrix": cm,
        "confusion_matrix_df": cm_df,
    }


def compute_permutation_importance(
    test_df: pd.DataFrame,
    preprocessor: FeaturePreprocessor,
    nn_model: NearestNeighbors,
    y_train_val: np.ndarray,
    best_cfg: dict[str, Any],
    sample_size: int = 25000,
    n_repeats: int = 3,
    seed: int = 42,
) -> pd.DataFrame:
    """Compute ROC-AUC permutation importance per source predictor on a deterministic test slice."""
    rng = np.random.default_rng(seed)
    sample_pos = np.sort(rng.choice(len(test_df), size=min(sample_size, len(test_df)), replace=False))
    sub_df = test_df.iloc[sample_pos].copy()
    y_sub = sub_df["target_DE_HO"].to_numpy(dtype=np.int8)

    k = best_cfg["n_neighbors"]
    weights = best_cfg["weights"]

    X_base = preprocessor.transform(sub_df)
    dists_base, idx_base = _batched_kneighbors(nn_model, X_base)
    p_base = _probs_from_neighbors(y_train_val, dists_base, idx_base, k=k, weights=weights)
    base_auc = float(roc_auc_score(y_sub, p_base))

    rows = []
    for col in SOURCE_PREDICTORS:
        drops = []
        for _ in range(n_repeats):
            perm_df = sub_df.copy()
            perm_vals = perm_df[col].to_numpy().copy()
            rng.shuffle(perm_vals)
            perm_df[col] = perm_vals
            X_perm = preprocessor.transform(perm_df)
            d_p, i_p = _batched_kneighbors(nn_model, X_perm)
            p_perm = _probs_from_neighbors(y_train_val, d_p, i_p, k=k, weights=weights)
            drops.append(base_auc - float(roc_auc_score(y_sub, p_perm)))
        rows.append({
            "Feature": col,
            "Base ROC-AUC": round(base_auc, 5),
            "Mean AUC Drop": float(np.mean(drops)),
            "Std AUC Drop": float(np.std(drops)),
        })

    return pd.DataFrame(rows).sort_values("Mean AUC Drop", ascending=False).reset_index(drop=True)


def analyze_errors(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_pred: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Slice False Positives and False Negatives across subgroups and recorded outcomes."""
    df = test_df.copy()
    df["y_true"] = y_true
    df["y_prob"] = y_prob
    df["y_pred"] = y_pred
    df["fp"] = (df["y_true"] == 0) & (df["y_pred"] == 1)
    df["fn"] = (df["y_true"] == 1) & (df["y_pred"] == 0)
    df["error"] = df["y_true"] != df["y_pred"]

    df["occp_group"] = df["occp_cod"].fillna("Missing")
    top8_countries = ["US", "CA", "GB", "JP", "FR", "CN", "DE", "IT"]
    df["country_group"] = np.where(
        df["reporter_country"].isna(),
        "Missing",
        np.where(df["reporter_country"].isin(top8_countries), df["reporter_country"], "Other"),
    )
    age_clip = df["age_years"].clip(*AGE_CLIP_BOUNDS)
    df["age_band"] = pd.cut(
        age_clip,
        bins=[-0.1, 17.999, 44.999, 64.999, 120.1],
        labels=["0-17", "18-44", "45-64", "65+"],
    ).astype("string").fillna("Missing")
    df["sex_group"] = df["sex"].fillna("Missing")
    df["drug_band"] = pd.cut(
        df["n_drugs"],
        bins=[0, 1, 4, 9, 100000],
        labels=["1", "2-4", "5-9", "10+"],
    ).astype("string").fillna("Missing")

    subgroup_orders = {
        "occp_group": ["CN", "HP", "MD", "PH", "LW", "Missing"],
        "country_group": ["US", "CA", "GB", "JP", "FR", "CN", "DE", "IT", "Other", "Missing"],
        "age_band": ["0-17", "18-44", "45-64", "65+", "Missing"],
        "sex_group": ["F", "M", "Missing"],
        "drug_band": ["1", "2-4", "5-9", "10+", "Missing"],
    }
    subgroup_rows = []
    for dim_label, col in (
        ("Reporter Occupation", "occp_group"),
        ("Reporter Country", "country_group"),
        ("Age Band", "age_band"),
        ("Sex", "sex_group"),
        ("Drug Count Band", "drug_band"),
    ):
        order = [v for v in subgroup_orders[col] if v in set(df[col].astype(str))]
        ordered_col = pd.Categorical(df[col].astype(str), categories=order, ordered=True)
        for val, grp in df.groupby(ordered_col, sort=True, observed=True):
            n = len(grp)
            n_neg = int((grp["y_true"] == 0).sum())
            n_pos = int((grp["y_true"] == 1).sum())
            fp_cnt = int(grp["fp"].sum())
            fn_cnt = int(grp["fn"].sum())
            subgroup_rows.append({
                "Dimension": dim_label,
                "Subgroup": str(val),
                "Reports": n,
                "Actual DE/HO (%)": round(grp["y_true"].mean() * 100.0, 2),
                "Mean Pred Prob (%)": round(grp["y_prob"].mean() * 100.0, 2),
                "Error Rate (%)": round(grp["error"].mean() * 100.0, 2),
                "FP Count": fp_cnt,
                "FPR (% of Negatives)": round(fp_cnt / n_neg * 100.0, 2) if n_neg else np.nan,
                "FN Count": fn_cnt,
                "FNR (% of Positives)": round(fn_cnt / n_pos * 100.0, 2) if n_pos else np.nan,
            })

    subgroup_df = pd.DataFrame(subgroup_rows)

    # Post-hoc breakdown of which individual OUTC codes appear in TP/TN/FP/FN
    df["outcome_group"] = np.select(
        [
            (df["y_true"] == 1) & (df["y_pred"] == 1),
            (df["y_true"] == 0) & (df["y_pred"] == 0),
            df["fp"],
            df["fn"],
        ],
        ["True Positive", "True Negative", "False Positive", "False Negative"],
        default="Other",
    )
    outc_rows = []
    for grp_name in ("True Positive", "False Negative", "True Negative", "False Positive"):
        grp = df[df["outcome_group"] == grp_name]
        row: dict[str, Any] = {"Outcome Group": grp_name, "Reports": len(grp)}
        for oc in OUTCOME_COLUMNS:
            row[f"{oc} (%)"] = round((grp[oc] == "True").mean() * 100.0, 2) if len(grp) else np.nan
        outc_rows.append(row)
    outc_df = pd.DataFrame(outc_rows)
    return subgroup_df, outc_df


# ==============================================================================
# Plotting Functions
# ==============================================================================


def plot_tuning_curves(tuning_df: pd.DataFrame, output_path: Path) -> plt.Figure:
    """Plot validation ROC-AUC and Accuracy across k, weights, and feature scaling."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=180)
    styles = {
        ("continuous_only", "uniform"): (MAROON, "-", "o", "Continuous Scaled | Uniform"),
        ("continuous_only", "distance"): (AMBER, "--", "s", "Continuous Scaled | Distance"),
        ("all_features", "uniform"): (TEAL, "-", "^", "All Scaled | Uniform"),
        ("all_features", "distance"): (SLATE, "--", "d", "All Scaled | Distance"),
    }
    for (scaling, weights), (color, ls, marker, label) in styles.items():
        sub = tuning_df[(tuning_df["scaling"] == scaling) & (tuning_df["weights"] == weights)].sort_values("n_neighbors")
        axes[0].plot(sub["n_neighbors"], sub["Val ROC-AUC"], color=color, linestyle=ls, marker=marker, lw=2, label=label)
        axes[1].plot(sub["n_neighbors"], sub["Val Accuracy"] * 100.0, color=color, linestyle=ls, marker=marker, lw=2, label=label)

    best_row = tuning_df.iloc[0]
    axes[0].scatter([best_row["n_neighbors"]], [best_row["Val ROC-AUC"]], color="black", s=90, zorder=5, label=f"Best k={int(best_row['n_neighbors'])}")
    axes[0].set_title("Chronological Validation ROC-AUC (2025Q1)", fontweight="bold")
    axes[0].set_xlabel("Number of Neighbors (k)")
    axes[0].set_ylabel("ROC-AUC")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Chronological Validation Accuracy (2025Q1)", fontweight="bold")
    axes[1].set_xlabel("Number of Neighbors (k)")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.suptitle("KNN Hyperparameter Tuning on Chronological Validation Set (N = 201,630)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    return fig


def plot_evaluation_curves(
    y_test: np.ndarray,
    y_prob: np.ndarray,
    cm: np.ndarray,
    metrics: dict[str, float],
    output_path: Path,
) -> plt.Figure:
    """Create 2x2 diagnostic panel: Confusion Matrix, ROC, Precision-Recall, Calibration."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), dpi=180)

    # 1. Confusion Matrix
    ax_cm = axes[0, 0]
    cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0
    ax_cm.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
    ax_cm.set_xticks([0, 1])
    ax_cm.set_yticks([0, 1])
    ax_cm.set_xticklabels(["Pred: Other (0)", "Pred: DE/HO (1)"])
    ax_cm.set_yticklabels(["Actual: Other (0)", "Actual: DE/HO (1)"])
    for i in range(2):
        for j in range(2):
            txt_color = "white" if cm_pct[i, j] > 55 else "black"
            ax_cm.text(
                j, i, f"{cm[i, j]:,}\n({cm_pct[i, j]:.1f}%)",
                ha="center", va="center", color=txt_color, fontsize=11, fontweight="bold",
            )
    ax_cm.set_title("Test Confusion Matrix (Row-Normalized %)", fontweight="bold")

    # 2. ROC Curve
    ax_roc = axes[0, 1]
    fpr, tpr, _ = roc_curve(y_true=y_test, y_score=y_prob)
    ax_roc.plot(fpr, tpr, color=MAROON, lw=2.2, label=f"KNN (AUC = {metrics['ROC-AUC']:.4f})")
    ax_roc.plot([0, 1], [0, 1], color=GRAY, ls="--", lw=1.2, label="Majority / Random (AUC = 0.5000)")
    ax_roc.set_title("ROC Curve — Held-Out 2025Q2 Test Set", fontweight="bold")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.legend(loc="lower right")
    ax_roc.grid(alpha=0.3)

    # 3. Precision-Recall Curve
    ax_pr = axes[1, 0]
    prec, rec, _ = precision_recall_curve(y_test, y_prob)
    base_rate = float(y_test.mean())
    ax_pr.plot(rec, prec, color=TEAL, lw=2.2, label=f"KNN (PR-AUC = {metrics['PR-AUC']:.4f})")
    ax_pr.axhline(base_rate, color=GRAY, ls="--", lw=1.2, label=f"Base Rate = {base_rate:.4f}")
    ax_pr.set_title("Precision-Recall Curve — Held-Out 2025Q2", fontweight="bold")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.legend(loc="upper right")
    ax_pr.grid(alpha=0.3)

    # 4. Calibration Curve
    ax_cal = axes[1, 1]
    prob_true, prob_pred = calibration_curve(y_test, y_prob, n_bins=10, strategy="uniform")
    ax_cal.plot(prob_pred, prob_true, marker="o", color=SLATE, lw=2, label=f"KNN (Brier = {metrics['Brier']:.4f})")
    ax_cal.plot([0, 1], [0, 1], color=GRAY, ls="--", lw=1.2, label="Perfect Calibration")
    ax_cal.set_title("Probability Calibration (Reliability Diagram)", fontweight="bold")
    ax_cal.set_xlabel("Mean Predicted Probability")
    ax_cal.set_ylabel("Observed Fraction of DE/HO")
    ax_cal.legend(loc="upper left")
    ax_cal.grid(alpha=0.3)

    fig.suptitle(
        "KNN Held-Out Test Performance (2025Q2, N = 222,129)",
        fontsize=14, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    return fig


def plot_feature_importance(imp_df: pd.DataFrame, output_path: Path) -> plt.Figure:
    """Plot permutation ROC-AUC drop across the 12 source predictors."""
    ordered = imp_df.sort_values("Mean AUC Drop", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=180)
    colors = [MAROON if v > 0.005 else (TEAL if v > 0 else GRAY) for v in ordered["Mean AUC Drop"]]
    ax.barh(
        ordered["Feature"],
        ordered["Mean AUC Drop"],
        xerr=ordered["Std AUC Drop"],
        color=colors,
        alpha=0.9,
        capsize=3,
    )
    ax.axvline(0, color="black", lw=0.8)
    max_extent = float((ordered["Mean AUC Drop"] + ordered["Std AUC Drop"]).max())
    ax.set_xlim(min(0.0, float(ordered["Mean AUC Drop"].min()) - 0.002), max_extent * 1.18)
    for idx, (_, row) in enumerate(ordered.iterrows()):
        val = row["Mean AUC Drop"]
        err = row["Std AUC Drop"]
        ax.text(max(val, 0.0) + err + 0.0012, idx, f"{val:.4f}", va="center", fontsize=8.5)
    ax.set_title("Permutation Feature Importance (Held-Out Test Sample, N = 25,000)", fontweight="bold")
    ax.set_xlabel("Mean Decrease in ROC-AUC When Permuted")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    return fig


def plot_error_analysis(subgroup_df: pd.DataFrame, output_path: Path) -> plt.Figure:
    """Plot False Positive Rate and False Negative Rate across key test subgroups."""
    dims = ["Reporter Occupation", "Reporter Country", "Drug Count Band", "Age Band"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), dpi=180)
    for ax, dim in zip(axes.flat, dims):
        sub = subgroup_df[subgroup_df["Dimension"] == dim].copy()
        x = np.arange(len(sub))
        w = 0.36
        ax.bar(x - w / 2, sub["FPR (% of Negatives)"], width=w, color=AMBER, label="False Positive Rate (%)")
        ax.bar(x + w / 2, sub["FNR (% of Positives)"], width=w, color=MAROON, label="False Negative Rate (%)")
        ax.set_xticks(x)
        ax.set_xticklabels(sub["Subgroup"], rotation=25, ha="right")
        ax.set_ylabel("Error Rate (%)")
        ax.set_ylim(0, 100)
        ax.set_title(f"Error Breakdown by {dim}", fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("KNN Error Analysis on Held-Out 2025Q2 Test Set (FP vs. FN Rates)", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    return fig


# ==============================================================================
# Main Pipeline
# ==============================================================================


def run_knn_pipeline(
    data_path: str | Path = "exports/views/REPORT_ANALYSIS.csv",
    figs_dir: str | Path = "Vu/figs",
    tables_dir: str | Path = "Vu/tables/knn",
) -> dict[str, Any]:
    """Execute the full Section 8 KNN classification pipeline and save outputs."""
    figs_path = Path(figs_dir)
    tables_path = Path(tables_dir)
    figs_path.mkdir(parents=True, exist_ok=True)
    tables_path.mkdir(parents=True, exist_ok=True)

    print(f"[1/7] Loading labeled classification cohort from {data_path}...")
    df, audit = load_classification_data(data_path)
    print(
        f"      Total={audit['total_retained_reports']:,}, "
        f"Excluded unlabeled={audit['excluded_no_valid_outcome']:,} ({audit['excluded_no_valid_outcome_pct']:.2f}%), "
        f"Modeled={audit['modeled_reports']:,} (DE/HO={audit['positive_rate_pct']:.2f}%)"
    )

    print("[2/7] Creating chronological train / validation / test splits (by fda_dt)...")
    train_df, val_df, test_df, split_summary = chronological_split(df)
    train_val_df = df[df["fda_dt"] < pd.Timestamp("2025-04-01")].copy()
    split_summary.to_csv(tables_path / "knn_split_summary.csv", index=False)

    feature_catalog = get_feature_catalog()
    feature_catalog.to_csv(tables_path / "knn_feature_catalog.csv", index=False)

    print("[3/7] Evaluating majority-class baseline...")
    base_val, base_test = evaluate_baseline(
        train_df["target_DE_HO"].to_numpy(),
        val_df["target_DE_HO"].to_numpy(),
        test_df["target_DE_HO"].to_numpy(),
    )

    print("[4/7] Running chronological hyperparameter tuning on 2025Q1 validation set...")
    tuning_df, best_cfg = tune_knn_chronological(train_df, val_df)
    tuning_df.to_csv(tables_path / "knn_tuning_results.csv", index=False)
    print(
        f"      Best config: k={best_cfg['n_neighbors']}, weights={best_cfg['weights']}, "
        f"scaling={best_cfg['scaling']} (Val ROC-AUC={best_cfg['val_roc_auc']:.4f}, "
        f"Val Acc={best_cfg['val_accuracy']*100:.2f}%)"
    )
    fig_tune = plot_tuning_curves(tuning_df, figs_path / "knn_k_tuning_curve.png")
    plt.close(fig_tune)

    print("[5/7] Fitting final KNN on <=2025Q1 and evaluating on held-out 2025Q2 test set...")
    final_res = evaluate_final_knn(train_val_df, test_df, best_cfg)
    final_res["confusion_matrix_df"].to_csv(tables_path / "knn_confusion_matrix.csv", index=False)

    comparison_df = pd.DataFrame([
        {
            "Model": "Baseline (Majority Class)",
            "Split": "Validation (2025Q1)",
            **{k: round(v, 5) for k, v in base_val.items()},
        },
        {
            "Model": "Baseline (Majority Class)",
            "Split": "Test (2025Q2)",
            **{k: round(v, 5) for k, v in base_test.items()},
        },
        {
            "Model": f"KNN (k={best_cfg['n_neighbors']}, {best_cfg['weights']})",
            "Split": "Train Sample (incl. self)",
            **{k: round(v, 5) for k, v in final_res["train_metrics_incl"].items()},
        },
        {
            "Model": f"KNN (k={best_cfg['n_neighbors']}, {best_cfg['weights']})",
            "Split": "Train Sample (LOO excl. self)",
            **{k: round(v, 5) for k, v in final_res["train_metrics_loo"].items()},
        },
        {
            "Model": f"KNN (k={best_cfg['n_neighbors']}, {best_cfg['weights']})",
            "Split": "Validation (2025Q1)",
            "ROC-AUC": round(best_cfg["val_roc_auc"], 5),
            "PR-AUC": round(best_cfg["val_pr_auc"], 5),
            "Accuracy": round(best_cfg["val_accuracy"], 5),
            "F1": round(best_cfg["val_f1"], 5),
            "Precision": round(best_cfg["val_precision"], 5),
            "Recall": round(best_cfg["val_recall"], 5),
            "Brier": round(best_cfg["val_brier"], 5),
        },
        {
            "Model": f"KNN (k={best_cfg['n_neighbors']}, {best_cfg['weights']})",
            "Split": "Test (2025Q2)",
            **{k: round(v, 5) for k, v in final_res["test_metrics"].items()},
        },
    ])
    comparison_df.to_csv(tables_path / "knn_model_comparison.csv", index=False)

    fig_eval = plot_evaluation_curves(
        final_res["y_test"],
        final_res["y_test_prob"],
        final_res["confusion_matrix"],
        final_res["test_metrics"],
        figs_path / "knn_evaluation_curves.png",
    )
    plt.close(fig_eval)

    print("[6/7] Computing permutation feature importance on held-out test sample...")
    imp_df = compute_permutation_importance(
        test_df,
        final_res["preprocessor"],
        final_res["nn_model"],
        final_res["y_train_val"],
        best_cfg,
    )
    imp_df.to_csv(tables_path / "knn_feature_importance.csv", index=False)
    fig_imp = plot_feature_importance(imp_df, figs_path / "knn_feature_importance.png")
    plt.close(fig_imp)

    print("[7/7] Running False Positive & False Negative error analysis...")
    subgroup_err_df, outcome_err_df = analyze_errors(
        test_df,
        final_res["y_test"],
        final_res["y_test_prob"],
        final_res["y_test_pred"],
    )
    subgroup_err_df.to_csv(tables_path / "knn_error_by_subgroup.csv", index=False)
    outcome_err_df.to_csv(tables_path / "knn_error_outcome_breakdown.csv", index=False)
    fig_err = plot_error_analysis(subgroup_err_df, figs_path / "knn_error_analysis.png")
    plt.close(fig_err)

    print("\nKNN classification pipeline complete!")
    print(f"Test ROC-AUC: {final_res['test_metrics']['ROC-AUC']:.4f} | "
          f"Test Accuracy: {final_res['test_metrics']['Accuracy']*100:.2f}% | "
          f"Test F1: {final_res['test_metrics']['F1']:.4f}")
    return {
        "audit": audit,
        "split_summary": split_summary,
        "feature_catalog": feature_catalog,
        "tuning_results": tuning_df,
        "best_config": best_cfg,
        "comparison": comparison_df,
        "confusion_matrix_df": final_res["confusion_matrix_df"],
        "feature_importance": imp_df,
        "error_by_subgroup": subgroup_err_df,
        "error_outcome_breakdown": outcome_err_df,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Section 8 KNN Classification Pipeline")
    parser.add_argument("--data", default="exports/views/REPORT_ANALYSIS.csv")
    parser.add_argument("--figs", default="Vu/figs")
    parser.add_argument("--tables", default="Vu/tables/knn")
    args = parser.parse_args()
    run_knn_pipeline(data_path=args.data, figs_dir=args.figs, tables_dir=args.tables)
