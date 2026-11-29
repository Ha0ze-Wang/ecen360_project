"""Unit tests for Vu/models/knn/knn_classifier.py on synthetic fixtures."""

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Vu.models.knn.knn_classifier import (
    FeaturePreprocessor,
    _probs_from_neighbors,
    analyze_errors,
    chronological_split,
    evaluate_baseline,
    get_feature_catalog,
)


def _make_synthetic_reports(n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    dates = pd.date_range("2024-07-01", "2025-06-28", periods=n)
    return pd.DataFrame({
        "primaryid": [f"P{i:04d}" for i in range(n)],
        "fda_dt": dates,
        "target_DE_HO": rng.integers(0, 2, size=n, dtype=np.int8),
        "age_years": np.where(np.arange(n) % 5 == 0, np.nan, rng.uniform(5, 85, size=n)),
        "age_grp": rng.choice(["A", "E", None], size=n),
        "sex": rng.choice(["F", "M", None], size=n),
        "wt": rng.uniform(40, 110, size=n),
        "wt_cod": rng.choice(["KG", "LBS"], size=n),
        "wt_kg": rng.uniform(40, 110, size=n),
        "n_drugs": rng.integers(1, 15, size=n),
        "n_suspect_drugs": rng.integers(1, 4, size=n),
        "n_drug_rows": rng.integers(1, 16, size=n),
        "n_route_codes": rng.integers(0, 3, size=n),
        "route_codes": rng.choice(["Oral", "Oral use", "Oral;Subcutaneous", None], size=n),
        "occp_cod": rng.choice(["CN", "MD", "HP", "PH", "LW", None], size=n),
        "reporter_country": rng.choice(["US", "CA", "JP", "ZZ", None], size=n),
        "rpsr_codes": rng.choice(["HP", "CSM", "CSM;FGN", None], size=n),
        "outc_DE": rng.choice(["True", "False"], size=n),
        "outc_HO": rng.choice(["True", "False"], size=n),
        "outc_LT": rng.choice(["True", "False"], size=n),
        "outc_DS": rng.choice(["True", "False"], size=n),
        "outc_CA": rng.choice(["True", "False"], size=n),
        "outc_RI": rng.choice(["True", "False"], size=n),
        "outc_OT": rng.choice(["True", "False"], size=n),
    })


class KNNClassifierTests(unittest.TestCase):
    def test_chronological_split_has_no_overlap(self):
        df = _make_synthetic_reports(120)
        train_df, val_df, test_df, summary = chronological_split(df)
        self.assertLess(train_df["fda_dt"].max(), val_df["fda_dt"].min())
        self.assertLess(val_df["fda_dt"].max(), test_df["fda_dt"].min())
        self.assertEqual(len(train_df) + len(val_df) + len(test_df), len(df))
        self.assertEqual(len(summary), 5)

    def test_preprocessor_fit_train_only_and_exact_route_tokens(self):
        df = _make_synthetic_reports(60)
        train_df = df.iloc[:40].copy()
        test_df = df.iloc[40:].copy()
        # Inject an extreme outlier only in test_df to verify train bounds do not leak
        test_df.loc[test_df.index[0], "age_years"] = 8000.0
        test_df.loc[test_df.index[1], "route_codes"] = "Oral use"

        prep = FeaturePreprocessor(top_n_countries=3, top_n_routes=4, scale_binary=True).fit(train_df)
        X_tr = prep.transform(train_df)
        X_te = prep.transform(test_df)

        self.assertEqual(X_tr.dtype, np.float32)
        self.assertEqual(X_tr.shape[1], X_te.shape[1])
        self.assertFalse(np.isnan(X_tr).any())
        self.assertFalse(np.isnan(X_te).any())

        # Exact token check: "Oral use" must not trigger "route_Oral"
        raw_te = prep._build_raw_frame(test_df)
        if "route_Oral" in raw_te.columns:
            self.assertEqual(raw_te["route_Oral"].iloc[1], 0.0)

    def test_feature_catalog_excludes_outcome_columns(self):
        catalog = get_feature_catalog()
        self.assertEqual(len(catalog), 12)
        joined = " ".join(catalog["Feature"].tolist()).lower()
        for forbidden in ("outc_", "target_de_ho", "n_outcomes", "n_route_rows"):
            self.assertNotIn(forbidden, joined)

    def test_baseline_and_neighbor_probabilities(self):
        y_tr = np.array([0, 0, 0, 1, 1], dtype=np.int8)
        y_va = np.array([0, 1, 0, 1], dtype=np.int8)
        y_te = np.array([0, 0, 1], dtype=np.int8)
        _, base_test = evaluate_baseline(y_tr, y_va, y_te)
        self.assertAlmostEqual(base_test["ROC-AUC"], 0.5)
        self.assertAlmostEqual(base_test["Accuracy"], 2 / 3)

        dists = np.array([[0.0, 1.0, 2.0]], dtype=np.float32)
        indices = np.array([[0, 3, 4]], dtype=np.int32)
        p_u = _probs_from_neighbors(y_tr, dists, indices, k=2, weights="uniform")
        self.assertAlmostEqual(float(p_u[0]), 0.5)

    def test_error_analysis_orders_subgroups_canonically(self):
        df = _make_synthetic_reports(50)
        y_true = df["target_DE_HO"].to_numpy()
        y_prob = np.linspace(0.1, 0.9, len(df))
        y_pred = (y_prob >= 0.5).astype(np.int8)
        sub_df, outc_df = analyze_errors(df, y_true, y_prob, y_pred)
        drug_order = sub_df.loc[sub_df["Dimension"] == "Drug Count Band", "Subgroup"].tolist()
        self.assertEqual(drug_order, [v for v in ["1", "2-4", "5-9", "10+"] if v in drug_order])
        self.assertEqual(len(outc_df), 4)


if __name__ == "__main__":
    unittest.main()
