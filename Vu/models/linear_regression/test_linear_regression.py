"""Unit tests for Vu/models/linear_regression/linear_regression.py on synthetic fixtures."""

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Vu.models.linear_regression.linear_regression import (
    RegressionFeaturePreprocessor,
    analyze_regression_errors,
    chronological_split,
    compute_regression_metrics,
    evaluate_baseline,
    get_feature_catalog,
)


def _make_synthetic_reports(n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(19)
    dates = pd.date_range("2024-07-01", "2025-06-28", periods=n)
    n_drugs = rng.integers(1, 15, size=n)
    return pd.DataFrame({
        "primaryid": [f"R{i:04d}" for i in range(n)],
        "fda_dt": dates,
        "n_reactions": np.maximum(1.0, np.round(1.5 + 0.3 * n_drugs + rng.normal(0, 1, size=n))),
        "age_years": np.where(np.arange(n) % 6 == 0, np.nan, rng.uniform(5, 85, size=n)),
        "age_grp": rng.choice(["A", "E", None], size=n),
        "sex": rng.choice(["F", "M", None], size=n),
        "wt": rng.uniform(45, 110, size=n),
        "wt_cod": rng.choice(["KG", "LBS"], size=n),
        "wt_kg": rng.uniform(45, 110, size=n),
        "n_drugs": n_drugs,
        "n_suspect_drugs": np.minimum(n_drugs, rng.integers(1, 4, size=n)),
        "n_drug_rows": n_drugs + rng.integers(0, 2, size=n),
        "n_route_codes": rng.integers(0, 3, size=n),
        "route_codes": rng.choice(["Oral", "Oral use", "Oral;Subcutaneous", None], size=n),
        "occp_cod": rng.choice(["CN", "MD", "HP", "PH", "LW", None], size=n),
        "reporter_country": rng.choice(["US", "CA", "JP", "ZZ", None], size=n),
        "rpsr_codes": rng.choice(["HP", "CSM", "CSM;FGN", None], size=n),
        "i_f_code": rng.choice(["I", "F"], size=n),
        "n_outcomes": rng.integers(0, 3, size=n),
        "outc_DE": rng.choice(["True", "False", None], size=n),
        "outc_HO": rng.choice(["True", "False", None], size=n),
        "outc_LT": rng.choice(["True", "False", None], size=n),
        "outc_DS": rng.choice(["True", "False", None], size=n),
        "outc_CA": rng.choice(["True", "False", None], size=n),
        "outc_RI": rng.choice(["True", "False", None], size=n),
        "outc_OT": rng.choice(["True", "False", None], size=n),
    })


class LinearRegressionTests(unittest.TestCase):
    def test_chronological_split_has_no_overlap(self):
        df = _make_synthetic_reports(120)
        train_df, val_df, test_df, summary = chronological_split(df)
        self.assertLess(train_df["fda_dt"].max(), val_df["fda_dt"].min())
        self.assertLess(val_df["fda_dt"].max(), test_df["fda_dt"].min())
        self.assertEqual(len(train_df) + len(val_df) + len(test_df), len(df))
        self.assertEqual(len(summary), 5)

    def test_preprocessor_drops_constant_columns_and_avoids_leakage(self):
        df = _make_synthetic_reports(80)
        df["reporter_country"] = "US"  # Force constant country_Other/Missing columns
        train_df = df.iloc[:50].copy()
        test_df = df.iloc[50:].copy()
        test_df.loc[test_df.index[0], "age_years"] = 8000.0
        test_df.loc[test_df.index[1], "route_codes"] = "Oral use"

        prep = RegressionFeaturePreprocessor(top_n_countries=3, top_n_routes=4).fit(train_df)
        X_tr = prep.transform(train_df)
        X_te = prep.transform(test_df)

        self.assertEqual(X_tr.dtype, np.float64)
        self.assertEqual(X_tr.shape[1], X_te.shape[1])
        self.assertFalse(np.isnan(X_tr).any())
        self.assertFalse(np.isnan(X_te).any())
        self.assertNotIn("country_Missing", prep.active_columns_)

        raw_te = prep._build_raw_frame(test_df)
        if "route_Oral" in raw_te.columns:
            self.assertEqual(raw_te["route_Oral"].iloc[1], 0.0)

    def test_feature_catalog_excludes_reac_columns(self):
        catalog = get_feature_catalog()
        joined = " ".join(catalog["Feature"].tolist()).lower()
        for forbidden in ("n_reactions", "n_reaction_rows", "n_route_rows", "primaryid"):
            self.assertNotIn(forbidden, joined)

    def test_baseline_and_metrics(self):
        y_tr = np.array([1.0, 2.0, 3.0])
        y_va = np.array([2.0, 4.0])
        y_te = np.array([1.0, 3.0, 5.0])
        y_tv = np.concatenate([y_tr, y_va])
        val_m, test_m, tr_mean, tv_mean = evaluate_baseline(y_tr, y_va, y_te, y_tv)
        self.assertAlmostEqual(tr_mean, 2.0)
        self.assertAlmostEqual(tv_mean, 2.4)
        self.assertAlmostEqual(val_m["MAE"], 1.0)
        m_clip = compute_regression_metrics(np.array([1.0, 2.0]), np.array([-2.0, 2.0]))
        self.assertAlmostEqual(m_clip["MAE"], 0.5)

    def test_error_analysis_orders_subgroups_canonically(self):
        df = _make_synthetic_reports(50)
        y_true = df["n_reactions"].to_numpy()
        y_pred = np.full_like(y_true, y_true.mean())
        sub_df, top_err = analyze_regression_errors(df, y_true, y_pred)
        band_order = sub_df.loc[sub_df["Dimension"] == "Actual Reaction Band", "Subgroup"].tolist()
        self.assertEqual(band_order, [v for v in ["0-1", "2-4", "5-9", "10+"] if v in band_order])
        self.assertEqual(len(top_err), 25)


if __name__ == "__main__":
    unittest.main()
