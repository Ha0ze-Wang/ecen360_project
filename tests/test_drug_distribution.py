"""Verify report-based ingredient frequency, coverage, roles, and artifacts."""

import tempfile
import unittest
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pandas.testing import assert_frame_equal

from drug_distribution import (
    analyze_drug_distribution, plot_drug_distribution, save_drug_distribution,
)


class DrugDistributionTests(unittest.TestCase):
    def setUp(self):
        self.reports = pd.DataFrame({"primaryid": ["001", "002", "003", "004", "005", "006"]}).astype("string")
        self.drug = pd.DataFrame([
            ("001", "01", "PS", "Product AB", " a\\B "),
            ("001", "01", "PS", "Product AB", " a\\B "),
            ("001", "02", "C", "Product A", "A\\A"),
            ("002", "01", "SS", "Product BA", "B\\A"),
            ("003", "01", "I", "Product C", "C/STRAIN"),
            ("004", "01", pd.NA, "Unknown", pd.NA),
            ("005", "01", "DN", "Literal NA", "NA"),
        ], columns=["primaryid", "drug_seq", "role_cod", "drugname", "prod_ai"]).astype("string")

    def test_diversity_and_distinct_report_counts(self):
        results = analyze_drug_distribution(self.drug, self.reports)
        summary = results["summary"].iloc[0]
        self.assertEqual(summary["total_reports"], 6)
        self.assertEqual(summary["drug_rows"], 7)
        self.assertEqual(summary["unique_drugname"], 6)
        self.assertEqual(summary["unique_prod_ai"], 5)
        self.assertEqual(summary["unique_active_ingredients"], 4)
        self.assertEqual(summary["prod_ai_missing_rows"], 1)
        self.assertEqual(summary["reports_without_usable_ingredient"], 2)
        frequency = results["ingredient_frequency"]
        self.assertEqual(frequency["ingredient"].tolist(), ["A", "B", "C/STRAIN", "NA"])
        self.assertEqual(frequency["report_count"].tolist(), [2, 2, 1, 1])
        self.assertAlmostEqual(frequency["report_pct"].iloc[0], 100 / 3)

    def test_coverage_uses_report_union_and_all_report_denominator(self):
        results = analyze_drug_distribution(self.drug, self.reports, checkpoints=(1, 2, 10, 20, 50))
        curve = results["report_coverage"]
        self.assertEqual(curve["reports_covered"].tolist(), [0, 2, 2, 3, 4])
        self.assertAlmostEqual(curve["report_pct"].iloc[-1], 200 / 3)
        checks = results["coverage_checkpoints"]
        self.assertEqual(checks["requested_top_n"].tolist(), [1, 2, 10, 20, 50])
        self.assertEqual(checks["actual_top_n"].tolist(), [1, 2, 4, 4, 4])

    def test_roles_count_assignments_before_splitting_combinations(self):
        roles = analyze_drug_distribution(self.drug, self.reports)["drug_roles"]
        self.assertEqual(roles["role"].tolist(), [
            "Primary suspect", "Secondary suspect", "Concomitant", "Interacting", "Drug Not Administered", "Missing",
        ])
        self.assertEqual(roles["assignment_count"].tolist(), [1] * 6)
        self.assertAlmostEqual(roles["assignment_pct"].sum(), 100)
        extra = self.drug.iloc[[0]].copy()
        extra["role_cod"] = "SS"
        result = analyze_drug_distribution(pd.concat([self.drug, extra]), self.reports)
        self.assertEqual(result["summary"]["role_assignments"].iloc[0], 7)

    def test_blank_tokens_are_ignored_without_fallback_or_salt_merging(self):
        drug = self.drug.copy()
        drug["prod_ai"] = pd.Series([" ", "\\", pd.NA, "A SODIUM", "A", "A", "A"], dtype="string")
        result = analyze_drug_distribution(drug, self.reports)
        frequency = result["ingredient_frequency"]
        self.assertEqual(frequency["ingredient"].tolist(), ["A", "A SODIUM"])
        self.assertEqual(frequency["report_count"].tolist(), [3, 1])
        self.assertEqual(result["summary"]["reports_without_usable_ingredient"].iloc[0], 2)

    def test_empty_and_missing_ingredient_inputs(self):
        empty = analyze_drug_distribution(self.drug.iloc[:0], self.reports.iloc[:0])
        self.assertTrue(empty["ingredient_frequency"].empty)
        self.assertEqual(empty["report_coverage"]["reports_covered"].tolist(), [0])
        self.assertTrue(empty["report_coverage"]["report_pct"].isna().all())
        self.assertTrue(empty["drug_roles"]["assignment_pct"].isna().all())
        drug = self.drug.copy()
        drug["prod_ai"] = pd.NA
        missing = analyze_drug_distribution(drug, self.reports)
        self.assertEqual(missing["report_coverage"]["report_pct"].tolist(), [0])
        self.assertEqual(missing["coverage_checkpoints"]["actual_top_n"].tolist(), [0, 0, 0])
        for results in (empty, missing):
            figures = plot_drug_distribution(results)
            try:
                for fig in figures.values():
                    fig.canvas.draw()
            finally:
                for fig in figures.values():
                    plt.close(fig)

    def test_invalid_inputs_raise_descriptive_errors(self):
        for column in self.drug.columns:
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, "missing required columns"):
                analyze_drug_distribution(self.drug.drop(columns=column), self.reports)
        with self.assertRaisesRegex(ValueError, "missing required columns"):
            analyze_drug_distribution(self.drug, self.reports.drop(columns="primaryid"))
        with self.assertRaisesRegex(ValueError, "unique"):
            analyze_drug_distribution(self.drug, pd.concat([self.reports, self.reports.iloc[[0]]]))
        with self.assertRaisesRegex(ValueError, "outside"):
            analyze_drug_distribution(self.drug, self.reports.iloc[1:])
        for key in ("primaryid", "drug_seq"):
            for value in (pd.NA, "", "  ", 1):
                bad = self.drug.astype(object)
                bad.loc[0, key] = value
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, "string identifiers"):
                    analyze_drug_distribution(bad, self.reports)
        bad = self.reports.copy()
        bad.loc[0, "primaryid"] = pd.NA
        with self.assertRaisesRegex(ValueError, "string identifiers"):
            analyze_drug_distribution(self.drug, bad)

    def test_invalid_options_and_empty_checkpoints(self):
        for value in (0, -1, 1.5, True):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "positive integer"):
                analyze_drug_distribution(self.drug, self.reports, checkpoints=(value,))
        results = analyze_drug_distribution(self.drug, self.reports, checkpoints=())
        self.assertTrue(results["coverage_checkpoints"].empty)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            plot_drug_distribution(results, top_n=0)

    def test_inputs_and_results_remain_unchanged(self):
        drug, reports = self.drug.copy(deep=True), self.reports.copy(deep=True)
        results = analyze_drug_distribution(self.drug, self.reports)
        originals = {name: frame.copy(deep=True) for name, frame in results.items()}
        figures = plot_drug_distribution(results, top_n=2)
        try:
            ax = figures["top_ingredients"].axes[0]
            self.assertEqual([tick.get_text() for tick in ax.get_yticklabels()], ["A", "B"])
            self.assertEqual(figures["report_coverage"].axes[0].get_xscale(), "symlog")
        finally:
            for fig in figures.values():
                plt.close(fig)
        assert_frame_equal(self.drug, drug)
        assert_frame_equal(self.reports, reports)
        for name in results:
            assert_frame_equal(results[name], originals[name])

    def test_saves_report_artifacts_and_closes_internal_figures(self):
        results = analyze_drug_distribution(self.drug, self.reports)
        originals = {name: frame.copy(deep=True) for name, frame in results.items()}
        before = plt.get_fignums()
        with tempfile.TemporaryDirectory(prefix=".test_drug_distribution_", dir=Path(__file__).parent) as directory:
            csv_dir, image_dir = Path(directory) / "csv", Path(directory) / "images"
            for _ in range(2):
                artifacts = save_drug_distribution(results, csv_dir, image_dir)
                self.assertEqual(len(artifacts), 16)
                for path in artifacts.values():
                    self.assertGreater(path.stat().st_size, 0)
                    if path.suffix == ".png":
                        self.assertEqual(path.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(pd.read_csv(artifacts["summary.csv"])["total_reports"].iloc[0], 6)
            self.assertIn("report_tables/drug_roles.tex", artifacts)
            legacy = save_drug_distribution(results, csv_dir, image_dir, include_report_tables=False)
            self.assertEqual(len(legacy), 8)
            self.assertTrue(all(not name.startswith("report_tables/") for name in legacy))
        self.assertEqual(plt.get_fignums(), before)
        for name in results:
            assert_frame_equal(results[name], originals[name])

    def test_unexpected_role_remains_separate_from_dn(self):
        extra = self.drug.iloc[[0]].copy()
        extra["role_cod"] = "ZZ"
        roles = analyze_drug_distribution(pd.concat([self.drug, extra]), self.reports)["drug_roles"]
        self.assertIn("Drug Not Administered", roles["role"].tolist())
        self.assertIn("Unrecognized (ZZ)", roles["role"].tolist())
        self.assertEqual(roles["assignment_count"].sum(), 7)


if __name__ == "__main__":
    unittest.main()
