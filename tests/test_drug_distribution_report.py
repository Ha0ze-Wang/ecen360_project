"""Verify report-table content, numeric exports, and safe LaTeX fragments."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd
from pandas.testing import assert_frame_equal

from drug_distribution import analyze_drug_distribution
from drug_distribution_report import build_report_tables, save_report_tables
from tests import test_drug_distribution as fixtures


class DrugDistributionReportTests(unittest.TestCase):
    def setUp(self):
        fixture = fixtures.DrugDistributionTests()
        fixture.setUp()
        self.drug, self.reports = fixture.drug, fixture.reports
        self.results = analyze_drug_distribution(self.drug, self.reports)

    def test_tables_match_analysis_and_keep_numeric_values(self):
        originals = {name: frame.copy(deep=True) for name, frame in self.results.items()}
        tables = build_report_tables(self.results, top_n=2)
        self.assertEqual(tables["drug_diversity"]["Count"].tolist(), self.results["summary"].iloc[0].tolist())
        self.assertEqual(tables["top_ingredients"]["Ingredient"].tolist(), ["A", "B"])
        self.assertEqual(tables["top_ingredients"]["Reports"].tolist(), [2, 2])
        self.assertAlmostEqual(tables["top_ingredients"]["Reports (%)"].iloc[0], 100 / 3)
        self.assertEqual(tables["report_concentration"]["Actual top N"].tolist(), [4, 4, 4])
        self.assertEqual(tables["drug_roles"]["Assignments"].sum(), 6)
        tables["top_ingredients"].loc[0, "Ingredient"] = "CHANGED"
        for name, frame in originals.items():
            assert_frame_equal(frame, self.results[name])

    def test_invalid_display_size(self):
        for size in (0, -1, True, 2.5):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "positive integer"):
                build_report_tables(self.results, top_n=size)

    def test_csv_latex_structure_escaping_formatting_and_repeat_saves(self):
        tables = build_report_tables(self.results)
        special = "A&B_%$#{x}~^\\"
        tables["top_ingredients"].loc[0, "Ingredient"] = special
        tables["top_ingredients"].loc[0, "Reports"] = 12345
        tables["top_ingredients"].loc[0, "Reports (%)"] = 0.0005
        tables["top_ingredients"].loc[1, "Reports (%)"] = pd.NA
        originals = {name: frame.copy(deep=True) for name, frame in tables.items()}
        with tempfile.TemporaryDirectory(prefix=".test_drug_report_", dir=Path(__file__).parent) as directory:
            for _ in range(2):
                paths = save_report_tables(tables, directory)
                self.assertEqual(len(paths), 8)
            tex = paths["top_ingredients.tex"].read_text(encoding="utf-8")
            self.assertIn(r"A\&B\_\%\$\#\{x\}\textasciitilde{}\textasciicircum{}\textbackslash{}", tex)
            self.assertIn("12,345", tex)
            self.assertIn(r"\textless{}0.01\%", tex)
            self.assertIn("--", tex)
            self.assertIn(r"Reports (\%)", tex)
            self.assertIn("all retained reports", tex)
            self.assertIn("Drug Not Administered", tex)
            self.assertIn("top 4", tex)
            for path in paths.values():
                if path.suffix == ".tex":
                    fragment = path.read_text(encoding="utf-8")
                    for environment in ("table", "tabular", "minipage"):
                        self.assertEqual(fragment.count(r"\begin{" + environment + "}"), 1)
                        self.assertEqual(fragment.count(r"\end{" + environment + "}"), 1)
                    self.assertIn(r"\toprule", fragment)
                    self.assertIn(r"\bottomrule", fragment)
                    self.assertIn(r"\caption{", fragment)
                    self.assertIn(r"\label{tab:drug-distribution:", fragment)
                    self.assertNotIn(r"\documentclass", fragment)
            csv = pd.read_csv(paths["top_ingredients.csv"], keep_default_na=False, na_values=[""])
            self.assertEqual(csv.loc[0, "Ingredient"], special)
            self.assertEqual(csv.loc[0, "Reports"], 12345)
            self.assertAlmostEqual(csv.loc[0, "Reports (%)"], 0.0005)
            self.assertTrue(pd.isna(csv.loc[1, "Reports (%)"]))
        for name in tables:
            assert_frame_equal(tables[name], originals[name])

    def test_empty_tables_render_without_nan_or_undefined_percentages(self):
        results = analyze_drug_distribution(self.drug.iloc[:0], self.reports.iloc[:0], checkpoints=())
        tables = build_report_tables(results)
        self.assertTrue(tables["top_ingredients"].empty)
        self.assertTrue(tables["report_concentration"].empty)
        with tempfile.TemporaryDirectory(prefix=".test_drug_report_", dir=Path(__file__).parent) as directory:
            paths = save_report_tables(tables, directory)
            for name in ("top_ingredients", "report_concentration"):
                self.assertIn("No observations available", paths[f"{name}.tex"].read_text(encoding="utf-8"))
            roles = paths["drug_roles.tex"].read_text(encoding="utf-8")
            self.assertIn("--", roles)
            self.assertNotIn("nan", roles)
            self.assertNotIn("<NA>", roles)

    def test_missing_table_fails_before_writing(self):
        with self.assertRaisesRegex(ValueError, "Missing report tables"):
            save_report_tables({})


if __name__ == "__main__":
    unittest.main()
