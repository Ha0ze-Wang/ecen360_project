"""Verify merged views round-trip through export, unzip, and type rebuild."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from export_tables import VIEW_TABLES, export_tables
from import_views import load_view_tables
from integrate_tables import integrate_tables
from unzip_exports import extract_zips


def _fixture_tables():
    cleaned = {
        "DEMO": pd.DataFrame([
            ("0021", "002", "F", "20250102"),
            ("0011", "001", "M", pd.NA),
            ("0031", "003", pd.NA, pd.NA),
        ], columns=["primaryid", "caseid", "sex", "fda_dt"]).astype("string"),
        "DRUG": pd.DataFrame([
            ("0011", "001", "01", "PS", "NA", "20260101"),
            ("0011", "001", "02", "DN", "OTHER DRUG", pd.NA),
            ("0021", "002", "01", "C", "DRUG TWO", pd.NA),
        ], columns=["primaryid", "caseid", "drug_seq", "role_cod", "drugname", "exp_dt"]).astype("string"),
        "THER": pd.DataFrame([
            ("0011", "001", "01", "20240101", "20240110"),
        ], columns=["primaryid", "caseid", "dsg_drug_seq", "start_dt", "end_dt"]).astype("string"),
        "INDI": pd.DataFrame([
            ("0011", "001", "01", "Z indication"),
            ("0011", "001", "01", "A indication"),
            ("0021", "002", "01", pd.NA),
        ], columns=["primaryid", "caseid", "indi_drug_seq", "indi_pt"]).astype("string"),
        "OUTC": pd.DataFrame([
            ("0011", "001", "HO"),
            ("0011", "001", "DE"),
            ("0021", "002", pd.NA),
        ], columns=["primaryid", "caseid", "outc_cod"]).astype("string"),
        "REAC": pd.DataFrame([
            ("0011", "001", "Headache"),
            ("0021", "002", pd.NA),
        ], columns=["primaryid", "caseid", "pt"]).astype("string"),
        "RPSR": pd.DataFrame([
            ("0011", "001", "LIT"),
            ("0011", "001", "HP"),
        ], columns=["primaryid", "caseid", "rpsr_cod"]).astype("string"),
    }
    cleaned["DEMO"]["age"] = pd.array(["12", "30", pd.NA], dtype="string")
    cleaned["DEMO"]["age_cod"] = pd.array(["MON", "YR", pd.NA], dtype="string")
    cleaned["DRUG"]["route"] = pd.array(
        (["ORAL", "IV", "ORAL", pd.NA] if len(cleaned["DRUG"]) == 4
         else ["ORAL", "IV", pd.NA]), dtype="string",
    )
    analysis = {name: frame.copy() for name, frame in cleaned.items()}
    for table, column in [("THER", "start_dt"), ("THER", "end_dt")]:
        analysis[table][column] = pd.to_datetime(
            analysis[table][column], format="%Y%m%d"
        ).astype("datetime64[us]")
    analysis["DEMO"]["fda_dt"] = pd.to_datetime(
        analysis["DEMO"]["fda_dt"], format="%Y%m%d", errors="coerce"
    ).astype("datetime64[us]")
    analysis["DRUG"]["exp_dt"] = pd.to_datetime(
        analysis["DRUG"]["exp_dt"], format="%Y%m%d", errors="coerce"
    ).astype("datetime64[us]")
    views, _, _ = integrate_tables(analysis)
    return cleaned, views


class ImportViewsTests(unittest.TestCase):
    def setUp(self):
        self.cleaned, self.views = _fixture_tables()
        self._tmp = tempfile.TemporaryDirectory(
            prefix=".test_import_", dir=Path(__file__).parent
        )
        self.export_dir = Path(self._tmp.name) / "exports"
        export_tables(self.views, self.cleaned, self.export_dir)
        self.view_dir = self.export_dir / "views"

    def tearDown(self):
        self._tmp.cleanup()

    def test_extract_then_load_returns_every_view(self):
        for csv_path in self.view_dir.glob("*.csv"):
            csv_path.unlink()
        extract_zips(self.export_dir, subdirs=("views",))
        loaded = load_view_tables(self.view_dir)
        self.assertEqual(set(loaded), set(VIEW_TABLES))
        for name in VIEW_TABLES:
            self.assertEqual(len(loaded[name]), len(self.views[name]))

    def test_tuple_columns_are_rebuilt(self):
        loaded = load_view_tables(self.view_dir)
        report = loaded["REPORT_ANALYSIS"].set_index("primaryid")
        self.assertEqual(report.loc["0011", "outcome_codes"], ("DE", "HO"))
        self.assertEqual(report.loc["0011", "rpsr_codes"], ("HP", "LIT"))
        self.assertTrue(pd.isna(report.loc["0021", "outcome_codes"]))
        drug = loaded["DRUG_THER_INDI"]
        self.assertEqual(drug["indication_terms"].iloc[0], ("A indication", "Z indication"))

    def test_datetime_columns_are_rebuilt(self):
        loaded = load_view_tables(self.view_dir)
        report = loaded["REPORT_ANALYSIS"].set_index("primaryid")
        self.assertEqual(str(report["fda_dt"].dtype), "datetime64[us]")
        self.assertEqual(report.loc["0021", "fda_dt"], pd.Timestamp("2025-01-02"))
        self.assertTrue(pd.isna(report.loc["0011", "fda_dt"]))
        drug = loaded["DRUG_THER_INDI"]
        self.assertEqual(str(drug["exp_dt"].dtype), "datetime64[us]")
        self.assertEqual(drug["exp_dt"].iloc[0], pd.Timestamp("2026-01-01"))
        self.assertTrue(pd.isna(drug["exp_dt"].iloc[1]))

    def test_identifiers_keep_leading_zeros(self):
        loaded = load_view_tables(self.view_dir)
        self.assertEqual(loaded["REPORT_ANALYSIS"]["primaryid"].iloc[0], "0021")
        self.assertEqual(str(loaded["REPORT_ANALYSIS"]["primaryid"].dtype), "string")

    def test_missing_csv_is_reported(self):
        for csv_path in self.view_dir.glob("*.csv"):
            csv_path.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "Missing view CSV"):
            load_view_tables(self.view_dir)


if __name__ == "__main__":
    unittest.main()
