"""Verify zipped CSV export of integrated views and cleaned source tables."""

import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from pandas.testing import assert_frame_equal

from export_tables import CLEANED_TABLES, VIEW_TABLES, export_tables
from integrate_tables import integrate_tables


class ExportTablesTests(unittest.TestCase):
    def setUp(self):
        self.cleaned = {
            "DEMO": pd.DataFrame([
                ("0021", "002", "F", "20250102"),
                ("0011", "001", "M", "2025"),
                ("0031", "003", pd.NA, pd.NA),
            ], columns=["primaryid", "caseid", "sex", "fda_dt"]).astype("string"),
            "DRUG": pd.DataFrame([
                ("0011", "001", "01", "PS", "NA"),
                ("0011", "001", "01", "PS", "NA"),
                ("0011", "001", "02", "DN", "OTHER DRUG"),
                ("0021", "002", "01", "C", "DRUG TWO"),
            ], columns=["primaryid", "caseid", "drug_seq", "role_cod", "drugname"]).astype("string"),
            "THER": pd.DataFrame([
                ("0011", "001", "01", "20240101", "20240110"),
                ("0011", "001", "01", "20240201", "20240210"),
                ("0011", "001", "01", "20240201", "20240210"),
            ], columns=["primaryid", "caseid", "dsg_drug_seq", "start_dt", "end_dt"]).astype("string"),
            "INDI": pd.DataFrame([
                ("0011", "001", "01", "Z indication"),
                ("0011", "001", "01", "A indication"),
                ("0011", "001", "01", "A indication"),
                ("0011", "001", "02", "A indication"),
                ("0021", "002", "01", pd.NA),
            ], columns=["primaryid", "caseid", "indi_drug_seq", "indi_pt"]).astype("string"),
            "OUTC": pd.DataFrame([
                ("0011", "001", "HO"),
                ("0011", "001", "DE"),
                ("0011", "001", "DE"),
                ("0021", "002", pd.NA),
            ], columns=["primaryid", "caseid", "outc_cod"]).astype("string"),
            "REAC": pd.DataFrame([
                ("0011", "001", "Headache"),
                ("0011", "001", "Nausea"),
                ("0021", "002", pd.NA),
            ], columns=["primaryid", "caseid", "pt"]).astype("string"),
            "RPSR": pd.DataFrame([
                ("0011", "001", "LIT"),
                ("0011", "001", "HP"),
            ], columns=["primaryid", "caseid", "rpsr_cod"]).astype("string"),
        }
        self.cleaned["DEMO"]["age"] = pd.array(["12", "30", pd.NA], dtype="string")
        self.cleaned["DEMO"]["age_cod"] = pd.array(["MON", "YR", pd.NA], dtype="string")
        self.cleaned["DRUG"]["route"] = pd.array(
            (["ORAL", "IV", "ORAL", pd.NA] if len(self.cleaned["DRUG"]) == 4
             else ["ORAL", "IV", pd.NA]), dtype="string",
        )
        self.analysis = {name: frame.copy() for name, frame in self.cleaned.items()}
        for table, column in [("THER", "start_dt"), ("THER", "end_dt")]:
            self.analysis[table][column] = pd.to_datetime(
                self.analysis[table][column], format="%Y%m%d"
            ).astype("datetime64[us]")
        self.analysis["DEMO"]["fda_dt"] = pd.to_datetime(
            self.analysis["DEMO"]["fda_dt"], format="%Y%m%d", errors="coerce"
        ).astype("datetime64[us]")
        self.views, _, _ = integrate_tables(self.analysis)
        self._tmp = tempfile.TemporaryDirectory(
            prefix=".test_export_", dir=Path(__file__).parent
        )
        self.output_dir = Path(self._tmp.name) / "exports"

    def tearDown(self):
        self._tmp.cleanup()

    def test_writes_all_tables_into_two_subdirectories(self):
        artifacts = export_tables(self.views, self.cleaned, self.output_dir)
        for name in VIEW_TABLES:
            self.assertTrue((self.output_dir / "views" / f"{name}.csv").exists())
            self.assertTrue((self.output_dir / "views" / f"{name}.csv.zip").exists())
        for name in CLEANED_TABLES:
            self.assertTrue((self.output_dir / "cleaned" / f"{name}.csv").exists())
            self.assertTrue((self.output_dir / "cleaned" / f"{name}.csv.zip").exists())
        self.assertEqual(len(artifacts), 2 * (len(VIEW_TABLES) + len(CLEANED_TABLES)))

    def test_shared_table_names_do_not_collide_across_stages(self):
        export_tables(self.views, self.cleaned, self.output_dir)
        view_reac = pd.read_csv(self.output_dir / "views" / "REAC.csv", dtype="string")
        cleaned_reac = pd.read_csv(self.output_dir / "cleaned" / "REAC.csv", dtype="string")
        self.assertIn("pt", view_reac.columns)
        self.assertEqual(len(cleaned_reac), len(self.cleaned["REAC"]))

    def test_tuple_columns_are_joined_and_na_stays_blank(self):
        export_tables(self.views, self.cleaned, self.output_dir)
        report = pd.read_csv(
            self.output_dir / "views" / "REPORT_ANALYSIS.csv",
            dtype="string", keep_default_na=False, na_values=[""],
        ).set_index("primaryid")
        self.assertEqual(report.loc["0011", "outcome_codes"], "DE;HO")
        self.assertEqual(report.loc["0011", "rpsr_codes"], "HP;LIT")
        self.assertTrue(pd.isna(report.loc["0021", "outcome_codes"]))
        drug = pd.read_csv(
            self.output_dir / "views" / "DRUG_THER_INDI.csv",
            dtype="string", keep_default_na=False, na_values=[""],
        )
        self.assertEqual(drug["indication_terms"].iloc[0], "A indication;Z indication")

    def test_datetime_columns_use_iso_dates_and_blank_nat(self):
        export_tables(self.views, self.cleaned, self.output_dir)
        ther = pd.read_csv(
            self.output_dir / "views" / "DRUG_THER_INDI.csv",
            dtype="string", keep_default_na=False, na_values=[""],
        )
        demo = pd.read_csv(
            self.output_dir / "views" / "REPORT_ANALYSIS.csv",
            dtype="string", keep_default_na=False, na_values=[""],
        ).set_index("primaryid")
        self.assertEqual(demo.loc["0021", "fda_dt"], "2025-01-02")
        self.assertTrue(pd.isna(demo.loc["0011", "fda_dt"]))
        self.assertNotIn("fda_dt", [c for c in ther.columns])

    def test_cleaned_partial_dates_are_preserved_as_strings(self):
        export_tables(self.views, self.cleaned, self.output_dir)
        demo = pd.read_csv(
            self.output_dir / "cleaned" / "DEMO.csv",
            dtype="string", keep_default_na=False, na_values=[""],
        ).set_index("primaryid")
        self.assertEqual(demo.loc["0011", "fda_dt"], "2025")

    def test_early_year_dates_export_with_four_digits_and_reload(self):
        from import_views import load_view_tables

        for view in ("DEMO_OUTC", "REPORT_ANALYSIS"):
            self.views[view].loc[0, "fda_dt"] = pd.Timestamp("0001-01-01")
        export_tables(self.views, self.cleaned, self.output_dir)
        for view in ("DEMO_OUTC", "REPORT_ANALYSIS"):
            text = pd.read_csv(self.output_dir / "views" / f"{view}.csv", dtype="string", keep_default_na=False)
            self.assertEqual(text.loc[0, "fda_dt"], "0001-01-01")
            loaded = load_view_tables(self.output_dir / "views", table_names=(view,))[view]
            self.assertEqual(loaded.loc[0, "fda_dt"], pd.Timestamp("0001-01-01"))

    def test_zip_contains_only_bare_csv_and_round_trips(self):
        export_tables(self.views, self.cleaned, self.output_dir)
        zip_path = self.output_dir / "cleaned" / "DEMO.csv.zip"
        with zipfile.ZipFile(zip_path) as archive:
            self.assertEqual(archive.namelist(), ["DEMO.csv"])
        reloaded = pd.read_csv(zip_path, dtype="string")
        self.assertEqual(len(reloaded), len(self.cleaned["DEMO"]))
        self.assertEqual(list(reloaded.columns), list(self.cleaned["DEMO"].columns))

    def test_inputs_are_not_mutated(self):
        originals = {name: frame.copy(deep=True) for name, frame in self.views.items()}
        cleaned_originals = {name: frame.copy(deep=True) for name, frame in self.cleaned.items()}
        export_tables(self.views, self.cleaned, self.output_dir)
        for name, original in originals.items():
            assert_frame_equal(self.views[name], original)
        for name, original in cleaned_originals.items():
            assert_frame_equal(self.cleaned[name], original)

    def test_missing_tables_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "views: missing tables"):
            export_tables({k: v for k, v in self.views.items() if k != "REAC"}, self.cleaned, self.output_dir)
        with self.assertRaisesRegex(ValueError, "cleaned: missing tables"):
            export_tables(self.views, {k: v for k, v in self.cleaned.items() if k != "OUTC"}, self.output_dir)

    def test_zip_each_false_skips_archives(self):
        artifacts = export_tables(self.views, self.cleaned, self.output_dir, zip_each=False)
        self.assertFalse(any(label.endswith(".zip") for label in artifacts))
        self.assertFalse((self.output_dir / "views" / "REAC.csv.zip").exists())

    def test_replacement_denial_preserves_destinations_and_allows_retry(self):
        for suffix in (".csv", ".csv.zip"):
            with self.subTest(suffix=suffix):
                destination = self.output_dir / "views" / f"DEMO_OUTC{suffix}"
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(b"previous export")
                replace = Path.replace

                def deny_target(path, target):
                    if Path(target) == destination:
                        raise PermissionError("simulated Windows file lock")
                    return replace(path, target)

                with patch.object(Path, "replace", deny_target):
                    with self.assertRaisesRegex(PermissionError, "Close applications") as raised:
                        export_tables(self.views, self.cleaned, self.output_dir)
                self.assertIn(str(destination), str(raised.exception))
                self.assertIsInstance(raised.exception.__cause__, PermissionError)
                self.assertEqual(destination.read_bytes(), b"previous export")
                temporary = destination.with_suffix(".csv.tmp" if suffix == ".csv" else ".zip.tmp")
                self.assertTrue(temporary.exists())
                export_tables(self.views, self.cleaned, self.output_dir)
                self.assertNotEqual(destination.read_bytes(), b"previous export")


if __name__ == "__main__":
    unittest.main()
