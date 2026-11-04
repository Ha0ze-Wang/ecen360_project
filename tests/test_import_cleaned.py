"""Verify cleaned source tables round-trip through export, unzip, and reload."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd
from pandas.testing import assert_frame_equal

from export_tables import CLEANED_TABLES, export_tables
from import_cleaned import load_cleaned_tables
from integrate_tables import integrate_tables
from unzip_exports import extract_zips


def _fixture_tables():
    cleaned = {
        "DEMO": pd.DataFrame([
            ("0021", "002", "F", "20250102"),
            ("0011", "001", "M", "2025"),
            ("0031", "003", pd.NA, pd.NA),
        ], columns=["primaryid", "caseid", "sex", "fda_dt"]).astype("string"),
        "DRUG": pd.DataFrame([
            ("0011", "001", "01", "PS", "NA"),
            ("0011", "001", "02", "DN", "OTHER DRUG"),
            ("0021", "002", "01", "C", "DRUG TWO"),
        ], columns=["primaryid", "caseid", "drug_seq", "role_cod", "drugname"]).astype("string"),
        "THER": pd.DataFrame([
            ("0011", "001", "01", "20240101", "20240110"),
        ], columns=["primaryid", "caseid", "dsg_drug_seq", "start_dt", "end_dt"]).astype("string"),
        "INDI": pd.DataFrame([
            ("0011", "001", "01", "Z indication"),
            ("0021", "002", "01", pd.NA),
        ], columns=["primaryid", "caseid", "indi_drug_seq", "indi_pt"]).astype("string"),
        "OUTC": pd.DataFrame([
            ("0011", "001", "HO"),
            ("0021", "002", pd.NA),
        ], columns=["primaryid", "caseid", "outc_cod"]).astype("string"),
        "REAC": pd.DataFrame([
            ("0011", "001", "Headache"),
            ("0021", "002", pd.NA),
        ], columns=["primaryid", "caseid", "pt"]).astype("string"),
        "RPSR": pd.DataFrame([
            ("0011", "001", "LIT"),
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
    views, _, _ = integrate_tables(analysis)
    return cleaned, views


class ImportCleanedTests(unittest.TestCase):
    def setUp(self):
        self.cleaned, self.views = _fixture_tables()
        self._tmp = tempfile.TemporaryDirectory(
            prefix=".test_import_", dir=Path(__file__).parent
        )
        self.export_dir = Path(self._tmp.name) / "exports"
        export_tables(self.views, self.cleaned, self.export_dir)
        self.cleaned_dir = self.export_dir / "cleaned"

    def tearDown(self):
        self._tmp.cleanup()

    def _remove_loose_csvs(self):
        for csv_path in self.cleaned_dir.glob("*.csv"):
            csv_path.unlink()

    def test_extract_then_load_round_trips_every_table(self):
        self._remove_loose_csvs()
        extracted = extract_zips(self.export_dir, subdirs=("cleaned",))
        self.assertEqual(len(extracted), len(CLEANED_TABLES))
        loaded = load_cleaned_tables(self.cleaned_dir)
        for name in CLEANED_TABLES:
            assert_frame_equal(
                loaded[name].reset_index(drop=True),
                self.cleaned[name].reset_index(drop=True),
            )

    def test_loads_without_reconstruction_preserves_partial_dates_and_na(self):
        loaded = load_cleaned_tables(self.cleaned_dir)
        demo = loaded["DEMO"].set_index("primaryid")
        self.assertEqual(demo.loc["0011", "fda_dt"], "2025")
        self.assertEqual(demo.loc["0021", "fda_dt"], "20250102")
        self.assertTrue(pd.isna(demo.loc["0031", "fda_dt"]))
        self.assertEqual(loaded["DRUG"]["drugname"].iloc[0], "NA")
        self.assertEqual(str(loaded["DEMO"]["fda_dt"].dtype), "string")

    def test_extract_skips_existing_unless_overwrite(self):
        marker = self.cleaned_dir / "DEMO.csv"
        marker.write_text("sentinel", encoding="utf-8")
        extract_zips(self.export_dir, subdirs=("cleaned",))
        self.assertEqual(marker.read_text(encoding="utf-8"), "sentinel")
        extract_zips(self.export_dir, subdirs=("cleaned",), overwrite=True)
        self.assertNotEqual(marker.read_text(encoding="utf-8"), "sentinel")

    def test_missing_csv_is_reported(self):
        self._remove_loose_csvs()
        with self.assertRaisesRegex(FileNotFoundError, "Missing cleaned CSV"):
            load_cleaned_tables(self.cleaned_dir)

    def test_missing_directories_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Export directory not found"):
            extract_zips(self.export_dir / "absent")
        with self.assertRaisesRegex(ValueError, "Export subdirectory not found"):
            extract_zips(self.export_dir, subdirs=("missing",))


if __name__ == "__main__":
    unittest.main()
