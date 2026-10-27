"""Focused regression checks for report-version assessment and cleaning."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd
from pandas.testing import assert_frame_equal

from data_utils import assess_report_versions, clean_report_versions, drop_deleted_caseids
from normalize_unknowns import prepare_date_metadata
from validate_values import assess_invalid_values, clean_invalid_values


class ReportVersionTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(prefix=".test_report_versions_", dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup)
        self.datasets = Path(self.temp.name)
        self.delete_paths = []
        for folder, quarter in [("Q3", "24Q3"), ("Q4", "24Q4"), ("Q1", "25Q1"), ("Q2", "25Q2")]:
            path = self.datasets / folder / "Deleted" / f"DELETE{quarter}.txt"
            path.parent.mkdir(parents=True)
            path.write_text(" \n", encoding="utf-8")
            self.delete_paths.append(path)
        self.delete_paths[0].write_text("caseid\n31\n\n", encoding="utf-8")
        self.delete_paths[1].write_text("31\n777\n", encoding="utf-8")
        self.demo = pd.DataFrame([
            ("111", "11", "1", "I", "original"),
            ("111", "11", "1", "I", "original"),
            ("112", "11", "2", "F", "updated"),
            ("219", "21", "9", "F", "older"),
            ("2110", "21", "10", "F", "latest"),
            ("311", "31", "1", "I", "deleted initial"),
            ("312", "31", "2", "F", "deleted follow-up"),
            ("411", "41", "1", "I", "retained duplicate"),
            ("411", "41", "1", "I", "retained duplicate"),
        ], columns=["primaryid", "caseid", "caseversion", "i_f_code", "note"]).astype("string")
        self.drug = pd.DataFrame({
            "primaryid": ["112", "112", "112", "2110", "411", "111", "219", "311", "999", pd.NA],
            "drug_seq": ["1", "1", "2", "1", "1", "1", "1", "1", "1", "1"],
        }).astype("string")
        self.tables = {"DEMO": self.demo, "DRUG": self.drug}

    def test_assessment_counts_every_original_row(self):
        before = self.demo.copy(deep=True)
        result = assess_report_versions(self.demo, self.datasets).set_index("Metric")["Count"]
        self.assertEqual(result["DEMO rows"], 9)
        self.assertEqual(result["Unique primaryids"], 7)
        self.assertEqual(result["Rows in repeated-primaryid groups"], 4)
        self.assertEqual(result["Repeated primaryids"], 2)
        self.assertEqual(result["Exact duplicate rows beyond first"], 2)
        self.assertEqual(result["Cases with multiple available versions"], 3)
        self.assertEqual(result["Initial reports (I)"], 5)
        self.assertEqual(result["Follow-up reports (F)"], 4)
        self.assertEqual(result["Unique DELETE caseids"], 2)
        self.assertEqual(result["DELETE caseids matching DEMO"], 1)
        self.assertEqual(result["DEMO rows matching DELETE caseids"], 2)
        assert_frame_equal(self.demo, before)

    def test_master_ids_stages_and_legitimate_detail_rows(self):
        before = {name: frame.copy(deep=True) for name, frame in self.tables.items()}
        cleaned, allowed, log = clean_report_versions(self.tables, self.datasets)
        self.assertEqual(allowed, {"112", "2110", "411"})
        self.assertEqual(cleaned["DEMO"]["primaryid"].tolist(), ["112", "2110", "411"])
        self.assertTrue(cleaned["DEMO"]["caseid"].is_unique)
        self.assertTrue(cleaned["DEMO"]["primaryid"].is_unique)
        self.assertEqual(cleaned["DRUG"]["primaryid"].tolist(), ["112", "112", "112", "2110", "411"])
        self.assertEqual(cleaned["DRUG"]["drug_seq"].tolist(), ["1", "1", "2", "1", "1"])
        row_steps = log.loc[(log["Table"] == "DEMO") & (log["Metric"] == "Rows")]
        self.assertEqual(row_steps["Before"].tolist(), [9, 7, 5])
        self.assertEqual(row_steps["After"].tolist(), [7, 5, 3])
        duplicate_id_step = log.loc[(log["Step"] == "identical_duplicates") & (log["Metric"] == "Unique primaryids")]
        self.assertEqual(duplicate_id_step["Removed"].tolist(), [0])
        self.assertEqual(cleaned["DEMO"]["i_f_code"].value_counts().to_dict(), {"F": 2, "I": 1})
        for name, original in before.items():
            assert_frame_equal(self.tables[name], original)
            self.assertEqual(list(cleaned[name].columns), list(original.columns))
        self.assertTrue(cleaned["DRUG"]["primaryid"].isin(allowed).all())

    def test_latest_report_with_invalid_date_keeps_its_report_membership(self):
        tables = {name: frame.copy() for name, frame in self.tables.items()}
        tables["DEMO"]["event_dt"] = "20250101"
        tables["DEMO"].loc[tables["DEMO"]["primaryid"].eq("112"), "event_dt"] = "20250230"
        id_cleaned, allowed, _ = clean_report_versions(tables, self.datasets)
        metadata, _ = prepare_date_metadata(id_cleaned)
        _, findings = assess_invalid_values(id_cleaned, metadata)
        cleaned, log = clean_invalid_values(id_cleaned, findings)
        self.assertEqual(set(cleaned["DEMO"]["primaryid"]), allowed)
        self.assertNotIn("111", allowed)
        self.assertTrue(cleaned["DEMO"].loc[cleaned["DEMO"]["primaryid"].eq("112"), "event_dt"].isna().all())
        assert_frame_equal(cleaned["DRUG"], id_cleaned["DRUG"])
        self.assertEqual(log["Cells Cleared"].sum(), 1)

    def test_conflicting_primaryid_is_assessed_and_blocks_cleaning(self):
        demo = self.demo.copy()
        demo.loc[1, "note"] = "conflicting value"
        assessment = assess_report_versions(demo, self.datasets).set_index("Metric")["Count"]
        self.assertEqual(assessment["Conflicting primaryid groups"], 1)
        with self.assertRaisesRegex(ValueError, "Conflicting DEMO rows share primaryid"):
            clean_report_versions({"DEMO": demo}, self.datasets)

    def test_conflicting_caseversion_pair_blocks_cleaning(self):
        demo = self.demo.copy()
        demo.loc[1, "primaryid"] = "different_id"
        assessment = assess_report_versions(demo, self.datasets).set_index("Metric")["Count"]
        self.assertEqual(assessment["Conflicting case/version pairs"], 1)
        with self.assertRaisesRegex(ValueError, "Distinct primaryids share"):
            clean_report_versions({"DEMO": demo}, self.datasets)

    def test_delete_helper_preserves_string_and_integer_dtypes(self):
        for ids in [pd.Series(["31", "11"], dtype="string"), pd.Series([31, 11], dtype="int64")]:
            with self.subTest(dtype=ids.dtype):
                demo = pd.DataFrame({"caseid": ids})
                before = demo.copy(deep=True)
                actual = drop_deleted_caseids(demo, self.datasets)
                assert_frame_equal(actual, demo.iloc[[1]])
                assert_frame_equal(demo, before)

    def test_empty_delete_files_are_supported(self):
        for path in self.delete_paths:
            path.write_text("\n \n", encoding="utf-8")
        assert_frame_equal(drop_deleted_caseids(self.demo, self.datasets), self.demo)

    def test_missing_delete_file_raises(self):
        self.delete_paths[-1].unlink()
        with self.assertRaises(FileNotFoundError):
            drop_deleted_caseids(self.demo, self.datasets)

    def test_unparseable_or_invalid_versions_raise(self):
        for version in ["bad", "0", "-1", "1.5", "inf", pd.NA]:
            with self.subTest(version=version):
                demo = self.demo.copy()
                demo.loc[4, "caseversion"] = version
                with self.assertRaises(ValueError):
                    clean_report_versions({"DEMO": demo}, self.datasets)

    def test_numeric_version_ties_raise_instead_of_choosing_arbitrarily(self):
        demo = self.demo.copy()
        demo.loc[3, "caseversion"] = "010"
        with self.assertRaisesRegex(ValueError, "Ambiguous numeric caseversions"):
            clean_report_versions({"DEMO": demo}, self.datasets)

    def test_cleaning_is_idempotent(self):
        once, first_allowed, _ = clean_report_versions(self.tables, self.datasets)
        twice, second_allowed, log = clean_report_versions(once, self.datasets)
        self.assertEqual(first_allowed, second_allowed)
        for table in once:
            assert_frame_equal(once[table], twice[table])
        self.assertTrue(log["Removed"].eq(0).all())

    def test_all_cases_deleted_preserves_empty_table_schemas(self):
        self.delete_paths[0].write_text("11\n21\n31\n41\n", encoding="utf-8")
        cleaned, allowed, _ = clean_report_versions(self.tables, self.datasets)
        self.assertEqual(allowed, set())
        for name, frame in cleaned.items():
            self.assertTrue(frame.empty)
            self.assertEqual(list(frame.columns), list(self.tables[name].columns))


if __name__ == "__main__":
    unittest.main()
