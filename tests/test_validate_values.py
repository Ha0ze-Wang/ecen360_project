"""Checks for precision-aware validity assessment and field-only cleaning."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from pandas.testing import assert_frame_equal

from normalize_unknowns import normalize, normalize_dates, prepare_date_metadata
from normalized_datasets import load_normalized_tables, save_normalized_tables
from stack_datasets import load_and_stack_table
from validate_values import assess_invalid_values, clean_invalid_values, validation_rule_catalog


class InvalidValueTests(unittest.TestCase):
    def assess(self, tables, **kwargs):
        metadata, audit = prepare_date_metadata(tables)
        summary, findings = assess_invalid_values(tables, metadata, **kwargs)
        self.assertTrue((summary["Total Rows"] == summary["Assessed Rows"] + summary["Missing Inputs"] + summary["Invalid Inputs"]).all())
        self.assertTrue((summary["Assessed Rows"] == summary["Passed Rows"] + summary["Flagged Rows"] + summary["Indeterminate"]).all())
        self.assertTrue(summary["Passed Rows"].ge(0).all())
        return summary.set_index("Rule"), findings, audit

    def test_partial_bounds_and_calendar_errors_preserve_original_precision(self):
        source = pd.DataFrame({"start_dt": ["202402", "2024", "20240229.0", "20230229", "0000", None]}, index=[7, 7, 2, 3, 4, 5])
        before = source.copy(deep=True)
        metadata, audit = prepare_date_metadata({"THER": source})
        dates = metadata["THER"]["start_dt"]
        self.assertEqual(dates["Status"].tolist(), ["month", "year", "day", "invalid", "invalid", "missing"])
        self.assertEqual(dates["Earliest"].iloc[0], pd.Timestamp("2024-02-01"))
        self.assertEqual(dates["Latest"].iloc[0], pd.Timestamp("2024-02-29"))
        self.assertEqual(dates["Latest"].iloc[1], pd.Timestamp("2024-12-31"))
        self.assertEqual(str(dates["Earliest"].dtype), "datetime64[us]")
        self.assertEqual(audit["Invalid"].tolist(), [2])
        assert_frame_equal(source, before)
        self.assertTrue(dates.index.equals(source.index))

    def test_very_old_and_future_calendar_dates_remain_parseable(self):
        source = pd.DataFrame({"event_dt": ["00010101", "1500", "250002", "99991231"]})
        metadata, _ = prepare_date_metadata({"DEMO": source})
        self.assertEqual(metadata["DEMO"]["event_dt"]["Status"].tolist(), ["day", "year", "month", "day"])
        summary, findings, _ = self.assess({"DEMO": source})
        self.assertEqual(summary.loc["DEMO.event_dt.calendar", "Flagged Rows"], 0)
        self.assertTrue(findings["Action"].eq("review").all())

    def test_complete_dates_and_datetime_inputs_use_same_classification(self):
        source = pd.DataFrame({"event_dt": pd.to_datetime(["2025-01-02 13:00", None]).astype("datetime64[us]")})
        metadata, _ = prepare_date_metadata({"DEMO": source})
        parsed, _ = normalize_dates(source, "DEMO")
        self.assertEqual(metadata["DEMO"]["event_dt"]["Earliest"].iloc[0], parsed["event_dt"].iloc[0])
        self.assertEqual(metadata["DEMO"]["event_dt"]["Status"].tolist(), ["day", "missing"])

    def test_closed_codes_accept_release_exceptions_and_numeric_artifacts(self):
        tables = {
            "DEMO": pd.DataFrame({"occp_cod": ["hp", "OT", "XX"], "rept_cod": ["5DAY", "30DAY", "DIR"], "sex": ["f", "M", "X"]}),
            "DRUG": pd.DataFrame({"role_cod": ["DN", "PS", "BAD"], "val_vbm": ["1.0", "2.000", "1.5"], "dechal": ["D", "Y", "N"]}),
        }
        summary, findings, _ = self.assess(tables)
        self.assertEqual(summary.loc["DEMO.occp_cod.domain", "Flagged Rows"], 1)
        self.assertEqual(summary.loc["DEMO.rept_cod.domain", "Flagged Rows"], 0)
        self.assertEqual(summary.loc["DRUG.val_vbm.domain", "Flagged Rows"], 1)
        self.assertEqual(summary.loc["DRUG.role_cod.domain", "Flagged Rows"], 1)
        self.assertTrue(findings["Row Position"].eq(2).all())

    def test_open_vocabularies_and_drug_text_are_not_filtered(self):
        table = pd.DataFrame({"drugname": ["DRUG (500 MG)."], "prod_ai": ["A\\B"], "route": ["NEW ROUTE"], "dose_freq": ["NEW_FREQ"], "cum_dose_unit": ["NEW_UNIT"], "dose_amt": ["one tablet"]})
        _, findings, _ = self.assess({"DRUG": table})
        self.assertTrue(findings.empty)
        cleaned, _ = clean_invalid_values({"DRUG": table}, findings)
        assert_frame_equal(cleaned["DRUG"], table)

    def test_numerics_keep_zero_age_and_duration_but_clear_zero_weight(self):
        tables = {
            "DEMO": pd.DataFrame({"age": ["0", "-1", "inf", "garbage"], "wt": ["0", "-2", "inf", "1.5"]}),
            "THER": pd.DataFrame({"dur": ["0", "-1", "inf", "1.5"]}),
            "DRUG": pd.DataFrame({"nda_num": ["00123", "123.0", "12.5", "NDA 1"]}),
        }
        summary, findings, _ = self.assess(tables)
        self.assertEqual(summary.loc["DEMO.age.numeric", "Flagged Rows"], 3)
        self.assertEqual(summary.loc["DEMO.wt.numeric", "Flagged Rows"], 3)
        self.assertEqual(summary.loc["THER.dur.numeric", "Flagged Rows"], 2)
        self.assertEqual(summary.loc["DRUG.nda_num.numeric_identifier", "Flagged Rows"], 2)
        cleaned, log = clean_invalid_values(tables, findings)
        self.assertEqual(cleaned["DEMO"]["age"].iloc[0], "0")
        self.assertEqual(cleaned["THER"]["dur"].iloc[0], "0")
        self.assertEqual(cleaned["DRUG"]["nda_num"].iloc[0], "00123")
        self.assertEqual(log["Cells Cleared"].sum(), 10)
        self.assertEqual(log["Removed"].sum(), 0)

    def test_age_review_converts_all_units_and_requires_usable_units(self):
        source = pd.DataFrame({
            "age": ["10950", "120", "12", "1440", "6261", "1051920", "121", "15", "9", None],
            "age_cod": ["DY", "YR", "DEC", "MON", "WK", "HR", "YR", None, "BAD", "YR"],
        })
        summary, findings, _ = self.assess({"DEMO": source})
        self.assertEqual(summary.loc["DEMO.age.above_review_limit", "Flagged Rows"], 1)
        self.assertEqual(summary.loc["DEMO.age.unit_unavailable", "Flagged Rows"], 2)
        cleaned, _ = clean_invalid_values({"DEMO": source}, findings)
        self.assertEqual(cleaned["DEMO"]["age"].iloc[6], "121")
        self.assertEqual(cleaned["DEMO"]["age"].iloc[8], "9")
        self.assertTrue(pd.isna(cleaned["DEMO"]["age_cod"].iloc[8]))

    def test_date_ordering_uses_ranges_and_counts_unavailable_inputs(self):
        source = pd.DataFrame({
            "start_dt": ["202503", "2025", "2024", None, "invalid", "20250301", "20250228"],
            "end_dt": ["202502", "202503", "20250101", "2025", "2025", "20250301", "20250301"],
        })
        summary, findings, _ = self.assess({"THER": source})
        row = summary.loc["THER.start_dt.after_end_dt"]
        self.assertEqual(row["Flagged Rows"], 1)
        self.assertEqual(row["Indeterminate"], 1)
        self.assertEqual(row["Missing Inputs"], 1)
        self.assertEqual(row["Invalid Inputs"], 1)
        self.assertEqual(row["Passed Rows"], 3)
        cleaned, _ = clean_invalid_values({"THER": source}, findings)
        self.assertEqual(cleaned["THER"]["start_dt"].iloc[0], "202503")
        self.assertTrue(pd.isna(cleaned["THER"]["start_dt"].iloc[4]))

    def test_review_boundaries_and_future_expiration_exception(self):
        tables = {
            "DEMO": pd.DataFrame({"event_dt": ["1899", "1900", "2025", "20250630", "202507", "15000101"]}),
            "DRUG": pd.DataFrame({"exp_dt": ["20300101"]}),
        }
        summary, findings, _ = self.assess(tables)
        self.assertEqual(summary.loc["DEMO.event_dt.before_review_date", "Flagged Rows"], 2)
        self.assertEqual(summary.loc["DEMO.event_dt.after_snapshot", "Flagged Rows"], 1)
        self.assertEqual(summary.loc["DEMO.event_dt.after_snapshot", "Indeterminate"], 1)
        self.assertNotIn("DRUG.exp_dt.after_snapshot", summary.index)
        cleaned, log = clean_invalid_values(tables, findings)
        assert_frame_equal(cleaned["DEMO"], tables["DEMO"])
        self.assertEqual(log["Cells Cleared"].sum(), 0)

    def test_cleaning_preserves_duplicate_indexes_rows_keys_and_sources(self):
        source = normalize(pd.DataFrame({"primaryid": ["0011", "0011", "0021"], "caseid": ["001", "001", "002"], "drug_seq": ["01", "02", "01"], "role_cod": ["BAD", "PS", "DN"], "exp_dt": ["20250230", "2025", "20300101"]}, index=[7, 7, 2]))
        before = source.copy(deep=True)
        _, findings, _ = self.assess({"DRUG": source})
        cleaned, log = clean_invalid_values({"DRUG": source}, findings)
        assert_frame_equal(source, before)
        assert_frame_equal(cleaned["DRUG"][["primaryid", "caseid", "drug_seq"]], before[["primaryid", "caseid", "drug_seq"]])
        self.assertEqual(cleaned["DRUG"]["role_cod"].iloc[1], "PS")
        self.assertEqual(cleaned["DRUG"]["exp_dt"].iloc[1], "2025")
        self.assertEqual(log["Cells Cleared"].sum(), 2)
        _, repeated_findings, _ = self.assess(cleaned)
        repeated, repeated_log = clean_invalid_values(cleaned, repeated_findings)
        assert_frame_equal(repeated["DRUG"], cleaned["DRUG"])
        self.assertTrue(repeated_log.empty)

    def test_stale_findings_and_key_clear_attempts_raise(self):
        source = pd.DataFrame({"primaryid": ["1", "2"], "sex": ["X", "F"]})
        _, findings, _ = self.assess({"DEMO": source})
        with self.assertRaisesRegex(ValueError, "Stale"):
            clean_invalid_values({"DEMO": source.iloc[::-1]}, findings)
        bad = findings.copy()
        bad["Column"] = "primaryid"
        bad["Original Value"] = "1"
        with self.assertRaisesRegex(ValueError, "keys"):
            clean_invalid_values({"DEMO": source}, bad)

    def test_datetime_review_findings_can_be_cleaned_without_format_mismatches(self):
        source = pd.DataFrame({"event_dt": pd.Series([pd.Timestamp("1500-01-01"), pd.Timestamp("2500-01-01")], dtype="datetime64[us]")})
        _, findings, _ = self.assess({"DEMO": source})
        cleaned, log = clean_invalid_values({"DEMO": source}, findings)
        assert_frame_equal(cleaned["DEMO"], source)
        self.assertEqual(log["Cells Cleared"].sum(), 0)

    def test_duplicate_findings_count_a_cleared_cell_once(self):
        source = pd.DataFrame({"sex": ["X"]})
        _, findings, _ = self.assess({"DEMO": source})
        duplicated = pd.concat([findings, findings], ignore_index=True)
        cleaned, log = clean_invalid_values({"DEMO": source}, duplicated)
        self.assertTrue(pd.isna(cleaned["DEMO"]["sex"].iloc[0]))
        self.assertEqual(log["Cells Cleared"].sum(), 1)

    def test_fresh_and_cached_normalization_produce_identical_validation(self):
        source = {"DRUG": normalize(pd.DataFrame({
            "primaryid": ["00011", "00012"], "caseid": ["0001", "0001"],
            "drugname": ["NA", "DRUG"], "nda_num": ["00123", "NDA 1"],
            "role_cod": ["DN", "BAD"], "exp_dt": ["202402", "20250230"],
        }))}
        with TemporaryDirectory(prefix=".test_value_cache_", dir=Path(__file__).parent) as directory:
            save_normalized_tables(source, directory)
            cached = load_normalized_tables(["DRUG"], directory)
        assert_frame_equal(cached["DRUG"], source["DRUG"])
        fresh_summary, fresh_findings, _ = self.assess(source)
        cached_summary, cached_findings, _ = self.assess(cached)
        assert_frame_equal(cached_summary, fresh_summary)
        assert_frame_equal(cached_findings, fresh_findings)
        self.assertEqual(cached["DRUG"]["drugname"].iloc[0], "NA")

    def test_legacy_ingestion_artifacts_are_retained_without_reconstruction(self):
        tables = {
            "DEMO": pd.DataFrame({"event_dt": ["10101.0", "20250230"]}),
            "DRUG": pd.DataFrame({"nda_num": ["1.8612000135015708e+16", "1e3", "BAD", "00123.0"]}),
        }
        summary, findings, _ = self.assess(tables)
        self.assertEqual(summary.loc["DEMO.event_dt.calendar", "Flagged Rows"], 1)
        self.assertEqual(summary.loc["DEMO.event_dt.calendar", "Invalid Inputs"], 1)
        self.assertEqual(summary.loc["DEMO.event_dt.possible_leading_zero_loss", "Flagged Rows"], 1)
        self.assertEqual(summary.loc["DRUG.nda_num.numeric_identifier", "Flagged Rows"], 1)
        self.assertEqual(summary.loc["DRUG.nda_num.scientific_notation", "Flagged Rows"], 2)
        cleaned, log = clean_invalid_values(tables, findings)
        self.assertEqual(cleaned["DEMO"]["event_dt"].iloc[0], "10101.0")
        self.assertEqual(cleaned["DRUG"]["nda_num"].iloc[0], "1.8612000135015708e+16")
        self.assertTrue(pd.isna(cleaned["DEMO"]["event_dt"].iloc[1]))
        self.assertEqual(log["Cells Cleared"].sum(), 2)
        parsed, _ = normalize_dates(cleaned["DEMO"], "DEMO")
        self.assertTrue(parsed["event_dt"].isna().all())

    def test_raw_loader_preserves_numeric_strings_and_encoding_fallback(self):
        for encoding in ["utf-8", "latin1"]:
            with self.subTest(encoding=encoding), TemporaryDirectory(prefix=".test_value_stack_", dir=Path(__file__).parent) as directory:
                ascii_dir = Path(directory) / "Q3" / "ASCII"
                ascii_dir.mkdir(parents=True)
                path = ascii_dir / "DRUG24Q3.txt"
                path.write_text("primaryid$nda_num$exp_dt$drugname\n00011$087814087815087816$00010101$CAFE\u00c9\n00012$00123$2025$NA\n", encoding=encoding)
                with redirect_stdout(StringIO()):
                    result = load_and_stack_table("DRUG", directory, ["Q3"])
                self.assertEqual(result["primaryid"].iloc[0], "00011")
                self.assertEqual(result["nda_num"].iloc[0], "087814087815087816")
                self.assertEqual(result["exp_dt"].iloc[0], "00010101")
                self.assertEqual(result["drugname"].tolist(), ["CAFE\u00c9", "NA"])
                self.assertTrue(all(isinstance(dtype, pd.StringDtype) for dtype in result.dtypes))

    def test_empty_tables_all_missing_columns_and_no_date_tables(self):
        tables = {"DEMO": pd.DataFrame({"event_dt": pd.Series([], dtype="string"), "age": pd.Series([], dtype="string")}), "REAC": pd.DataFrame({"primaryid": ["01"], "pt": ["ANY TERM"]})}
        summary, findings, _ = self.assess(tables)
        self.assertTrue(findings.empty)
        self.assertTrue(summary["Flagged %"].eq(0).all())
        self.assess({"THER": pd.DataFrame({"start_dt": [None], "end_dt": [None]})})
        self.assertTrue(validation_rule_catalog()["Rule"].is_unique)

    def test_metadata_alignment_and_cutoff_validation(self):
        source = pd.DataFrame({"event_dt": ["2025", "2024"]})
        metadata, _ = prepare_date_metadata({"DEMO": source})
        with self.assertRaisesRegex(ValueError, "align"):
            assess_invalid_values({"DEMO": source.iloc[:1]}, metadata)
        for cutoff in [None, pd.NaT, "2025-06-30T00:00:00Z"]:
            with self.subTest(cutoff=cutoff), self.assertRaises(ValueError):
                assess_invalid_values({"DEMO": source}, metadata, snapshot_date=cutoff)


if __name__ == "__main__":
    unittest.main()
