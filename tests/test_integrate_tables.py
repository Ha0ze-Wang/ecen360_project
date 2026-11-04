"""Verify FDA AEMS integration cardinality, summaries, and source preservation."""

import unittest

import pandas as pd
from pandas.testing import assert_frame_equal

from integrate_tables import OUTCOME_CODES, assess_join_coverage, integrate_tables


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tables = {
            "DEMO": pd.DataFrame([
                ("0021", "002", "F", "20250102"),
                ("0011", "001", "M", "20250101"),
                ("0031", "003", pd.NA, pd.NA),
            ], columns=["primaryid", "caseid", "sex", "fda_dt"]).astype("string"),
            "DRUG": pd.DataFrame([
                ("0011", "001", "01", "PS", "NA", "1", "lot-a"),
                ("0011", "001", "01", "PS", "NA", "2", "lot-b"),
                ("0011", "001", "02", "DN", "OTHER DRUG", pd.NA, pd.NA),
                ("0021", "002", "01", "C", "DRUG TWO", pd.NA, pd.NA),
            ], columns=["primaryid", "caseid", "drug_seq", "role_cod", "drugname", "dose_amt", "lot_num"]).astype("string"),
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
                ("0011", "001", "Headache", "a"),
                ("0011", "001", "Headache", "b"),
                ("0011", "001", "Nausea", pd.NA),
                ("0021", "002", pd.NA, pd.NA),
            ], columns=["primaryid", "caseid", "pt", "drug_rec_act"]).astype("string"),
            "RPSR": pd.DataFrame([
                ("0011", "001", "LIT"),
                ("0011", "001", "HP"),
                ("0011", "001", "HP"),
            ], columns=["primaryid", "caseid", "rpsr_cod"]).astype("string"),
        }
        self.tables["DEMO"]["age"] = pd.array(["12", "30", pd.NA], dtype="string")
        self.tables["DEMO"]["age_cod"] = pd.array(["MON", "YR", pd.NA], dtype="string")
        self.tables["DRUG"]["route"] = pd.array(
            (["ORAL", "IV", "ORAL", pd.NA] if len(self.tables["DRUG"]) == 4
             else ["ORAL", "IV", pd.NA]), dtype="string",
        )
        for table, column in [("DEMO", "fda_dt"), ("THER", "start_dt"), ("THER", "end_dt")]:
            self.tables[table][column] = pd.to_datetime(self.tables[table][column], format="%Y%m%d").astype("datetime64[us]")
        for frame in self.tables.values():
            frame.index = pd.Index(range(10, 10 + len(frame)))

    def test_repeated_drug_keys_and_multiple_children_do_not_multiply_rows(self):
        views, audit, _ = integrate_tables(self.tables)
        drug = views["DRUG_THER_INDI"]
        self.assertEqual(len(drug), 4)
        self.assertEqual(drug["drug_row_id"].tolist(), [0, 1, 2, 3])
        self.assertEqual(drug["dose_amt"].iloc[:2].tolist(), ["1", "2"])
        self.assertEqual(drug["lot_num"].iloc[:2].tolist(), ["lot-a", "lot-b"])
        self.assertEqual(drug["n_therapy_rows"].tolist(), [3, 3, 0, 0])
        self.assertEqual(drug["n_indication_rows"].tolist(), [3, 3, 1, 1])
        self.assertEqual(drug["n_indications"].tolist(), [2, 2, 1, 0])
        self.assertEqual(drug["indication_terms"].iloc[0], ("A indication", "Z indication"))
        self.assertTrue(pd.isna(drug["indication_terms"].iloc[3]))
        self.assertEqual(audit["Cardinality"].tolist().count("many_to_one"), 2)
        self.assertTrue(audit["Left Rows"].eq(audit["Output Rows"]).all())
        self.assertTrue((audit["Matched Left Rows"] + audit["Unmatched Left Rows"]).eq(audit["Left Rows"]).all())

    def test_report_summaries_count_original_rows_and_distinct_values(self):
        views, _, _ = integrate_tables(self.tables)
        report = views["REPORT_ANALYSIS"].set_index("primaryid")
        self.assertEqual(report.index.tolist(), ["0021", "0011", "0031"])
        expected = {
            "n_drug_rows": 3, "n_drugs": 2, "n_suspect_drugs": 1,
            "n_reaction_rows": 3, "n_reactions": 2, "n_therapy_rows": 3,
            "n_indication_rows": 4, "n_indications": 2, "n_rpsr_rows": 3,
            "n_rpsr_codes": 2, "n_outcome_rows": 3, "n_outcomes": 2,
        }
        for column, value in expected.items():
            with self.subTest(column=column):
                self.assertEqual(report.loc["0011", column], value)
                self.assertEqual(str(report[column].dtype), "Int64")
        self.assertEqual(report.loc["0011", "rpsr_codes"], ("HP", "LIT"))
        self.assertEqual(report.loc["0021", "n_indication_rows"], 1)
        self.assertEqual(report.loc["0021", "n_indications"], 0)
        self.assertEqual(report.loc["0031", "n_drugs"], 0)
        self.assertTrue(pd.isna(report.loc["0031", "rpsr_codes"]))

    def test_outcome_flags_preserve_unknowns_and_all_recorded_codes(self):
        views, _, _ = integrate_tables(self.tables)
        report = views["DEMO_OUTC"].set_index("primaryid")
        self.assertEqual(report.loc["0011", "outcome_codes"], ("DE", "HO"))
        self.assertTrue(report.loc["0011", "outc_DE"])
        self.assertTrue(report.loc["0011", "outc_HO"])
        self.assertFalse(report.loc["0011", "outc_LT"])
        for pid in ["0021", "0031"]:
            self.assertTrue(pd.isna(report.loc[pid, "outcome_codes"]))
            for code in OUTCOME_CODES:
                self.assertTrue(pd.isna(report.loc[pid, f"outc_{code}"]))
                self.assertEqual(str(report[f"outc_{code}"].dtype), "boolean")
        self.assertEqual(report.loc["0021", "n_outcome_rows"], 1)
        self.assertEqual(report.loc["0031", "n_outcome_rows"], 0)
        self.assertEqual(report.loc["0021", "n_outcomes"], 0)

    def test_unrecognized_outcome_code_is_not_a_recorded_outcome(self):
        self.tables["OUTC"].loc[13, "outc_cod"] = "INVALID"
        views, _, _ = integrate_tables(self.tables)
        report = views["DEMO_OUTC"].set_index("primaryid")
        self.assertEqual(report.loc["0021", "n_outcome_rows"], 1)
        self.assertEqual(report.loc["0021", "n_outcomes"], 0)
        self.assertTrue(pd.isna(report.loc["0021", "outc_DE"]))

    def test_inputs_identifiers_dates_and_pass_through_details_are_preserved(self):
        originals = {name: frame.copy(deep=True) for name, frame in self.tables.items()}
        views, _, _ = integrate_tables(self.tables)
        for name, original in originals.items():
            assert_frame_equal(self.tables[name], original)
        for name in ["REAC", "RPSR"]:
            assert_frame_equal(views[name], originals[name])
        for output, source in [("DRUG_THER_INDI", "DRUG"), ("DEMO_OUTC", "DEMO")]:
            assert_frame_equal(
                views[output][originals[source].columns].reset_index(drop=True),
                originals[source].reset_index(drop=True),
            )
        self.assertEqual(views["DRUG_THER_INDI"]["drug_seq"].tolist(), ["01", "01", "02", "01"])
        self.assertEqual(views["DRUG_THER_INDI"]["drugname"].iloc[0], "NA")
        self.assertEqual(str(views["REPORT_ANALYSIS"]["fda_dt"].dtype), "datetime64[us]")
        self.assertEqual(str(self.tables["THER"]["start_dt"].dtype), "datetime64[us]")

    def test_empty_detail_tables_keep_every_report(self):
        self.tables = {name: frame if name == "DEMO" else frame.iloc[:0] for name, frame in self.tables.items()}
        views, audit, _ = integrate_tables(self.tables)
        self.assertEqual(len(views["REPORT_ANALYSIS"]), 3)
        self.assertEqual(len(views["DRUG_THER_INDI"]), 0)
        self.assertTrue(views["REPORT_ANALYSIS"]["n_drugs"].eq(0).all())
        self.assertTrue(views["REPORT_ANALYSIS"]["outc_DE"].isna().all())
        self.assertEqual(len(audit), 9)

    def test_all_empty_inputs_keep_schemas(self):
        self.tables = {name: frame.iloc[:0] for name, frame in self.tables.items()}
        views, audit, coverage = integrate_tables(self.tables)
        self.assertTrue(all(frame.empty for frame in views.values()))
        self.assertIn("outcome_codes", views["DEMO_OUTC"])
        self.assertIn("indication_terms", views["DRUG_THER_INDI"])
        self.assertIn("n_reactions", views["REPORT_ANALYSIS"])
        self.assertTrue(coverage["Coverage %"].isna().all())
        self.assertTrue(audit["Output Rows"].eq(0).all())

    def test_coverage_uses_distinct_parents_and_reports_repeated_drug_keys(self):
        self.tables["DEMO"] = pd.concat([self.tables["DEMO"], self.tables["DEMO"].iloc[:1]], ignore_index=True)
        coverage = assess_join_coverage(self.tables, "all_normalized").set_index("Relationship")
        self.assertEqual(coverage.loc["DEMO->OUTC", "Distinct Parent Keys"], 3)
        self.assertAlmostEqual(coverage.loc["DEMO->OUTC", "Coverage %"], 200 / 3)
        self.assertEqual(coverage.loc["DRUG->THER", "Distinct Parent Keys"], 3)
        self.assertEqual(coverage.loc["DRUG->THER", "Matched Parent Keys"], 1)
        self.assertEqual(coverage.loc["DEMO->DRUG", "Repeated Drug Keys"], 1)
        self.assertEqual(coverage.loc["DEMO->DRUG", "Extra Drug Rows"], 1)
        self.assertTrue(coverage["Stage"].eq("all_normalized").all())

    def test_coverage_assesses_missing_or_orphan_keys_without_matching_nulls(self):
        self.tables["DRUG"].loc[10, "drug_seq"] = pd.NA
        self.tables["THER"].loc[10, "dsg_drug_seq"] = pd.NA
        self.tables["THER"].loc[11, "dsg_drug_seq"] = "99"
        coverage = assess_join_coverage(self.tables, "all_normalized").set_index("Relationship")
        self.assertEqual(coverage.loc["DRUG->THER", "Missing Key Rows"], 1)
        self.assertEqual(coverage.loc["DRUG->THER", "Unmatched Child Rows"], 2)

    def test_ambiguous_case_mappings_are_assessed_before_cleaning(self):
        extra = self.tables["DEMO"].iloc[:1].copy()
        extra["caseid"] = "different"
        self.tables["DEMO"] = pd.concat([self.tables["DEMO"], extra])
        coverage = assess_join_coverage(self.tables, "all_normalized")
        self.assertTrue(coverage["Ambiguous DEMO Primaryids"].eq(1).all())

    def test_duplicate_or_missing_demo_keys_block_integration(self):
        original = self.tables["DEMO"].copy()
        for column in ["primaryid", "caseid"]:
            for value in [pd.NA, original[column].iloc[0]]:
                with self.subTest(column=column, value=value):
                    self.tables["DEMO"] = original.copy()
                    self.tables["DEMO"].loc[11, column] = value
                    with self.assertRaisesRegex(ValueError, f"DEMO: {column}"):
                        integrate_tables(self.tables)

    def test_case_conflicts_and_orphan_reports_block_integration(self):
        original = self.tables["OUTC"].copy()
        self.tables["OUTC"].loc[10, "caseid"] = "wrong"
        with self.assertRaisesRegex(ValueError, "conflicting caseid"):
            integrate_tables(self.tables)
        self.tables["OUTC"] = original
        self.tables["OUTC"].loc[10, "primaryid"] = "9991"
        with self.assertRaisesRegex(ValueError, "DEMO->OUTC: orphan"):
            integrate_tables(self.tables)

    def test_missing_keys_and_orphan_drug_sequences_block_integration(self):
        original = self.tables["THER"].copy()
        for column in ["primaryid", "caseid", "dsg_drug_seq"]:
            with self.subTest(column=column):
                self.tables["THER"] = original.copy()
                self.tables["THER"].loc[10, column] = pd.NA
                with self.assertRaisesRegex(ValueError, "THER: missing join keys"):
                    integrate_tables(self.tables)
        self.tables["THER"] = original
        self.tables["THER"].loc[10, "dsg_drug_seq"] = "1"
        with self.assertRaisesRegex(ValueError, "DRUG->THER: orphan"):
            integrate_tables(self.tables)

    def test_missing_source_schema_and_output_collisions_are_descriptive(self):
        for name in ["THER", "RPSR"]:
            with self.subTest(name=name):
                subset = {key: frame for key, frame in self.tables.items() if key != name}
                with self.assertRaisesRegex(ValueError, f"Missing source table: {name}"):
                    integrate_tables(subset)
        self.tables["DRUG"]["drug_row_id"] = 0
        with self.assertRaisesRegex(ValueError, "column collision: drug_row_id"):
            integrate_tables(self.tables)
        self.tables["DRUG"] = self.tables["DRUG"].drop(columns="drug_row_id")
        self.tables["DEMO"]["n_drugs"] = 0
        with self.assertRaisesRegex(ValueError, "column collision"):
            integrate_tables(self.tables)


if __name__ == "__main__":
    unittest.main()
