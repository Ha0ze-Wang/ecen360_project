"""Verify integrated-vs-source reconciliation checks and failure detection."""

import unittest

import pandas as pd

from integrate_tables import integrate_tables
from validate_integration import assert_integration_valid, validate_integration


class ValidateIntegrationTests(unittest.TestCase):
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
        for table, column in [("DEMO", "fda_dt"), ("THER", "start_dt"), ("THER", "end_dt")]:
            self.tables[table][column] = pd.to_datetime(self.tables[table][column], format="%Y%m%d").astype("datetime64[us]")
        for frame in self.tables.values():
            frame.index = pd.Index(range(10, 10 + len(frame)))
        self.integrated, self.audit, _ = integrate_tables(self.tables)

    def test_valid_integration_passes_every_check(self):
        audit = validate_integration(self.tables, self.integrated, self.audit)
        self.assertTrue(audit["Status"].eq("PASS").all())
        self.assertTrue({
            "Columns", "Rows", "Aggregates", "Keys",
            "Distinct Values", "Null Counts", "Joins",
        }.issubset(set(audit["Category"])))
        assert_integration_valid(audit)

    def test_aggregate_sums_reconcile_with_source_totals(self):
        audit = validate_integration(self.tables, self.integrated)
        drug = audit.loc[
            (audit["Check"] == "n_drug_rows sum ties to source"),
            ["Expected", "Observed"],
        ].iloc[0]
        self.assertEqual(drug["Expected"], len(self.tables["DRUG"]))
        self.assertEqual(drug["Observed"], len(self.tables["DRUG"]))
        outcomes = audit.loc[
            audit["Check"] == "n_outcome_rows sum ties to source",
            ["Expected", "Observed"],
        ].iloc[0]
        self.assertEqual(outcomes["Expected"], len(self.tables["OUTC"]))
        self.assertEqual(outcomes["Observed"], len(self.tables["OUTC"]))

    def test_dropped_source_column_is_reported(self):
        self.integrated["DEMO_OUTC"] = self.integrated["DEMO_OUTC"].drop(columns="sex")
        audit = validate_integration(self.tables, self.integrated)
        row = audit.loc[
            (audit["Check"] == "Original headers preserved")
            & (audit["Target Table"] == "DEMO_OUTC")
        ].iloc[0]
        self.assertEqual(row["Status"], "FAIL")
        with self.assertRaisesRegex(ValueError, "Integration validation failed"):
            assert_integration_valid(audit)

    def test_duplicated_report_key_is_reported(self):
        view = self.integrated["REPORT_ANALYSIS"]
        self.integrated["REPORT_ANALYSIS"] = pd.concat([view, view.iloc[:1]], ignore_index=True)
        audit = validate_integration(self.tables, self.integrated)
        unique = audit.loc[
            (audit["Check"] == "primaryid unique")
            & (audit["Target Table"] == "REPORT_ANALYSIS")
        ].iloc[0]
        self.assertEqual(unique["Status"], "FAIL")
        rows = audit.loc[
            (audit["Check"] == "Report rows conserved")
            & (audit["Target Table"] == "REPORT_ANALYSIS")
        ].iloc[0]
        self.assertEqual(rows["Status"], "FAIL")

    def test_tampered_count_breaks_aggregate_and_distinct_checks(self):
        report = self.integrated["REPORT_ANALYSIS"].copy()
        report.loc[report["primaryid"].eq("0011"), "n_reactions"] = 99
        report.loc[report["primaryid"].eq("0011"), "n_reaction_rows"] = 99
        self.integrated["REPORT_ANALYSIS"] = report
        audit = validate_integration(self.tables, self.integrated)
        aggregate = audit.loc[
            audit["Check"] == "n_reaction_rows sum ties to source"
        ].iloc[0]
        distinct = audit.loc[
            audit["Check"] == "n_reactions matches source nunique"
        ].iloc[0]
        self.assertEqual(aggregate["Status"], "FAIL")
        self.assertEqual(distinct["Status"], "FAIL")

    def test_altered_passthrough_table_is_reported(self):
        self.integrated["REAC"] = self.integrated["REAC"].iloc[:1]
        audit = validate_integration(self.tables, self.integrated)
        row = audit.loc[
            (audit["Check"] == "Pass-through table identical")
            & (audit["Target Table"] == "REAC")
        ].iloc[0]
        self.assertEqual(row["Status"], "FAIL")

    def test_missing_inputs_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Missing source table: RPSR"):
            validate_integration(
                {k: v for k, v in self.tables.items() if k != "RPSR"}, self.integrated,
            )
        with self.assertRaisesRegex(ValueError, "Missing integrated view: REAC"):
            validate_integration(
                self.tables, {k: v for k, v in self.integrated.items() if k != "REAC"},
            )


if __name__ == "__main__":
    unittest.main()
