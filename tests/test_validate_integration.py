"""Verify integrated-vs-source reconciliation checks and failure detection."""

from contextlib import redirect_stdout
import importlib
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd
from pandas.testing import assert_frame_equal

from derive_doses import DOSE_DERIVED_COLUMNS, derive_doses, validate_dose_derivation
from integrate_tables import integrate_tables
import validate_integration as integration_validator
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

    def test_final_notebook_cell_refreshes_stale_validator_and_rejects_unknown_columns(self):
        notebook = json.loads(
            (Path(__file__).resolve().parents[1] / "setup.ipynb").read_text(encoding="utf-8")
        )
        heading = next(
            i for i, cell in enumerate(notebook["cells"])
            if cell["cell_type"] == "markdown"
            and "".join(cell["source"]).strip().startswith("## Final Validation")
        )
        source = "".join(next(
            cell["source"] for cell in notebook["cells"][heading + 1:]
            if cell["cell_type"] == "code"
        ))
        for frame in (self.tables["DRUG"], self.integrated["DRUG_THER_INDI"]):
            frame["dose_vbm"] = pd.array(["1 mg", "2 mg", "1 DF", "unknown"], dtype="string")
            frame["dose_unit"] = pd.array(["MG", "MG", pd.NA, pd.NA], dtype="string")
        before = self.integrated["DRUG_THER_INDI"]
        enriched, _, _ = derive_doses(before)
        self.integrated["DRUG_THER_INDI"] = enriched
        dose_audit = validate_dose_derivation(before, enriched)
        originals = {name: frame.copy(deep=True) for name, frame in self.tables.items()}
        for unknown in (False, True):
            with self.subTest(unknown_column=unknown):
                self.integrated["DRUG_THER_INDI"] = enriched.copy(deep=True)
                if unknown:
                    self.integrated["DRUG_THER_INDI"]["unexpected_column"] = "test"
                view_before = self.integrated["DRUG_THER_INDI"].copy(deep=True)
                integration_validator.DERIVED_COLUMNS["DRUG_THER_INDI"] = [
                    column for column in integration_validator.DERIVED_COLUMNS["DRUG_THER_INDI"]
                    if column not in DOSE_DERIVED_COLUMNS
                ]
                stale = integration_validator.validate_integration(self.tables, self.integrated)
                self.assertTrue(stale["Status"].eq("FAIL").any())
                try:
                    with tempfile.TemporaryDirectory(prefix=".test_validation_", dir=Path(__file__).parent) as directory:
                        namespace = {
                            "pd": pd, "analysis_tables": self.tables,
                            "integrated_tables": self.integrated, "integration_joins": self.audit,
                            "dose_derivation_validation": dose_audit,
                            "audit_dir": Path(directory), "display": lambda value: None,
                        }
                        with redirect_stdout(StringIO()):
                            if unknown:
                                with self.assertRaisesRegex(ValueError, "unexpected_column"):
                                    exec(compile(source, "setup.ipynb Final Validation", "exec"), namespace)
                            else:
                                exec(compile(source, "setup.ipynb Final Validation", "exec"), namespace)
                        saved = pd.read_csv(Path(directory) / "integration_validation.csv")
                        if unknown:
                            failures = saved.loc[saved["Status"].eq("FAIL")]
                            self.assertEqual(len(failures), 1)
                            self.assertIn("unexpected_column", failures.iloc[0]["Observed"])
                        else:
                            self.assertTrue(saved["Status"].eq("PASS").all())
                            self.assertIn("Dose Derivation", set(saved["Category"]))
                finally:
                    importlib.reload(integration_validator)
                assert_frame_equal(self.integrated["DRUG_THER_INDI"], view_before)
                for name, original in originals.items():
                    assert_frame_equal(self.tables[name], original)

    def test_failure_diagnostics_bound_large_expected_and_observed_values(self):
        audit = pd.DataFrame([{
            "Category": "Keys", "Check": "Identifier equality", "Target Table": "DRUG_THER_INDI",
            "Expected": list(range(10000)), "Observed": list(range(9999)), "Status": "FAIL",
        }])
        with self.assertRaises(ValueError) as raised:
            assert_integration_valid(audit)
        message = str(raised.exception)
        self.assertIn("Expected", message)
        self.assertIn("Observed", message)
        self.assertIn("Identifier equality", message)
        self.assertLess(len(message), 1000)
        self.assertEqual(len(audit.iloc[0]["Expected"]), 10000)


if __name__ == "__main__":
    unittest.main()
