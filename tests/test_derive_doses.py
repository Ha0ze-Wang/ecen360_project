"""Verify literal dose extraction, review decisions, and analysis-only exports."""

from pathlib import Path
import tempfile
import unittest

import pandas as pd
from pandas.testing import assert_frame_equal

from derive_doses import (
    DOSE_DERIVED_COLUMNS, derive_doses, dose_rule_catalog, validate_dose_derivation,
)
from export_tables import export_tables
from import_cleaned import load_cleaned_tables
from import_views import load_view_tables
from tests import test_import_views, test_validate_integration
from validate_integration import assert_integration_valid, validate_integration


def _view(records):
    """Build repeated drug keys with distinct run-local row identifiers."""
    frame = pd.DataFrame(records, columns=["dose_vbm", "dose_amt", "dose_unit"]).astype("string")
    frame["primaryid"] = "000101"
    frame["caseid"] = "00010"
    frame["drug_seq"] = "01"
    frame["drug_row_id"] = range(len(frame))
    frame["indication_terms"] = [("NA",)] * len(frame)
    return frame


class DeriveDosesTests(unittest.TestCase):
    def test_explicit_quantities_aliases_and_basis(self):
        records = [
            (" 10.00 mG ", "10", "MG", "unspecified"),
            (".125 µg, twice daily", "0.125", "UG", "per_administration"),
            ("2 micrograms, UNK", "2", "UG", "unspecified"),
            ("1 dosage form", "1", "DF", "unspecified"),
            ("2 dosage forms, QD", "2", "DF", "per_administration"),
            ("5 millilitres", "5", "ML", "unspecified"),
            ("8 mg/kg, Q3W", "8", "MG/KG", "per_administration"),
            ("90 mg/m^2, unknown freq.", "90", "MG/M**2", "unspecified"),
            ("1.000000000000000000000000000001 mg", "1.000000000000000000000000000001", "MG", "unspecified"),
        ]
        source = _view([(text, pd.NA, pd.NA) for text, *_ in records])
        result, summary, findings = derive_doses(source)
        for row, (_, amount, unit, basis) in zip(result.itertuples(), records):
            with self.subTest(text=row.dose_vbm):
                self.assertEqual(row.dose_amt_from_vbm, amount)
                self.assertEqual(row.dose_unit_from_vbm, unit)
                self.assertEqual(row.dose_basis_from_vbm, basis)
                self.assertEqual(row.dose_parse_status, "parsed_both_missing")
        self.assertEqual(summary["Rows"].sum(), len(records))
        self.assertTrue(findings.empty)
        self.assertTrue(validate_dose_derivation(source, result)["Status"].eq("PASS").all())

    def test_ambiguous_strengths_ranges_and_multiple_doses_are_rejected(self):
        descriptions = [
            "100 mg/ml", "25-100 mg", "25–100 mg", "1/2 mg", "1,000 mg", "1e3 mg",
            "Strength: 8/90 mg, unknown dose", "2 tablets of 500 mg",
            "10 mg then 20 mg", "10 mg, BID, then QD", "10 mg, dose changed",
            "[NIRMATRELVIR 300 mg]/[RITONAVIR 100 mg]; 2x/day", "0 mg", "-5 mg",
            "UNK, qd", "5 units", "5 mg/kg/day", "5 mg; oral", "NA",
        ]
        source = _view([(text, pd.NA, pd.NA) for text in descriptions])
        result, summary, _ = derive_doses(source)
        self.assertTrue(result["dose_parse_status"].eq("unsupported_or_ambiguous").all())
        self.assertTrue(result[[c for c in DOSE_DERIVED_COLUMNS if c != "dose_parse_status"]].isna().all().all())
        self.assertEqual(summary["Rows"].sum(), len(descriptions))

    def test_unknown_rules_and_empty_inputs(self):
        source = _view([(text, pd.NA, pd.NA) for text in [pd.NA, "", " UNKNOWN ", "uNk", "N/A", ".", "-"]])
        result, summary, findings = derive_doses(source)
        self.assertTrue(result["dose_parse_status"].eq("missing_verbatim").all())
        self.assertEqual(summary["Rows"].sum(), len(source))
        self.assertTrue(findings.empty)
        empty, summary, findings = derive_doses(source.iloc[:0])
        self.assertEqual(list(empty.columns), list(source.columns) + list(DOSE_DERIVED_COLUMNS))
        self.assertTrue(summary.empty)
        self.assertTrue(findings.empty)
        self.assertTrue(validate_dose_derivation(source.iloc[:0], empty)["Status"].eq("PASS").all())

    def test_structured_comparison_does_not_force_daily_totals(self):
        source = _view([
            ("400 milligram, bid", "800.0", "MG"),
            ("1000 mg", "1.0", "GM"),
            ("1 DF, QD", "5", "MG"),
            ("5 mg, qd", "5.0", "milligrams"),
            ("1000 mcg/kg", "1", "MG/KG"),
            ("1 ml", "1", "MG"),
            ("1 mg", "NaN", "MG"),
        ])
        result, _, findings = derive_doses(source)
        self.assertEqual(result["dose_parse_status"].tolist(), [
            "review_structured_difference", "consistent_with_structured",
            "review_structured_difference", "consistent_with_structured",
            "consistent_with_structured", "review_structured_difference",
            "review_structured_difference",
        ])
        self.assertEqual(result.loc[0, "dose_amt"], "800.0")
        self.assertEqual(result.loc[0, "dose_amt_from_vbm"], "400")
        self.assertEqual(result.loc[2, "dose_unit_from_vbm"], "DF")
        self.assertEqual(set(findings["drug_row_id"]), {0, 2, 5, 6})

    def test_partial_structured_pairs_match_only_observed_fields(self):
        source = _view([
            ("10 mg", "10.0", pd.NA), ("10 mg", pd.NA, "MG"),
            ("10 mg", "20", pd.NA), ("10 mg", pd.NA, "GM"),
            ("10 mg", ".", "-"), ("10 mg", "UNK", "MG"),
        ])
        result, summary, findings = derive_doses(source)
        self.assertEqual(result["dose_parse_status"].tolist(), [
            "parsed_partial_structured", "parsed_partial_structured",
            "review_structured_difference", "review_structured_difference",
            "parsed_both_missing", "review_structured_difference",
        ])
        self.assertEqual(summary["Missing Both Source Fields"].sum(), 1)
        self.assertEqual(len(findings), 5)
        assert_frame_equal(source, result[source.columns])

    def test_source_values_types_duplicate_indices_and_reruns_survive(self):
        source = _view([("10 mg", pd.NA, pd.NA), ("1 DF", pd.NA, pd.NA), (pd.NA, "5", "MG")])
        source.index = pd.Index([9, 9, 3])
        original = source.copy(deep=True)
        result, summary, findings = derive_doses(source)
        assert_frame_equal(source, original)
        assert_frame_equal(source, result[source.columns])
        repeated, repeated_summary, repeated_findings = derive_doses(result)
        assert_frame_equal(result, repeated)
        assert_frame_equal(summary, repeated_summary)
        assert_frame_equal(findings, repeated_findings)
        self.assertTrue(all(str(result[c].dtype) == "string" for c in DOSE_DERIVED_COLUMNS))
        self.assertEqual(result["drug_seq"].tolist(), ["01"] * 3)

    def test_invalid_schema_or_row_identifiers_raise(self):
        source = _view([("1 mg", pd.NA, pd.NA), ("2 mg", pd.NA, pd.NA)])
        with self.assertRaisesRegex(ValueError, "missing required columns"):
            derive_doses(source.drop(columns="dose_vbm"))
        source["drug_row_id"] = [0, 0]
        with self.assertRaisesRegex(ValueError, "non-missing and unique"):
            derive_doses(source)
        source["drug_row_id"] = [0, None]
        with self.assertRaisesRegex(ValueError, "non-missing and unique"):
            derive_doses(source)

    def test_preservation_audit_detects_value_changes_without_null_changes(self):
        source = _view([("1 mg", pd.NA, pd.NA)])
        result, _, _ = derive_doses(source)
        result.loc[0, "caseid"] = "changed"
        audit = validate_dose_derivation(source, result)
        self.assertEqual(audit.loc[audit["Check"].eq("Every pre-existing analysis column identical"), "Status"].item(), "FAIL")
        with self.assertRaisesRegex(ValueError, "Integration validation failed"):
            assert_integration_valid(audit)

    def test_catalog_contains_every_emitted_rule_and_unit(self):
        catalog = dose_rule_catalog()
        self.assertEqual(set(catalog.loc[catalog["Kind"].eq("rule"), "Code"]), {"scalar_unit_v1", "scalar_unit_frequency_v1"})
        self.assertIn("DF", set(catalog.loc[catalog["Kind"].eq("unit"), "Code"]))

    def test_preservation_audit_rejects_tampered_derivation_fields(self):
        source = _view([("1 mg", pd.NA, pd.NA)])
        result, _, _ = derive_doses(source)
        for column, value in [
            ("dose_amt_from_vbm", "-1"), ("dose_amt_from_vbm", "1E+1"),
            ("dose_unit_from_vbm", "UNKNOWN"), ("dose_parse_status", "verified"),
            ("dose_parse_rule", pd.NA), ("dose_basis_from_vbm", "daily_total"),
        ]:
            with self.subTest(column=column, value=value):
                changed = result.copy()
                changed.loc[0, column] = value
                self.assertTrue(validate_dose_derivation(source, changed)["Status"].eq("FAIL").any())

    def test_enriched_analysis_passes_integration_validation(self):
        fixture = test_validate_integration.ValidateIntegrationTests()
        fixture.setUp()
        for frame in [fixture.tables["DRUG"], fixture.integrated["DRUG_THER_INDI"]]:
            frame["dose_vbm"] = pd.array(["1 mg", "2 mg", "1 DF", "unknown"], dtype="string")
            frame["dose_unit"] = pd.array(["MG", "MG", pd.NA, pd.NA], dtype="string")
        fixture.integrated["DRUG_THER_INDI"], _, _ = derive_doses(fixture.integrated["DRUG_THER_INDI"])
        assert_integration_valid(validate_integration(fixture.tables, fixture.integrated, fixture.audit))

    def test_export_import_adds_fields_only_to_analysis_view(self):
        cleaned, views = test_import_views._fixture_tables()
        for frame in [cleaned["DRUG"], views["DRUG_THER_INDI"]]:
            frame["dose_vbm"] = pd.array(["10 mg", "400 mg, BID", "unk"], dtype="string")
            frame["dose_amt"] = pd.array([pd.NA, "800.0", pd.NA], dtype="string")
            frame["dose_unit"] = pd.array([pd.NA, "MG", pd.NA], dtype="string")
        original = cleaned["DRUG"].copy(deep=True)
        views["DRUG_THER_INDI"], _, _ = derive_doses(views["DRUG_THER_INDI"])
        with tempfile.TemporaryDirectory(prefix=".test_doses_", dir=Path(__file__).parent) as directory:
            export_tables(views, cleaned, directory)
            loaded = load_view_tables(Path(directory) / "views", table_names=("DRUG_THER_INDI",))["DRUG_THER_INDI"]
            source = load_cleaned_tables(Path(directory) / "cleaned", table_names=("DRUG",))["DRUG"]
        assert_frame_equal(loaded[list(DOSE_DERIVED_COLUMNS)], views["DRUG_THER_INDI"][list(DOSE_DERIVED_COLUMNS)])
        assert_frame_equal(source, original)
        self.assertTrue(set(DOSE_DERIVED_COLUMNS).isdisjoint(source.columns))
        self.assertEqual(loaded.loc[0, "drug_seq"], "01")


if __name__ == "__main__":
    unittest.main()
