"""Cardinality and standardization checks for DRUG drugname and prod_ai."""

import unittest

import pandas as pd

from drug_standardization import (
    build_standardization_audit,
    count_unique_names,
    explode_active_ingredients,
    standardize_drugname,
)


class StandardizeDrugnameTests(unittest.TestCase):
    def test_collapses_case_and_whitespace(self):
        series = pd.Series(["Aspirin", "ASPIRIN", "  aspirin  ", "aspirin"], dtype="string")
        result = standardize_drugname(series)
        self.assertEqual(result.nunique(), 1)
        self.assertEqual(result.iloc[0], "ASPIRIN")

    def test_collapses_internal_whitespace(self):
        series = pd.Series(["TYLENOL   EXTRA", "TYLENOL EXTRA"], dtype="string")
        self.assertEqual(standardize_drugname(series).nunique(), 1)

    def test_trims_trailing_parenthetical_and_punctuation(self):
        series = pd.Series(["LIPITOR (ATORVASTATIN)", "LIPITOR.", "LIPITOR"], dtype="string")
        self.assertEqual(standardize_drugname(series).nunique(), 1)

    def test_salt_stripping_is_opt_in(self):
        series = pd.Series(["METOPROLOL SUCCINATE", "METOPROLOL"], dtype="string")
        self.assertEqual(standardize_drugname(series, strip_salts=False).nunique(), 2)
        self.assertEqual(standardize_drugname(series, strip_salts=True).nunique(), 1)

    def test_missing_values_stay_missing(self):
        series = pd.Series(["ASPIRIN", pd.NA, ""], dtype="string")
        result = standardize_drugname(series)
        self.assertTrue(result.isna().iloc[1])
        self.assertTrue(result.isna().iloc[2])


class ExplodeActiveIngredientsTests(unittest.TestCase):
    def test_splits_combination_on_backslash(self):
        series = pd.Series(["A ANTIGEN\\B ANTIGEN", "A ANTIGEN"], dtype="string")
        result = explode_active_ingredients(series)
        self.assertEqual(result, {"A ANTIGEN", "B ANTIGEN"})

    def test_forward_slash_is_not_a_separator(self):
        series = pd.Series(["VIRUS A/CALIFORNIA/7/2009 ANTIGEN"], dtype="string")
        result = explode_active_ingredients(series)
        self.assertEqual(result, {"VIRUS A/CALIFORNIA/7/2009 ANTIGEN"})

    def test_ignores_missing(self):
        series = pd.Series(["ASPIRIN", pd.NA], dtype="string")
        self.assertEqual(explode_active_ingredients(series), {"ASPIRIN"})


class CountUniqueNamesTests(unittest.TestCase):
    def test_counts_and_missingness(self):
        drug_df = pd.DataFrame({
            "drugname": pd.Series(["EMEND", "YONDELIS", "EMEND", pd.NA], dtype="string"),
            "prod_ai": pd.Series(["APREPITANT", "TRABECTEDIN\\B", "APREPITANT", pd.NA], dtype="string"),
        })
        result = count_unique_names(drug_df)
        self.assertEqual(result["rows"], 4)
        self.assertEqual(result["unique_drugname"], 2)
        self.assertEqual(result["unique_prod_ai"], 2)
        self.assertEqual(result["unique_active_ingredients"], 3)
        self.assertEqual(result["drugname_missing"], 1)
        self.assertEqual(result["prod_ai_missing"], 1)


class BuildAuditTests(unittest.TestCase):
    def test_audit_is_monotonic_and_balances(self):
        drug_df = pd.DataFrame({
            "drugname": pd.Series(
                ["Aspirin", "ASPIRIN", "aspirin ", "METOPROLOL SUCCINATE", "METOPROLOL"],
                dtype="string",
            ),
            "prod_ai": pd.Series(["X", "X", "X", "Y", "Y"], dtype="string"),
        })
        audit = build_standardization_audit(drug_df)
        counts = audit["Unique Names"].tolist()
        self.assertEqual(counts, sorted(counts, reverse=True))
        raw = counts[0]
        for row in audit.to_dict("records"):
            self.assertEqual(row["Reduction vs Raw"], raw - row["Unique Names"])


if __name__ == "__main__":
    unittest.main()
