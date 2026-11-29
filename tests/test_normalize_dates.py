"""Date conversion checks covering precision, invalid codes, and source safety."""

import unittest
import importlib
import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from pandas.testing import assert_frame_equal

import normalize_unknowns
import validate_values
from normalize_unknowns import normalize, normalize_dates


class NormalizeDatesTests(unittest.TestCase):
    def assert_audit_balances(self, audit):
        for row in audit.to_dict("records"):
            self.assertEqual(
                row["Total Rows"],
                row["Missing Before"] + row["Parsed Full Dates"]
                + row["Year Only"] + row["Year-Month Only"] + row["Invalid"],
            )
            self.assertEqual(
                row["Missing After"],
                row["Missing Before"] + row["Year Only"] + row["Year-Month Only"] + row["Invalid"],
            )

    def test_formats_partial_precision_and_invalid_values(self):
        values = [
            "20250303", 20240229, 20240101.0, " 20130716.000 ",
            "2025", "202511", "202503.0", "2025.0",
            "20250229", "202513", "0000", "20250303.5", "10101.0", "garbage",
            None, pd.NA, float("nan"), pd.NaT, "", "  ",
        ]
        source = pd.DataFrame({
            "primaryid": pd.Series([f"000{i:02d}" for i in range(len(values))], dtype="string"),
            "caseversion": pd.Series([1] * len(values), dtype="Int64"),
            "event_dt": pd.Series(values, dtype="object"),
        })
        before = source.copy(deep=True)
        parsed, audit = normalize_dates(source, "demo")
        self.assertEqual(str(parsed["event_dt"].dtype), "datetime64[us]")
        self.assertEqual(parsed["event_dt"].iloc[:4].dt.strftime("%Y-%m-%d").tolist(), [
            "2025-03-03", "2024-02-29", "2024-01-01", "2013-07-16",
        ])
        self.assertTrue(parsed["event_dt"].iloc[4:].isna().all())
        row = audit.iloc[0]
        self.assertEqual(row["Table"], "DEMO")
        self.assertEqual(row["Missing Before"], 6)
        self.assertEqual(row["Parsed Full Dates"], 4)
        self.assertEqual(row["Year Only"], 2)
        self.assertEqual(row["Year-Month Only"], 2)
        self.assertEqual(row["Invalid"], 6)
        self.assertEqual(row["Missing After"], 16)
        self.assert_audit_balances(audit)
        assert_frame_equal(source, before)
        assert_frame_equal(parsed[["primaryid", "caseversion"]], source[["primaryid", "caseversion"]])

    def test_partial_202511_never_becomes_january_first(self):
        source = pd.DataFrame({"start_dt": ["202511", "2025"]})
        parsed, audit = normalize_dates(source, "THER")
        self.assertTrue(parsed["start_dt"].isna().all())
        self.assertEqual(audit["Year-Month Only"].tolist(), [1])
        self.assertEqual(audit["Year Only"].tolist(), [1])
        self.assertEqual(audit["Invalid"].tolist(), [0])
        self.assert_audit_balances(audit)

    def test_zero_year_is_invalid_at_every_precision(self):
        source = pd.DataFrame({"event_dt": ["0000", "000001", "00000101"]})
        parsed, audit = normalize_dates(source, "DEMO")
        self.assertTrue(parsed["event_dt"].isna().all())
        self.assertEqual(audit["Invalid"].tolist(), [3])
        self.assertEqual(audit["Year Only"].tolist(), [0])
        self.assertEqual(audit["Year-Month Only"].tolist(), [0])
        self.assert_audit_balances(audit)

    def test_repeated_date_codes_count_rows_instead_of_unique_values(self):
        source = pd.DataFrame({"event_dt": (
            ["20250303"] * 5 + ["20250303.0"] * 2 + ["2025"] * 3
            + [" 2025.0 "] * 2 + ["202511"] * 4 + ["20250230"] * 3
            + [None] * 2 + [" "] * 3
        )})
        parsed, audit = normalize_dates(source, "DEMO")
        row = audit.iloc[0]
        self.assertEqual(len(parsed), 24)
        self.assertEqual(row["Missing Before"], 5)
        self.assertEqual(row["Parsed Full Dates"], 7)
        self.assertEqual(row["Year Only"], 5)
        self.assertEqual(row["Year-Month Only"], 4)
        self.assertEqual(row["Invalid"], 3)
        self.assertEqual(row["Missing After"], 17)
        self.assert_audit_balances(audit)

    def test_configured_columns_only(self):
        columns_by_table = {
            "DEMO": ["event_dt", "mfr_dt", "init_fda_dt", "fda_dt", "rept_dt"],
            "DRUG": ["exp_dt"],
            "THER": ["start_dt", "end_dt"],
        }
        for table, columns in columns_by_table.items():
            with self.subTest(table=table):
                source = pd.DataFrame({
                    "primaryid": pd.Series(["20250303", "00001"], dtype="string"),
                    "date_like": pd.Series(["20250303", "2025"], dtype="string"),
                    **{column: ["20250303", None] for column in columns},
                })
                parsed, audit = normalize_dates(source, table)
                self.assertEqual(audit["Column"].tolist(), columns)
                self.assertEqual(list(parsed.columns), list(source.columns))
                assert_frame_equal(parsed[["primaryid", "date_like"]], source[["primaryid", "date_like"]])
                for column in columns:
                    self.assertEqual(str(parsed[column].dtype), "datetime64[us]")
                    self.assertEqual(parsed.loc[0, column], pd.Timestamp("2025-03-03"))
                    self.assertTrue(pd.isna(parsed.loc[1, column]))
                self.assert_audit_balances(audit)

    def test_no_date_columns_return_independent_unchanged_copy(self):
        for table in ["REAC", "OUTC", "INDI", "RPSR", "DEMO"]:
            with self.subTest(table=table):
                source = pd.DataFrame({"primaryid": pd.Series(["00001"], dtype="string")})
                parsed, audit = normalize_dates(source, table)
                assert_frame_equal(parsed, source)
                self.assertTrue(audit.empty)
                self.assertIn("Year-Month Only", audit.columns)
                parsed.loc[0, "primaryid"] = "changed"
                self.assertEqual(source.loc[0, "primaryid"], "00001")

    def test_empty_and_all_missing_columns_remain_datetime(self):
        for values in [[], [None, pd.NA, pd.NaT]]:
            with self.subTest(rows=len(values)):
                source = pd.DataFrame({"event_dt": pd.Series(values, dtype="object")})
                parsed, audit = normalize_dates(source, "DEMO")
                self.assertEqual(str(parsed["event_dt"].dtype), "datetime64[us]")
                self.assertTrue(parsed["event_dt"].isna().all())
                self.assertEqual(audit["Missing Before"].tolist(), [len(values)])
                self.assertEqual(audit["Invalid"].tolist(), [0])
                self.assert_audit_balances(audit)

    def test_index_and_row_order_are_preserved_with_duplicate_indices(self):
        source = pd.DataFrame({"event_dt": ["20250304", "20250303", "2025"]}, index=[7, 7, 2])
        parsed, audit = normalize_dates(source, "DEMO")
        self.assertTrue(parsed.index.equals(source.index))
        self.assertEqual(parsed["event_dt"].iloc[0] - parsed["event_dt"].iloc[1], pd.Timedelta(days=1))
        self.assertTrue(pd.isna(parsed["event_dt"].iloc[2]))
        self.assert_audit_balances(audit)

    def test_existing_datetimes_and_repeated_calls(self):
        source = pd.DataFrame({
            "event_dt": pd.to_datetime(["2025-03-03 13:45:00", None]).astype("datetime64[ns]"),
        })
        before = source.copy(deep=True)
        parsed, first_audit = normalize_dates(source, "DEMO")
        repeated, second_audit = normalize_dates(parsed, "DEMO")
        assert_frame_equal(source, before)
        assert_frame_equal(parsed, repeated)
        self.assertEqual(parsed.loc[0, "event_dt"], pd.Timestamp("2025-03-03"))
        self.assertEqual(str(parsed["event_dt"].dtype), "datetime64[us]")
        self.assert_audit_balances(first_audit)
        self.assert_audit_balances(second_audit)

    def test_calendar_validation_is_separate_from_plausibility(self):
        source = pd.DataFrame({"event_dt": ["15000101", "25000101", "20250430", "20250431"]})
        parsed, audit = normalize_dates(source, "DEMO")
        self.assertEqual(parsed["event_dt"].iloc[:3].dt.year.tolist(), [1500, 2500, 2025])
        self.assertTrue(pd.isna(parsed["event_dt"].iloc[3]))
        self.assertEqual(audit["Invalid"].tolist(), [1])
        self.assert_audit_balances(audit)

    def test_notebook_refreshes_modules_already_cached_by_a_running_kernel(self):
        notebook = json.loads((Path(__file__).parent.parent / "setup.ipynb").read_text(encoding="utf-8"))
        source = next(
            "".join(cell["source"]) for cell in notebook["cells"]
            if cell["cell_type"] == "code"
            and "assessment_date_metadata, date_assessment = prepare_date_metadata(" in "".join(cell["source"])
        )
        tables = {"DEMO": pd.DataFrame({"primaryid": ["0011"], "event_dt": ["2025"]})}
        before = tables["DEMO"].copy(deep=True)
        namespace = {"unknowns_normalized": tables}
        try:
            del normalize_unknowns.prepare_date_metadata
            del validate_values.assess_invalid_values
            with self.assertRaises(ImportError):
                exec("from normalize_unknowns import prepare_date_metadata", {})
            with patch("pathlib.Path.mkdir"), patch("pandas.DataFrame.to_csv"), patch("IPython.display.display"):
                exec(compile(source, "setup.ipynb invalid-value cell", "exec"), namespace)
            self.assertTrue(callable(namespace["prepare_date_metadata"]))
            self.assertTrue(callable(namespace["assess_invalid_values"]))
            self.assertEqual(namespace["assessment_date_metadata"]["DEMO"]["event_dt"]["Status"].tolist(), ["year"])
            assert_frame_equal(tables["DEMO"], before)
        finally:
            importlib.reload(normalize_unknowns)
            importlib.reload(validate_values)

    def test_unknown_normalization_stays_string_based(self):
        source = pd.DataFrame({
            "sex": ["UNK", "f", "NS"],
            "dechal": ["D", "U", "Y"],
            "event_dt": ["20250303.0", "", "2025"],
        })
        before = source.copy(deep=True)
        normalized = normalize(source)
        self.assertTrue(normalized["sex"].isna().iloc[[0, 2]].all())
        self.assertEqual(normalized.loc[0, "dechal"], "D")
        self.assertTrue(pd.isna(normalized.loc[1, "dechal"]))
        self.assertEqual(normalized.loc[0, "event_dt"], "20250303.0")
        self.assertTrue(all(isinstance(dtype, pd.StringDtype) for dtype in normalized.dtypes))
        assert_frame_equal(source, before)
        parsed, audit = normalize_dates(normalized, "DEMO")
        self.assertEqual(parsed.loc[0, "event_dt"], pd.Timestamp("2025-03-03"))
        self.assert_audit_balances(audit)

    def test_expanded_unknown_codes_clear_whole_values_only(self):
        source = pd.DataFrame({
            "lot_num": ["Asked But Unknown", "ASKU", "Not Available", "AB123", "unknown"],
            "dose_vbm": ["UNK", "2.5 mg, unknown", "UNK UNK, unknown", "300 milligram", "Unknown"],
            "dose_form": ["Unknown", "NOT SPECIFIED", "TABLET", "ASKU", "Unk"],
            "mfr_sndr": ["UNKNOWN", "PFIZER", pd.NA, "Unknown", "NOVARTIS"],
            "occr_country": ["NI", "US", "NI", "JP", "ni"],
            "pt": ["Product use issue", "Headache", "Nausea", "Product use issue", "Rash"],
            "indi_pt": [
                "Product used for unknown indication",
                "Peripheral T-cell lymphoma unspecified",
                "Malignant neoplasm of unknown primary site",
                "PRODUCT USED FOR UNKNOWN INDICATION",
                "Ill-defined disorder",
            ],
        })
        before = source.copy(deep=True)
        normalized = normalize(source)

        def observed(series):
            return {i: v for i, v in series.items() if not pd.isna(v)}

        self.assertEqual(observed(normalized["lot_num"]), {3: "AB123"})
        self.assertEqual(
            observed(normalized["dose_vbm"]),
            {1: "2.5 mg, unknown", 2: "UNK UNK, unknown", 3: "300 milligram"},
        )
        self.assertEqual(observed(normalized["dose_form"]), {2: "TABLET"})
        self.assertEqual(observed(normalized["mfr_sndr"]), {1: "PFIZER", 4: "NOVARTIS"})
        self.assertEqual(observed(normalized["occr_country"]), {0: "NI", 1: "US", 2: "NI", 3: "JP", 4: "ni"})
        self.assertEqual(
            normalized["pt"].tolist(),
            ["Product use issue", "Headache", "Nausea", "Product use issue", "Rash"],
        )
        self.assertEqual(
            observed(normalized["indi_pt"]),
            {
                1: "Peripheral T-cell lymphoma unspecified",
                2: "Malignant neoplasm of unknown primary site",
                4: "Ill-defined disorder",
            },
        )
        assert_frame_equal(source, before)

    def test_country_codes_preserve_nicaragua_and_namibia(self):
        source = pd.DataFrame({
            "reporter_country": ["NI", "NA", " ni ", "", "N/A", pd.NA],
            "occr_country": ["NI", "NA", " ni ", "", "N/A", pd.NA],
        })
        result = normalize(source)
        for column in source.columns:
            self.assertEqual(result[column].iloc[:3].tolist(), ["NI", "NA", "ni"])
            self.assertTrue(result[column].iloc[3:].isna().all())


if __name__ == "__main__":
    unittest.main()
