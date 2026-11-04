"""Verify prediction feature semantics, reconciliation, and serialized types."""

from pathlib import Path
import tempfile
import unittest

import pandas as pd
from pandas.testing import assert_frame_equal

from tests import test_integrate_tables as fixtures
from export_tables import export_tables
from import_views import load_view_tables
from integrate_tables import integrate_tables
from validate_integration import FEATURE_COLUMNS, assert_integration_valid, validate_integration


class PredictionFeatureTests(unittest.TestCase):
    def setUp(self):
        fixture = fixtures.IntegrationTests()
        fixture.setUp()
        self.tables = fixture.tables

    def test_target_distinguishes_recorded_negative_from_unknown(self):
        for codes, expected in [
            (["DE"], 1), (["HO"], 1), (["DE", "HO", "DE"], 1),
            (["LT", "DS", "OT"], 0), (["INVALID"], None), ([pd.NA], None), ([], None),
        ]:
            with self.subTest(codes=codes):
                self.tables["OUTC"] = pd.DataFrame(
                    [("0021", "002", code) for code in codes],
                    columns=["primaryid", "caseid", "outc_cod"],
                ).astype("string")
                views, audit, _ = integrate_tables(self.tables)
                assert_integration_valid(validate_integration(self.tables, views, audit))
                for name in ["DEMO_OUTC", "REPORT_ANALYSIS"]:
                    frame = views[name].set_index("primaryid")
                    actual = frame.loc["0021", "target_DE_HO"]
                    if expected is None:
                        self.assertTrue(pd.isna(actual))
                    else:
                        self.assertEqual(actual, expected)
                    self.assertTrue(pd.isna(frame.loc["0031", "target_DE_HO"]))
                    self.assertEqual(str(frame["target_DE_HO"].dtype), "Int64")

    def test_age_conversions_preserve_review_values_and_inputs(self):
        for number, unit, expected in [
            ("2", "DEC", 20), ("121", "YR", 121), ("18", "mon", 1.5),
            ("52", "WK", 364 / 365.25), ("365.25", "DY", 1),
            ("8766", "HR", 1), ("0", "YR", 0),
            (pd.NA, "YR", None), ("12", pd.NA, None),
            ("12", "BAD", None), ("bad", "YR", None),
        ]:
            with self.subTest(number=number, unit=unit):
                self.tables["DEMO"].loc[10, ["age", "age_cod"]] = [number, unit]
                originals = {name: frame.copy(deep=True) for name, frame in self.tables.items()}
                views, _, _ = integrate_tables(self.tables)
                for name in ["DEMO_OUTC", "REPORT_ANALYSIS"]:
                    value = views[name].set_index("primaryid").loc["0021", "age_years"]
                    if expected is None:
                        self.assertTrue(pd.isna(value))
                    else:
                        self.assertAlmostEqual(value, expected)
                    self.assertEqual(str(views[name]["age_years"].dtype), "Float64")
                for name in originals:
                    assert_frame_equal(self.tables[name], originals[name])

    def test_routes_reconcile_rows_distinct_values_and_missingness(self):
        views, audit, _ = integrate_tables(self.tables)
        frame = views["REPORT_ANALYSIS"].set_index("primaryid")
        self.assertEqual(frame.loc["0011", "route_codes"], ("IV", "ORAL"))
        self.assertEqual(frame.loc["0011", "n_route_rows"], 3)
        self.assertEqual(frame.loc["0011", "n_route_codes"], 2)
        for pid, rows in [("0021", 1), ("0031", 0)]:
            self.assertEqual(frame.loc[pid, "n_route_rows"], rows)
            self.assertEqual(frame.loc[pid, "n_route_codes"], 0)
            self.assertIs(frame.loc[pid, "route_codes"], pd.NA)
        self.assertTrue(frame["n_route_rows"].eq(frame["n_drug_rows"]).all())
        self.assertEqual(audit["Right Table"].tolist().count("DRUG_ROUTE_SUMMARY"), 1)
        self.assertEqual(len(audit), 9)
        assert_integration_valid(validate_integration(self.tables, views, audit))

    def test_missing_schema_and_existing_age_feature_raise(self):
        for table, column in [("DEMO", "age"), ("DEMO", "age_cod"), ("DRUG", "route")]:
            with self.subTest(table=table, column=column):
                tables = {name: frame.copy() for name, frame in self.tables.items()}
                tables[table] = tables[table].drop(columns=column)
                with self.assertRaisesRegex(ValueError, "missing required columns"):
                    integrate_tables(tables)
        self.tables["DEMO"]["age_years"] = 1
        with self.assertRaisesRegex(ValueError, "column collision: age_years"):
            integrate_tables(self.tables)

    def test_empty_inputs_keep_feature_schemas_and_pass_validation(self):
        for empty_demo in [False, True]:
            with self.subTest(empty_demo=empty_demo):
                tables = {
                    name: frame.iloc[:0] if empty_demo or name != "DEMO" else frame
                    for name, frame in self.tables.items()
                }
                views, audit, _ = integrate_tables(tables)
                assert_integration_valid(validate_integration(tables, views, audit))
                for view, columns in FEATURE_COLUMNS.items():
                    for column, dtype in columns.items():
                        self.assertEqual(str(views[view][column].dtype), dtype)

    def test_missing_features_are_audit_failures(self):
        for view, columns in FEATURE_COLUMNS.items():
            for column in columns:
                with self.subTest(view=view, column=column):
                    views, _, _ = integrate_tables(self.tables)
                    views[view] = views[view].drop(columns=column)
                    audit = validate_integration(self.tables, views)
                    failures = audit.loc[audit["Status"].eq("FAIL")]
                    self.assertIn("Required feature columns present", failures["Check"].tolist())
                    with self.assertRaises(ValueError):
                        assert_integration_valid(audit)

    def test_tampered_features_fail_validation(self):
        cases = [
            ("target_DE_HO", 0), ("target_DE_HO", pd.NA),
            ("age_years", 99.0), ("age_years", pd.NA),
            ("n_route_rows", 99), ("n_route_codes", 99),
            ("n_route_rows", pd.NA), ("n_route_codes", pd.NA),
            ("route_codes", ("BAD", "WRONG")), ("route_codes", pd.NA),
        ]
        for column, value in cases:
            with self.subTest(column=column, value=value):
                views, _, _ = integrate_tables(self.tables)
                frame = views["REPORT_ANALYSIS"]
                frame.at[frame.index[frame["primaryid"].eq("0011")][0], column] = value
                audit = validate_integration(self.tables, views)
                failed = audit.loc[audit["Status"].eq("FAIL"), "Check"].tolist()
                self.assertIn(f"{column} matches source values and missingness", failed)
        for view, columns in FEATURE_COLUMNS.items():
            for column in set(columns) - {"route_codes"}:
                with self.subTest(view=view, dtype_column=column):
                    views, _, _ = integrate_tables(self.tables)
                    views[view][column] = views[view][column].astype("string")
                    audit = validate_integration(self.tables, views)
                    self.assertTrue(audit.loc[audit["Check"].eq(f"{column} dtype"), "Status"].eq("FAIL").any())
        views, _, _ = integrate_tables(self.tables)
        report = views["REPORT_ANALYSIS"]
        report["n_route_rows"] = pd.array([2, 2, 0], dtype="Int64")
        audit = validate_integration(self.tables, views)
        total = audit.loc[audit["Check"].eq("n_route_rows sum ties to source"), "Status"]
        self.assertTrue(total.eq("PASS").all())
        values = audit.loc[audit["Check"].eq("n_route_rows matches source values and missingness"), "Status"]
        self.assertTrue(values.eq("FAIL").all())

    def test_csv_and_zip_round_trip_restores_new_types(self):
        views, _, _ = integrate_tables(self.tables)
        with tempfile.TemporaryDirectory(prefix=".test_features_", dir=Path(__file__).parent) as directory:
            export_tables(views, self.tables, directory)
            root = Path(directory) / "views"
            csv = pd.read_csv(root / "REPORT_ANALYSIS.csv", dtype="string")
            self.assertEqual(csv.set_index("primaryid").loc["0011", "route_codes"], "IV;ORAL")
            for name in views:
                zipped = pd.read_csv(root / f"{name}.csv.zip", dtype="string")
                loose = pd.read_csv(root / f"{name}.csv", dtype="string")
                assert_frame_equal(zipped, loose)
            loaded = load_view_tables(root)
            for view, columns in FEATURE_COLUMNS.items():
                for column in columns:
                    pd.testing.assert_series_equal(loaded[view][column], views[view][column])
            self.assertEqual(loaded["REPORT_ANALYSIS"]["primaryid"].iloc[0], "0021")
            self.assertEqual(str(loaded["REPORT_ANALYSIS"]["age"].dtype), "string")
            self.assertEqual(str(loaded["REPORT_ANALYSIS"]["n_drug_rows"].dtype), "string")

    def test_legacy_imports_and_malformed_numbers(self):
        views, _, _ = integrate_tables(self.tables)
        with tempfile.TemporaryDirectory(prefix=".test_features_", dir=Path(__file__).parent) as directory:
            export_tables(views, self.tables, directory, zip_each=False)
            root = Path(directory) / "views"
            for view, columns in FEATURE_COLUMNS.items():
                path = root / f"{view}.csv"
                frame = pd.read_csv(path, dtype="string", keep_default_na=False, na_values=[""])
                frame.drop(columns=list(columns)).to_csv(path, index=False)
            loaded = load_view_tables(root)
            self.assertNotIn("age_years", loaded["REPORT_ANALYSIS"])
            path = root / "REPORT_ANALYSIS.csv"
            frame = pd.read_csv(path, dtype="string")
            for column, invalid in [("age_years", "bad"), ("target_DE_HO", "0.5"), ("n_route_codes", "bad")]:
                with self.subTest(column=column):
                    changed = frame.assign(**{column: invalid})
                    changed.to_csv(path, index=False)
                    with self.assertRaisesRegex(ValueError, f"REPORT_ANALYSIS.{column}"):
                        load_view_tables(root)
