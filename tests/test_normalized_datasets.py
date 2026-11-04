"""Verify cache compatibility, interrupted saves, and lossless string reloads."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from pandas.testing import assert_frame_equal

import normalize_unknowns
import normalized_datasets as cache


class NormalizedDatasetsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix=".test_cache_", dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.tables = {
            "DEMO": normalize_unknowns.normalize(pd.DataFrame({
                "primaryid": ["0001", "0002"], "reporter_country": ["NI", "NA"],
                "event_dt": ["00010101", "2025"], "text": ["NA", pd.NA],
            })),
            "INDI": normalize_unknowns.normalize(pd.DataFrame({
                "primaryid": ["0001", "0002"],
                "indi_pt": ["Product used for unknown indication", "Ill-defined disorder"],
            })),
        }

    def save(self):
        return cache.save_normalized_tables(self.tables, self.directory)

    def test_round_trip_generator_subset_and_source_safety(self):
        originals = {name: frame.copy(deep=True) for name, frame in self.tables.items()}
        self.assertEqual(set(self.save()), set(self.tables))
        loaded = cache.load_normalized_tables(iter(self.tables), self.directory)
        for name in self.tables:
            assert_frame_equal(loaded[name], self.tables[name])
            assert_frame_equal(self.tables[name], originals[name])
        self.assertEqual(set(cache.load_normalized_tables((x for x in ["INDI"]), self.directory)), {"INDI"})
        self.assertEqual(loaded["DEMO"]["event_dt"].iloc[0], "00010101")

    def test_missing_or_malformed_manifest_is_rejected_before_read(self):
        for text in (None, "not json", "[]", "null", "{}"):
            with self.subTest(text=text):
                path = self.directory / cache.MANIFEST_NAME
                if text is None:
                    path.unlink(missing_ok=True)
                else:
                    path.write_text(text, encoding="utf-8")
                with patch.object(cache.pd, "read_csv") as reader:
                    with self.assertRaisesRegex(ValueError, "normalize_now = True"):
                        cache.load_normalized_tables(["DEMO"], self.directory)
                    reader.assert_not_called()

    def test_incompatible_fields(self):
        self.save()
        path = self.directory / cache.MANIFEST_NAME
        original = json.loads(path.read_text(encoding="utf-8"))
        for field, value in (("format_version", 999), ("format_version", True),
                             ("normalization_fingerprint", "stale"), ("tables", [1]), ("tables", "DEMO")):
            with self.subTest(field=field, value=value):
                path.write_text(json.dumps(dict(original, **{field: value})), encoding="utf-8")
                with self.assertRaises(ValueError):
                    cache.load_normalized_tables(["DEMO"], self.directory)

    def test_rule_and_algorithm_changes_require_rebuild(self):
        self.save()
        for target, name, value in (
            (normalize_unknowns, "SENTINELS", dict(normalize_unknowns.SENTINELS, text={"NEW"})),
            (normalize_unknowns, "GLOBAL_BLANKS", {"NEW"}),
            (cache, "NORMALIZATION_ALGORITHM_VERSION", 999),
        ):
            with self.subTest(name=name), patch.object(target, name, value):
                with self.assertRaisesRegex(ValueError, "outdated"):
                    cache.load_normalized_tables(["DEMO"], self.directory)

    def test_fingerprint_ignores_rule_order(self):
        expected = cache.normalization_fingerprint()
        reordered = {name: set(reversed(sorted(values))) for name, values in reversed(list(normalize_unknowns.SENTINELS.items()))}
        with patch.object(normalize_unknowns, "SENTINELS", reordered):
            self.assertEqual(cache.normalization_fingerprint(), expected)

    def test_missing_table_or_file(self):
        self.save()
        with self.assertRaises(ValueError):
            cache.load_normalized_tables(["DRUG"], self.directory)
        (self.directory / "DEMO.csv").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "DEMO.csv"):
            cache.load_normalized_tables(["DEMO"], self.directory)

    def test_interrupted_csv_save_invalidates_old_manifest(self):
        self.save()
        write_csv, calls = pd.DataFrame.to_csv, 0

        def fail_second(frame, *args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("simulated interrupted save")
            return write_csv(frame, *args, **kwargs)

        with patch.object(pd.DataFrame, "to_csv", fail_second):
            with self.assertRaises(OSError):
                self.save()
        self.assertFalse((self.directory / cache.MANIFEST_NAME).exists())
        with self.assertRaises(ValueError):
            cache.load_normalized_tables(self.tables, self.directory)
        self.save()
        self.assertEqual(set(cache.load_normalized_tables(self.tables, self.directory)), set(self.tables))

    def test_failed_manifest_publication_is_not_accepted(self):
        self.save()
        replace = Path.replace

        def deny_manifest(path, target):
            if Path(target).name == cache.MANIFEST_NAME:
                raise PermissionError("manifest locked")
            return replace(path, target)

        with patch.object(Path, "replace", deny_manifest):
            with self.assertRaises(PermissionError):
                self.save()
        with self.assertRaises(ValueError):
            cache.load_normalized_tables(self.tables, self.directory)
