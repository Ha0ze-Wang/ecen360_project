"""Verify SQLite snapshots against cleaned and integrated AEMS CSV exports."""

from contextlib import closing
import csv
from pathlib import Path
import sqlite3
import tempfile
import unittest

from build_database import build_database, verify_database


class BuildDatabaseTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory(prefix=".test_database_", dir=Path(__file__).parent)
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.exports = self.root / "exports"
        self.database = self.root / "aems.sqlite"
        self.files = {}
        self.write_csv("cleaned/DEMO", ("primaryid", "caseid", "event_dt"),
                       [("0011", "001", "202501"), ("0021", "002", "")])
        self.write_csv("cleaned/DRUG", ("primaryid", "caseid", "drug_seq", "lot_num", "dose_amt"),
                       [("0011", "001", "01", "001", "0.010"), ("0011", "001", "01", "002", ""),
                        ("0021", "002", "02", "", "1")])
        self.write_csv("cleaned/OUTC", ("primaryid", "caseid", "outc_cod"),
                       [("0011", "001", "HO"), ("0011", "001", "HO")])
        reaction = ("0011", "001", 'Quoted, "reaction"\nCafé')
        self.write_csv("cleaned/REAC", ("primaryid", "caseid", "pt"), [reaction, reaction])
        self.write_csv("cleaned/THER", ("primaryid", "caseid", "dsg_drug_seq", "start_dt"),
                       [("0011", "001", "01", "2025"), ("0011", "001", "01", "20250101")])
        self.write_csv("cleaned/INDI", ("primaryid", "caseid", "indi_drug_seq", "indi_pt"),
                       [("0011", "001", "01", "NA")])
        self.write_csv("cleaned/RPSR", ("primaryid", "caseid", "rpsr_cod"), [])
        self.write_csv("views/REAC", *self.files["cleaned/REAC"])
        self.write_csv("views/RPSR", *self.files["cleaned/RPSR"])
        self.write_csv("views/DEMO_OUTC", ("primaryid", "caseid", "n_outcomes", "outc_HO"),
                       [("0011", "001", "1", "True"), ("0021", "002", "0", "")])
        self.write_csv(
            "views/DRUG_THER_INDI",
            ("primaryid", "caseid", "drug_seq", "drug_row_id", "n_therapy_rows"),
            [("0011", "001", "01", "0", "2"), ("0011", "001", "01", "1", "2"),
             ("0021", "002", "02", "2", "0")],
        )
        self.write_csv(
            "views/REPORT_ANALYSIS",
            ("primaryid", "caseid", "n_drugs", "n_reactions", "n_therapy_rows", "age_years"),
            [("0011", "001", "1", "1", "2", "30.25"), ("0021", "002", "1", "0", "0", "")],
        )

    def write_csv(self, name, columns, rows):
        path = self.exports / f"{name}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(columns)
            writer.writerows(rows)
        self.files[name] = columns, rows

    def test_all_exports_match_and_drug_keys_preserve_multiplicity(self):
        counts = build_database(self.exports, self.database)
        self.assertEqual(counts, {
            f"{name}.csv": len(rows) for name, (_, rows) in self.files.items()
        })
        self.assertEqual(verify_database(self.exports, self.database), counts)
        with closing(sqlite3.connect(self.database)) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM DRUG_KEY").fetchone(), (2,))
            self.assertEqual(db.execute("SELECT COUNT(*) FROM DRUG").fetchone(), (3,))
            self.assertEqual(db.execute("SELECT dose_amt, lot_num FROM DRUG WHERE drug_row_id = 0")
                             .fetchone(), ("0.010", "001"))
            self.assertEqual(db.execute("SELECT indi_pt, indi_drug_seq FROM INDI").fetchone(), ("NA", "01"))
            self.assertEqual(db.execute("SELECT event_dt FROM DEMO ORDER BY rowid").fetchall(),
                             [("202501",), (None,)])
            self.assertEqual(db.execute("SELECT age_years FROM REPORT_ANALYSIS ORDER BY rowid").fetchall(),
                             [("30.25",), (None,)])
            self.assertEqual(db.execute("SELECT pt FROM REAC").fetchall(),
                             [(row[2],) for row in self.files["cleaned/REAC"][1]])
            self.assertEqual(db.execute(
                "SELECT d.lot_num, s.n_therapy_rows FROM DRUG AS d "
                "JOIN DRUG_THER_INDI AS s USING (drug_row_id) ORDER BY d.drug_row_id"
            ).fetchall(), [("001", "2"), ("002", "2"), (None, "0")])

    def test_verification_detects_changed_cell_and_extra_row(self):
        build_database(self.exports, self.database)
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute("UPDATE INDI SET indi_pt = NULL")
        with self.assertRaisesRegex(ValueError, r"INDI\.csv: value mismatch .* column indi_pt"):
            verify_database(self.exports, self.database)
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute("UPDATE INDI SET indi_pt = 'NA'")
            db.execute("INSERT INTO RPSR VALUES ('0011', '001', 'HP')")
        with self.assertRaisesRegex(ValueError, r"RPSR\.csv: row count mismatch"):
            verify_database(self.exports, self.database)

    def test_orphan_and_conflicting_keys_do_not_replace_destination(self):
        build_database(self.exports, self.database)
        previous = self.database.read_bytes()
        original, _ = self.files["cleaned/INDI"]
        for key in (("0011", "001", "02"), ("0011", "002", "01"), ("0031", "003", "01")):
            with self.subTest(key=key):
                self.write_csv("cleaned/INDI", original, [(*key, "NA")])
                with self.assertRaisesRegex(ValueError, r"INDI\.csv: FOREIGN KEY"):
                    build_database(self.exports, self.database)
                self.assertEqual(self.database.read_bytes(), previous)
                self.assertEqual(list(self.root.glob(".aems.sqlite-*.tmp*")), [])

    def test_report_snapshot_requires_all_reports(self):
        columns, rows = self.files["views/DEMO_OUTC"]
        self.write_csv("views/DEMO_OUTC", columns, rows[:1])
        with self.assertRaisesRegex(ValueError, "DEMO_OUTC: expected one row per DEMO"):
            build_database(self.exports, self.database)
        self.assertFalse(self.database.exists())

    def test_snapshot_drug_id_must_refer_to_same_drug_key(self):
        columns, rows = self.files["views/DRUG_THER_INDI"]
        self.write_csv("views/DRUG_THER_INDI", columns, [("0021", "002", "02", "0", "2"), *rows[1:]])
        with self.assertRaisesRegex(ValueError, "DRUG key mismatch at drug_row_id 0"):
            build_database(self.exports, self.database)

    def test_cleaned_and_view_passthrough_exports_must_match(self):
        columns, rows = self.files["views/REAC"]
        self.write_csv("views/REAC", columns, [("0011", "001", "Changed"), rows[1]])
        with self.assertRaisesRegex(ValueError, r"REAC\.csv: value mismatch .* column pt"):
            build_database(self.exports, self.database)


if __name__ == "__main__":
    unittest.main()
