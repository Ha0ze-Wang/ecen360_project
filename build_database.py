"""Build and verify a SQLite snapshot of the cleaned and integrated AEMS CSVs."""

import argparse
from contextlib import closing, contextmanager
import csv
from itertools import islice, zip_longest
import os
from pathlib import Path
import sqlite3
import tempfile


EXPORTS_DIR = Path("exports")
DATABASE_PATH = EXPORTS_DIR / "aems.sqlite"
CLEANED_TABLES = ("DEMO", "DRUG", "REAC", "OUTC", "THER", "INDI", "RPSR")
SUMMARY_TABLES = ("DEMO_OUTC", "DRUG_THER_INDI", "REPORT_ANALYSIS")
PASSTHROUGH_TABLES = ("REAC", "RPSR")
REPORT_SUMMARIES = ("DEMO_OUTC", "REPORT_ANALYSIS")
SEQUENCE_COLUMNS = {
    "DRUG": "drug_seq",
    "THER": "dsg_drug_seq",
    "INDI": "indi_drug_seq",
    "DRUG_THER_INDI": "drug_seq",
}
ANALYSIS_COLUMNS = {
    "OUTC": ("outc_cod",),
    "DEMO_OUTC": ("n_outcomes",),
    "REPORT_ANALYSIS": ("n_drugs", "n_reactions"),
}
BATCH_SIZE = 10_000


def _sources(root):
    return {
        **{root / "cleaned" / f"{table}.csv": table for table in CLEANED_TABLES},
        **{
            root / "views" / f"{table}.csv": table
            for table in SUMMARY_TABLES + PASSTHROUGH_TABLES
        },
    }


def _quote(name):
    return '"' + name.replace('"', '""') + '"'


def _key_columns(table):
    keys = ["primaryid", "caseid"]
    if table in SEQUENCE_COLUMNS:
        keys.append(SEQUENCE_COLUMNS[table])
    if table == "DRUG_THER_INDI":
        keys.append("drug_row_id")
    return keys


@contextmanager
def _open_csv(path, table):
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.reader(source, strict=True)
        try:
            columns = next(reader, [])
            names = {column.casefold() for column in columns}
            reserved = {"", "rowid", "_rowid_", "oid"}
            if table != "DRUG_THER_INDI":
                reserved.add("drug_row_id")
            if len(names) != len(columns) or names & reserved or any("\0" in c for c in columns):
                raise ValueError(f"{path}: invalid or duplicate CSV headings")
            required = set(_key_columns(table)) | set(ANALYSIS_COLUMNS.get(table, ()))
            missing = sorted(required - set(columns))
            if missing:
                raise ValueError(f"{path}: missing required columns {missing}")
            yield columns, _csv_rows(reader, path, table, columns)
        except (csv.Error, UnicodeError) as error:
            raise ValueError(f"{path}: invalid CSV near line {reader.line_num}: {error}") from error


def _csv_rows(reader, path, table, columns):
    id_position = columns.index("drug_row_id") if table == "DRUG_THER_INDI" else None
    for ordinal, row in enumerate(reader):
        if len(row) != len(columns):
            raise ValueError(f"{path}: wrong field count at data row {ordinal + 1}")
        values = [value if value != "" else None for value in row]
        if id_position is not None:
            if values[id_position] != str(ordinal):
                raise ValueError(f"{path}: expected drug_row_id {ordinal} at data row {ordinal + 1}")
            values[id_position] = ordinal
        yield tuple(values)


def _create_table(db, table, columns):
    keys = _key_columns(table)
    fields = []
    for column in columns:
        if column == "drug_row_id":
            fields.append('"drug_row_id" INTEGER PRIMARY KEY REFERENCES DRUG(drug_row_id)')
        else:
            kind = "TEXT NOT NULL" if column in keys else "TEXT"
            fields.append(f"{_quote(column)} {kind}")
    if table == "DRUG":
        fields.append("drug_row_id INTEGER PRIMARY KEY")
    if table == "DEMO":
        fields.extend(("PRIMARY KEY(primaryid)", "UNIQUE(caseid)", "UNIQUE(primaryid, caseid)"))
    else:
        fields.append("FOREIGN KEY(primaryid, caseid) REFERENCES DEMO(primaryid, caseid)")
    if table in REPORT_SUMMARIES:
        fields.append("PRIMARY KEY(primaryid)")
    if table in SEQUENCE_COLUMNS:
        seq = _quote(SEQUENCE_COLUMNS[table])
        fields.append(f"FOREIGN KEY(primaryid, {seq}) REFERENCES DRUG_KEY(primaryid, drug_seq)")
    db.execute(f"CREATE TABLE {_quote(table)} ({', '.join(fields)})")


def _load_table(db, path, table):
    with _open_csv(path, table) as (columns, rows):
        _create_table(db, table, columns)
        insert_columns = columns + ["drug_row_id"] if table == "DRUG" else columns
        fields = ", ".join(map(_quote, insert_columns))
        placeholders = ", ".join("?" for _ in insert_columns)
        statement = f"INSERT INTO {_quote(table)} ({fields}) VALUES ({placeholders})"
        if table == "DRUG":
            primaryid = columns.index("primaryid")
            drug_seq = columns.index("drug_seq")
        loaded = 0
        while batch := list(islice(rows, BATCH_SIZE)):
            try:
                if table == "DRUG":
                    db.executemany(
                        "INSERT INTO DRUG_KEY(primaryid, drug_seq) VALUES (?, ?) "
                        "ON CONFLICT(primaryid, drug_seq) DO NOTHING",
                        ((row[primaryid], row[drug_seq]) for row in batch),
                    )
                    batch = [(*row, ordinal) for ordinal, row in enumerate(batch, loaded)]
                db.executemany(statement, batch)
            except sqlite3.IntegrityError as error:
                raise ValueError(
                    f"{path}: {error} in data rows {loaded + 1}–{loaded + len(batch)}"
                ) from error
            loaded += len(batch)


def _compare_csv(db, path, table):
    with _open_csv(path, table) as (columns, rows):
        actual_columns = [row[1] for row in db.execute(f"PRAGMA table_info({_quote(table)})")]
        expected_columns = columns + ["drug_row_id"] if table == "DRUG" else columns
        if actual_columns != expected_columns:
            raise ValueError(f"{path}: database columns do not match the CSV")
        sql = f"SELECT {', '.join(map(_quote, columns))} FROM {_quote(table)} ORDER BY rowid"
        count = 0
        for count, (expected, actual) in enumerate(zip_longest(rows, db.execute(sql)), 1):
            if expected is None or actual is None:
                raise ValueError(f"{path}: row count mismatch at data row {count}")
            if expected != actual:
                index = next(i for i, pair in enumerate(zip(expected, actual)) if pair[0] != pair[1])
                raise ValueError(f"{path}: value mismatch at data row {count}, column {columns[index]}")
        return count


def _verify(db, exports_dir, sources):
    results = {
        path.relative_to(exports_dir).as_posix(): _compare_csv(db, path, table)
        for path, table in sources.items()
    }
    integrity = db.execute("PRAGMA quick_check").fetchone()
    if integrity != ("ok",):
        raise ValueError(f"SQLite integrity check failed: {integrity}")
    violation = db.execute("PRAGMA foreign_key_check").fetchone()
    if violation is not None:
        raise ValueError(f"SQLite foreign key check failed: {violation}")
    for summary in REPORT_SUMMARIES:
        if results[f"views/{summary}.csv"] != results["cleaned/DEMO.csv"]:
            raise ValueError(f"{summary}: expected one row per DEMO report")
    if results["views/DRUG_THER_INDI.csv"] != results["cleaned/DRUG.csv"]:
        raise ValueError("DRUG_THER_INDI: expected one row per DRUG row")
    mismatch = db.execute("""
        SELECT s.drug_row_id
        FROM DRUG_THER_INDI AS s JOIN DRUG AS d USING (drug_row_id)
        WHERE s.primaryid <> d.primaryid OR s.caseid <> d.caseid OR s.drug_seq <> d.drug_seq
        LIMIT 1
    """).fetchone()
    if mismatch is not None:
        raise ValueError(f"DRUG_THER_INDI: DRUG key mismatch at drug_row_id {mismatch[0]}")
    unused = db.execute("""
        SELECT 1 FROM DRUG_KEY AS k
        WHERE NOT EXISTS (
            SELECT 1 FROM DRUG AS d WHERE d.primaryid = k.primaryid AND d.drug_seq = k.drug_seq
        )
        LIMIT 1
    """).fetchone()
    if unused is not None:
        raise ValueError("DRUG_KEY: contains a key absent from DRUG")
    return results


def build_database(exports_dir=EXPORTS_DIR, output=DATABASE_PATH):
    """Replace the destination with a verified snapshot and return CSV row counts."""
    exports_dir, output = Path(exports_dir), Path(output)
    sources = _sources(exports_dir)
    for path in sources:
        if not path.is_file():
            raise FileNotFoundError(f"Missing CSV: {path}")
        if output.resolve() == path.resolve():
            raise ValueError(f"Database output conflicts with an input CSV: {path}")
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, filename = tempfile.mkstemp(prefix=f".{output.name}-", suffix=".tmp", dir=output.parent)
    os.close(fd)
    temporary = Path(filename)
    try:
        with closing(sqlite3.connect(temporary)) as db, db:
            db.execute("PRAGMA foreign_keys = ON")
            db.execute("PRAGMA cache_size = -65536")
            db.execute("BEGIN")
            db.execute("""
                CREATE TABLE DRUG_KEY (
                    primaryid TEXT NOT NULL REFERENCES DEMO(primaryid),
                    drug_seq TEXT NOT NULL,
                    PRIMARY KEY(primaryid, drug_seq)
                ) WITHOUT ROWID
            """)
            for path, table in sources.items():
                if path.parent.name == "views" and table in PASSTHROUGH_TABLES:
                    continue
                _load_table(db, path, table)
                if table not in ("DEMO", *REPORT_SUMMARIES):
                    columns = "primaryid"
                    if table in SEQUENCE_COLUMNS:
                        columns += f", {_quote(SEQUENCE_COLUMNS[table])}"
                    db.execute(f"CREATE INDEX {_quote(table + '_report_idx')} "
                               f"ON {_quote(table)} ({columns})")
            results = _verify(db, exports_dir, sources)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return results


def verify_database(exports_dir=EXPORTS_DIR, output=DATABASE_PATH):
    """Compare a read-only database with every export and return CSV row counts."""
    exports_dir = Path(exports_dir)
    uri = Path(output).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db, db:
        db.execute("PRAGMA cache_size = -65536")
        db.execute("BEGIN")
        return _verify(db, exports_dir, _sources(exports_dir))


def main():
    """Build or verify a snapshot from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exports-dir", type=Path, default=EXPORTS_DIR)
    parser.add_argument("--output", type=Path, default=DATABASE_PATH)
    parser.add_argument("--verify-only", action="store_true", help="Check an existing database.")
    args = parser.parse_args()
    operation = verify_database if args.verify_only else build_database
    try:
        results = operation(args.exports_dir, args.output)
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"{error}\n")
    for path, rows in results.items():
        print(f"{path}: {rows:,} rows verified")
    print(f"Verified {len(results)} CSVs against {args.output}")


if __name__ == "__main__":
    main()
