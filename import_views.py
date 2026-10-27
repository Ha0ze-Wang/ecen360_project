"""Load the merged summary tables from exported CSV files and rebuild types."""

from pathlib import Path

import pandas as pd

from export_tables import TUPLE_COLUMNS, VIEW_TABLES
from normalize_unknowns import DATE_COLUMNS


VIEW_DIR = Path("exports") / "views"
VIEW_DATE_COLUMNS = {
    "DEMO_OUTC": DATE_COLUMNS["DEMO"],
    "REPORT_ANALYSIS": DATE_COLUMNS["DEMO"],
    "DRUG_THER_INDI": DATE_COLUMNS["DRUG"],
}


def _rebuild_tuples(df: pd.DataFrame) -> None:
    """Split ';'-joined collection strings back into tuples, keeping NA missing."""
    for column in TUPLE_COLUMNS:
        if column in df.columns:
            df[column] = df[column].map(
                lambda value: tuple(value.split(";")) if isinstance(value, str) else pd.NA
            ).astype(object)


def _rebuild_dates(df: pd.DataFrame, table_name: str) -> None:
    """Parse ISO date columns back into datetime64[us], leaving blanks as NaT."""
    for column in VIEW_DATE_COLUMNS.get(table_name, ()):
        if column in df.columns:
            df[column] = pd.to_datetime(
                df[column], format="%Y-%m-%d", errors="coerce"
            ).astype("datetime64[us]")


def load_view_tables(
    input_dir: str | Path = VIEW_DIR,
    table_names: tuple[str, ...] = VIEW_TABLES,
) -> dict[str, pd.DataFrame]:
    """Reload merged views from loose CSVs, rebuilding tuples and datetimes.

    Columns load as nullable strings, preserving identifiers and leading zeros.
    Collection columns joined by ';' on export become tuples again, and the
    original datetime columns parse back to datetime64[us] with NaT for blanks.
    Raises FileNotFoundError naming any absent CSV so the archive can be
    extracted with unzip_exports.extract_zips first.
    """
    input_dir = Path(input_dir)
    tables = {}
    for table_name in table_names:
        csv_path = input_dir / f"{table_name}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Missing view CSV: {csv_path}; extract archives first."
            )
        df = pd.read_csv(
            csv_path,
            dtype="string",
            keep_default_na=False,
            na_values=[""],
            encoding="utf-8",
            low_memory=False,
        )
        _rebuild_tuples(df)
        _rebuild_dates(df, table_name)
        tables[table_name] = df
    return tables
