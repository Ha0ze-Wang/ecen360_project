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


def _rebuild_feature_numbers(df: pd.DataFrame, table_name: str) -> None:
    """Restore new numeric report features while preserving all source strings."""
    if table_name not in {"DEMO_OUTC", "REPORT_ANALYSIS"}:
        return
    types = {"target_DE_HO": "Int64", "age_years": "Float64"}
    if table_name == "REPORT_ANALYSIS":
        types.update(n_route_rows="Int64", n_route_codes="Int64")
    for column, dtype in types.items():
        if column in df.columns:
            try:
                numbers = pd.to_numeric(df[column], errors="raise")
                if dtype == "Int64" and ((numbers % 1).ne(0) & numbers.notna()).any():
                    raise ValueError("Expected integer feature values")
                df[column] = numbers.astype(dtype)
            except (ValueError, TypeError, OverflowError) as error:
                raise ValueError(f"{table_name}.{column}: invalid numeric feature") from error


def load_view_tables(
    input_dir: str | Path = VIEW_DIR,
    table_names: tuple[str, ...] = VIEW_TABLES,
) -> dict[str, pd.DataFrame]:
    """Reload merged views from loose CSVs, rebuilding tuples and datetimes.

    Columns load as nullable strings, preserving identifiers and leading zeros.
    Collection columns joined by ';' on export become tuples again, and the
    original datetime columns parse back to datetime64[us] with NaT for blanks.
    New target/route counts rebuild as Int64 and age_years as Float64 when
    present. Older exports may omit them; malformed numeric features raise
    ValueError with table and column context.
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
        _rebuild_feature_numbers(df, table_name)
        tables[table_name] = df
    return tables
