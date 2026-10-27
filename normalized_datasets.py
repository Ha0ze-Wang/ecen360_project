"""Save and reload normalized tables without repeating raw-data processing."""

from collections.abc import Iterable
from pathlib import Path

import pandas as pd


NORMALIZED_DIR = Path("Datasets") / "normalized"


def save_normalized_tables(
    tables: dict[str, pd.DataFrame], output_dir: str | Path = NORMALIZED_DIR
) -> dict[str, Path]:
    """Save each normalized table to <table>.csv, without an index column.

    Missing values are stored as empty fields. Replace each CSV only after
    its write completes, so interrupted writes do not leave a partial CSV.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_paths = {}
    for table_name, df in tables.items():
        csv_path = output_dir / f"{table_name}.csv"
        temporary_path = csv_path.with_suffix(".csv.tmp")
        df.to_csv(temporary_path, index=False, na_rep="", encoding="utf-8")
        temporary_path.replace(csv_path)
        csv_paths[table_name] = csv_path
    return csv_paths


def load_normalized_tables(
    table_names: Iterable[str], input_dir: str | Path = NORMALIZED_DIR
) -> dict[str, pd.DataFrame]:
    """Reload normalized CSVs with nullable strings and pd.NA for empty fields.

    Preserve identifiers, leading zeros, and observed strings such as 'NA'
    that pandas' default CSV parser would otherwise treat as missing.
    """
    input_dir = Path(input_dir)
    return {
        table_name: pd.read_csv(
            input_dir / f"{table_name}.csv",
            dtype="string",
            keep_default_na=False,
            na_values=[""],
            encoding="utf-8",
            low_memory=False,
        )
        for table_name in table_names
    }
