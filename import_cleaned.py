"""Load the independent cleaned source tables from exported CSV files."""

from pathlib import Path

import pandas as pd

from integrate_tables import TABLES


CLEANED_TABLES = TABLES
CLEANED_DIR = Path("exports") / "cleaned"


def load_cleaned_tables(
    input_dir: str | Path = CLEANED_DIR,
    table_names: tuple[str, ...] = CLEANED_TABLES,
) -> dict[str, pd.DataFrame]:
    """Reload cleaned source tables as nullable strings from loose CSV files.

    Preserves identifiers, leading zeros, original partial-date strings, and
    observed values such as 'NA' that the default parser treats as missing.
    Raises FileNotFoundError naming any absent CSV so the archive can be
    extracted with unzip_exports.extract_zips first.
    """
    input_dir = Path(input_dir)
    tables = {}
    for table_name in table_names:
        csv_path = input_dir / f"{table_name}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Missing cleaned CSV: {csv_path}; extract archives first."
            )
        tables[table_name] = pd.read_csv(
            csv_path,
            dtype="string",
            keep_default_na=False,
            na_values=[""],
            encoding="utf-8",
            low_memory=False,
        )
    return tables
