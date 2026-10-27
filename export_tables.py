"""Export validated views and cleaned source tables to zipped CSV files."""

import zipfile
from pathlib import Path

import pandas as pd

from integrate_tables import TABLES
from normalize_unknowns import DATE_COLUMNS


VIEW_TABLES = ("DEMO_OUTC", "DRUG_THER_INDI", "REAC", "RPSR", "REPORT_ANALYSIS")
CLEANED_TABLES = TABLES
TUPLE_COLUMNS = ("outcome_codes", "indication_terms", "rpsr_codes")


def _serialize(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with tuple columns joined by ';' and NA left as missing."""
    result = df.copy()
    for column in TUPLE_COLUMNS:
        if column in result.columns:
            result[column] = result[column].map(
                lambda value: ";".join(value) if isinstance(value, tuple) else pd.NA
            ).astype("string")
    return result


def _write_csv(df: pd.DataFrame, csv_path: Path) -> None:
    """Write one CSV atomically with empty missing fields and ISO date columns."""
    temporary_path = csv_path.with_suffix(".csv.tmp")
    _serialize(df).to_csv(
        temporary_path, index=False, na_rep="", encoding="utf-8",
        date_format="%Y-%m-%d",
    )
    temporary_path.replace(csv_path)


def _zip_csv(csv_path: Path) -> Path:
    """Compress one CSV into a sibling .zip storing only the bare file name."""
    zip_path = csv_path.with_suffix(".csv.zip")
    temporary_path = zip_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temporary_path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(csv_path, arcname=csv_path.name)
    temporary_path.replace(zip_path)
    return zip_path


def export_tables(
    views: dict[str, pd.DataFrame],
    cleaned: dict[str, pd.DataFrame],
    output_dir: str | Path = Path("exports"),
    zip_each: bool = True,
) -> dict[str, Path]:
    """Export merged views and cleaned source tables to zipped CSV files.

    Writes integrated views under <output_dir>/views and cleaned source tables
    under <output_dir>/cleaned, so tables shared by both stages do not collide.
    Tuple collections are joined by ';', datetime columns use ISO dates, and
    missing values stay empty. Inputs are never modified. Each CSV is compressed
    into its own .zip. Returns a label-to-path map of every artifact written.
    """
    output_dir = Path(output_dir)
    groups = [("views", VIEW_TABLES, views), ("cleaned", CLEANED_TABLES, cleaned)]
    for stage, names, tables in groups:
        missing = sorted(set(names) - set(tables))
        if missing:
            raise ValueError(f"{stage}: missing tables to export {missing}")
    artifacts: dict[str, Path] = {}
    for stage, names, tables in groups:
        stage_dir = output_dir / stage
        stage_dir.mkdir(parents=True, exist_ok=True)
        for name in names:
            csv_path = stage_dir / f"{name}.csv"
            _write_csv(tables[name], csv_path)
            artifacts[f"{stage}/{name}.csv"] = csv_path
            if zip_each:
                artifacts[f"{stage}/{name}.csv.zip"] = _zip_csv(csv_path)
    return artifacts
