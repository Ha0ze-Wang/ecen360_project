"""Export validated views and cleaned source tables to zipped CSV files."""

import zipfile
from pathlib import Path

import pandas as pd

from integrate_tables import TABLES
from normalize_unknowns import DATE_COLUMNS


VIEW_TABLES = ("DEMO_OUTC", "DRUG_THER_INDI", "REAC", "RPSR", "REPORT_ANALYSIS")
CLEANED_TABLES = TABLES
TUPLE_COLUMNS = ("outcome_codes", "indication_terms", "rpsr_codes", "route_codes")


def _serialize(df: pd.DataFrame) -> pd.DataFrame:
    """Serialize tuples and padded ISO dates while preserving missing values."""
    result = df.copy()
    for column in TUPLE_COLUMNS:
        if column in result.columns:
            result[column] = result[column].map(
                lambda value: ";".join(value) if isinstance(value, tuple) else pd.NA
            ).astype("string")
    for column in result.columns:
        if pd.api.types.is_datetime64_any_dtype(result[column].dtype):
            result[column] = result[column].dt.strftime("%Y-%m-%d").astype("string").str.zfill(10)
    return result


def _write_csv(df: pd.DataFrame, csv_path: Path) -> None:
    """Write one CSV atomically with empty missing fields and ISO date columns."""
    temporary_path = csv_path.with_suffix(".csv.tmp")
    _serialize(df).to_csv(
        temporary_path, index=False, na_rep="", encoding="utf-8",
        date_format="%Y-%m-%d",
    )
    _replace_export(temporary_path, csv_path)


def _replace_export(temporary_path: Path, destination: Path) -> None:
    """Replace a completed export while retaining useful access-error context."""
    try:
        temporary_path.replace(destination)
    except PermissionError as error:
        raise PermissionError(
            f"Cannot replace export {destination}. Close applications holding this file "
            "and check destination write permissions, then rerun the export. "
            f"The existing destination was retained; completed temporary file: {temporary_path}"
        ) from error


def _zip_csv(csv_path: Path) -> Path:
    """Compress one CSV into a sibling .zip storing only the bare file name."""
    zip_path = csv_path.with_suffix(".csv.zip")
    temporary_path = zip_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temporary_path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(csv_path, arcname=csv_path.name)
    _replace_export(temporary_path, zip_path)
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
