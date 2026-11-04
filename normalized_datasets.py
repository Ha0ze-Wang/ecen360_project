"""Save and reload normalized tables without repeating raw-data processing."""

from collections.abc import Iterable
import hashlib
import json
from pathlib import Path

import pandas as pd

import normalize_unknowns


NORMALIZED_DIR = Path("Datasets") / "normalized"
MANIFEST_NAME = "normalization_manifest.json"
CACHE_FORMAT_VERSION = 1
NORMALIZATION_ALGORITHM_VERSION = 1


def normalization_fingerprint() -> str:
    """Fingerprint normalization rules independently of dictionary/set ordering."""
    rules = {
        "algorithm_version": NORMALIZATION_ALGORITHM_VERSION,
        "global_blanks": sorted(normalize_unknowns.GLOBAL_BLANKS),
        "sentinels": {name: sorted(values) for name, values in normalize_unknowns.SENTINELS.items()},
    }
    return hashlib.sha256(json.dumps(rules, sort_keys=True).encode("utf-8")).hexdigest()


def _validate_manifest(input_dir: Path, table_names: tuple[str, ...]) -> None:
    """Reject unversioned, incompatible, incomplete, and outdated cache sets."""
    message = (
        f"Normalized cache at {input_dir} is missing, incompatible, or outdated. "
        "Preserve legacy caches for source review, then rebuild from raw extracts "
        "with normalize_now = True in setup.ipynb."
    )
    try:
        manifest = json.loads((input_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(message) from error
    valid = (
        isinstance(manifest, dict)
        and type(manifest.get("format_version")) is int
        and manifest["format_version"] == CACHE_FORMAT_VERSION
        and manifest.get("normalization_fingerprint") == normalization_fingerprint()
        and isinstance(manifest.get("tables"), list)
        and all(isinstance(name, str) for name in manifest["tables"])
        and set(table_names).issubset(manifest["tables"])
    )
    if not valid:
        raise ValueError(message)
    for name in table_names:
        if not (input_dir / f"{name}.csv").is_file():
            raise FileNotFoundError(f"Missing normalized table: {input_dir / f'{name}.csv'}. {message}")


def save_normalized_tables(
    tables: dict[str, pd.DataFrame], output_dir: str | Path = NORMALIZED_DIR
) -> dict[str, Path]:
    """Save each normalized table to <table>.csv, without an index column.

    Missing values are stored as empty fields. Replace each CSV only after
    its write completes, so interrupted writes do not leave a partial CSV.
    Inputs must already be normalized using current rules. Invalidate old
    metadata before writing; publish compatibility metadata only on success.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / MANIFEST_NAME
    manifest_path.unlink(missing_ok=True)
    csv_paths = {}
    for table_name, df in tables.items():
        csv_path = output_dir / f"{table_name}.csv"
        temporary_path = csv_path.with_suffix(".csv.tmp")
        df.to_csv(temporary_path, index=False, na_rep="", encoding="utf-8")
        temporary_path.replace(csv_path)
        csv_paths[table_name] = csv_path
    manifest = {
        "format_version": CACHE_FORMAT_VERSION,
        "normalization_fingerprint": normalization_fingerprint(),
        "tables": sorted(tables),
    }
    temporary_manifest = manifest_path.with_suffix(".json.tmp")
    temporary_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary_manifest.replace(manifest_path)
    return csv_paths


def load_normalized_tables(
    table_names: Iterable[str], input_dir: str | Path = NORMALIZED_DIR
) -> dict[str, pd.DataFrame]:
    """Reload normalized CSVs with nullable strings and pd.NA for empty fields.

    Preserve identifiers, leading zeros, and observed strings such as 'NA'
    that pandas' default CSV parser would otherwise treat as missing.
    Reject legacy or outdated caches before reading any table data.
    """
    input_dir = Path(input_dir)
    table_names = tuple(table_names)
    _validate_manifest(input_dir, table_names)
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
