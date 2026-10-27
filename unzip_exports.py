"""Extract exported CSV archives next to their zip files."""

import zipfile
from pathlib import Path


DEFAULT_SUBDIRS = ("views", "cleaned")


def extract_zips(
    export_dir: str | Path = Path("exports"),
    subdirs: tuple[str, ...] = DEFAULT_SUBDIRS,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Extract every <TABLE>.csv.zip into a loose <TABLE>.csv beside its archive.

    Reads each archive under <export_dir>/<subdir>, which stores only the bare
    CSV name, and writes the CSV atomically through a .tmp file. Existing CSVs
    are skipped unless overwrite is set. Returns a label-to-path map of the
    CSV files now available on disk.
    """
    export_dir = Path(export_dir)
    if not export_dir.is_dir():
        raise ValueError(f"Export directory not found: {export_dir}")
    extracted: dict[str, Path] = {}
    for subdir in subdirs:
        stage_dir = export_dir / subdir
        if not stage_dir.is_dir():
            raise ValueError(f"Export subdirectory not found: {stage_dir}")
        for zip_path in sorted(stage_dir.glob("*.csv.zip")):
            csv_path = zip_path.with_suffix("")
            label = f"{subdir}/{csv_path.name}"
            if csv_path.exists() and not overwrite:
                extracted[label] = csv_path
                continue
            with zipfile.ZipFile(zip_path) as archive:
                data = archive.read(csv_path.name)
            temporary_path = csv_path.with_suffix(".csv.tmp")
            temporary_path.write_bytes(data)
            temporary_path.replace(csv_path)
            extracted[label] = csv_path
    return extracted
