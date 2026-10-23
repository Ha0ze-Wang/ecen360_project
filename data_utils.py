"""Optional utilities for filtering FDA AEMS report data."""

from pathlib import Path

import pandas as pd


def drop_deleted_caseids(
    demo: pd.DataFrame, datasets_dir: str | Path = "Datasets"
) -> pd.DataFrame:
    """Return a copy excluding case IDs listed in the FDA deletion files.

    Read the four quarters in chronological order (2024 Q3 through 2025 Q2).
    The input DataFrame is unchanged; all versions of a listed case are removed.
    """
    quarter_files = (
        ("Q3", "24Q3"),
        ("Q4", "24Q4"),
        ("Q1", "25Q1"),
        ("Q2", "25Q2"),
    )
    deleted_caseids = set()
    for folder, quarter in quarter_files:
        delete_path = Path(datasets_dir) / folder / "Deleted" / f"DELETE{quarter}.txt"
        ids = pd.read_csv(delete_path, header=None).iloc[:, 0]
        deleted_caseids.update(
            pd.to_numeric(ids, errors="coerce").dropna().astype("int64")
        )

    return demo.loc[~demo["caseid"].isin(deleted_caseids)].copy()
