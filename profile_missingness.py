"""Profile column types and missing values, and export per-table CSVs."""

from pathlib import Path

import pandas as pd


def profile_missingness(stacked_tables: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Profile each column of existing tables without loading or stacking data.

    Return one profile DataFrame per table. Missing percentages are rounded
    to four decimal places; tables with zero rows have zero counts and 0%.
    Input DataFrames are unchanged. Use normalized tables so unknown codes
    are included in the missing-value counts.
    """
    profiles = {}
    for table_name, df in stacked_tables.items():
        total = len(df)
        missing = df.isna().sum()
        missing_pct = (missing / total * 100.0) if total else missing.astype(float)
        profiles[table_name] = pd.DataFrame({
            "Table": table_name,
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str).to_numpy(),
            "Non-Null Count": (total - missing).to_numpy(),
            "Missing Count": missing.to_numpy(),
            "Missing %": missing_pct.round(4).to_numpy(),
        })
    return profiles


def write_profiles_to_csv(
    profiles: dict[str, pd.DataFrame], output_dir: str | Path = "missingness_profiles"
) -> dict[str, Path]:
    """Write each profile to <table>_missingness.csv and return its path.

    Create the output directory when needed. Re-running replaces existing
    profile CSVs; the supplied profiles are unchanged.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_paths = {}
    for table_name, profile in profiles.items():
        csv_path = output_dir / f"{table_name}_missingness.csv"
        profile.to_csv(csv_path, index=False)
        csv_paths[table_name] = csv_path
    return csv_paths
