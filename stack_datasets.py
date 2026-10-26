"""
FDA AEMS Dataset Stacking & Schema Profiler
==========================================
Stacks FDA AEMS ASCII tables (DEMO, DRUG, REAC, OUTC, THER, INDI, RPSR)
across four quarters (2024 Q3 to 2025 Q2) and analyzes column data types
and missing data percentages.
"""

import os
import glob
import pandas as pd

DATASETS_DIR = "Datasets"
QUARTERS = ["Q3", "Q4", "Q1", "Q2"]  # Chronological: 2024Q3, 2024Q4, 2025Q1, 2025Q2
TABLE_TYPES = ["DEMO", "DRUG", "REAC", "OUTC", "THER", "INDI", "RPSR"]


def load_and_stack_table(table_type: str, datasets_dir: str = DATASETS_DIR, quarters: list = QUARTERS) -> pd.DataFrame:
    """
    Load all quarterly ASCII text files for a specific table type and stack them.
    """
    dfs = []
    print(f"[*] Stacking {table_type} tables...")
    for q in quarters:
        ascii_dir = os.path.join(datasets_dir, q, "ASCII")
        matches = glob.glob(os.path.join(ascii_dir, f"{table_type}*.txt"))
        for fpath in matches:
            try:
                df = pd.read_csv(fpath, sep="$", low_memory=False, encoding="utf-8")
            except UnicodeDecodeError:
                df = pd.read_csv(fpath, sep="$", low_memory=False, encoding="latin1")
            dfs.append(df)
            print(f"    - Loaded {os.path.basename(fpath)}: {len(df):,} rows, {len(df.columns)} cols")
            
    stacked_df = pd.concat(dfs, ignore_index=True)
    print(f"    => Total {table_type}: {len(stacked_df):,} rows, {len(stacked_df.columns)} columns\n")
    return stacked_df


def profile_columns(df: pd.DataFrame, table_name: str) -> pd.DataFrame:
    """
    Compute data types, non-null counts, missing counts, and missing percentages.
    """
    total = len(df)
    missing = df.isnull().sum()
    missing_pct = (missing / total) * 100.0 if total > 0 else 0.0

    profile_df = pd.DataFrame({
        "Table": table_name,
        "Column": df.columns,
        "Data Type": [str(d) for d in df.dtypes],
        "Non-Null Count": total - missing.values,
        "Missing Count": missing.values,
        "Missing %": [round(val, 4) for val in missing_pct.values]
    })
    return profile_df


def main():
    stacked_tables = {}
    profiles = []

    for tt in TABLE_TYPES:
        stacked_tables[tt] = load_and_stack_table(tt)
        profile_df = profile_columns(stacked_tables[tt], tt)
        profiles.append(profile_df)

    summary_df = pd.concat(profiles, ignore_index=True)
    summary_csv = "stacked_tables_column_summary.csv"
    summary_df.to_csv(summary_csv, index=False)
    print(f"Saved complete column summary to: {summary_csv}")

    return stacked_tables


if __name__ == "__main__":
    main()
