"""Stack FDA AEMS tables across four quarters and report rows and columns."""

import os
import glob
import pandas as pd

DATASETS_DIR = "Datasets"
QUARTERS = ["Q3", "Q4", "Q1", "Q2"]  # Chronological: 2024Q3, 2024Q4, 2025Q1, 2025Q2
TABLE_TYPES = ["DEMO", "DRUG", "REAC", "OUTC", "THER", "INDI", "RPSR"]


def load_and_stack_table(table_type: str, datasets_dir: str = DATASETS_DIR, quarters: list = QUARTERS) -> pd.DataFrame:
    """
    Load quarterly ASCII text as nullable strings and stack one table type.

    Preserve leading zeros and long numeric identifiers before normalization;
    numeric inference can round identifiers or shorten dates such as 00010101.
    """
    dfs = []
    print(f"[*] Stacking {table_type} tables...")
    for q in quarters:
        ascii_dir = os.path.join(datasets_dir, q, "ASCII")
        matches = glob.glob(os.path.join(ascii_dir, f"{table_type}*.txt"))
        for fpath in matches:
            try:
                df = pd.read_csv(fpath, sep="$", dtype="string", keep_default_na=False, na_values=[""], low_memory=False, encoding="utf-8")
            except UnicodeDecodeError:
                df = pd.read_csv(fpath, sep="$", dtype="string", keep_default_na=False, na_values=[""], low_memory=False, encoding="latin1")
            dfs.append(df)
            print(f"    - Loaded {os.path.basename(fpath)}: {len(df):,} rows, {len(df.columns)} cols")
            
    stacked_df = pd.concat(dfs, ignore_index=True)
    print(f"    => Total {table_type}: {len(stacked_df):,} rows, {len(stacked_df.columns)} columns\n")
    return stacked_df


def main():
    """Return the stacked tables by name, printing each table's dimensions."""
    stacked_tables = {}

    for tt in TABLE_TYPES:
        stacked_tables[tt] = load_and_stack_table(tt)

    return stacked_tables


if __name__ == "__main__":
    main()
