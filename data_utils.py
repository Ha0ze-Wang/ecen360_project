"""Assess and resolve FDA AEMS duplicate reports, deletions, and versions."""

from pathlib import Path

import pandas as pd


def _load_deleted_caseids(datasets_dir: str | Path) -> set[str]:
    """Read the four required DELETE files, ignoring blank/header lines."""
    quarter_files = (
        ("Q3", "24Q3"),
        ("Q4", "24Q4"),
        ("Q1", "25Q1"),
        ("Q2", "25Q2"),
    )
    deleted_caseids = set()
    for folder, quarter in quarter_files:
        delete_path = Path(datasets_dir) / folder / "Deleted" / f"DELETE{quarter}.txt"
        deleted_caseids.update(
            value.strip()
            for value in delete_path.read_text(encoding="utf-8-sig").splitlines()
            if value.strip().isdigit()
        )
    return deleted_caseids


def drop_deleted_caseids(
    demo: pd.DataFrame, datasets_dir: str | Path = "Datasets"
) -> pd.DataFrame:
    """Return a copy excluding every version of FDA-listed case IDs.

    Match normalized string IDs and integer IDs using temporary string views.
    Source values and dtypes are preserved. Missing DELETE files raise normally.
    """
    deleted_caseids = _load_deleted_caseids(datasets_dir)
    caseids = demo["caseid"].astype("string").str.strip()
    return demo.loc[~caseids.isin(deleted_caseids)].copy()


def _duplicate_groups(demo: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Inspect complete repeated rows and collisions between report keys."""
    repeated = demo.loc[demo["primaryid"].duplicated(keep=False)]
    distinct_rows = repeated.drop_duplicates()
    conflicting_ids = distinct_rows.loc[
        distinct_rows["primaryid"].duplicated(keep=False), "primaryid"
    ].drop_duplicates()
    report_keys = demo[["primaryid", "caseid", "caseversion"]].drop_duplicates()
    conflicting_pairs = report_keys.loc[
        report_keys.duplicated(["caseid", "caseversion"], keep=False),
        ["caseid", "caseversion"],
    ].drop_duplicates()
    return repeated, conflicting_ids, conflicting_pairs


def assess_report_versions(
    demo: pd.DataFrame, datasets_dir: str | Path = "Datasets"
) -> pd.DataFrame:
    """Return pre-cleaning duplicate, version, status, and deletion counts.

    All original report rows are assessed, including duplicate copies and older
    versions. Conflicts are counted here for inspection, without removing rows.
    """
    repeated, conflicting_ids, conflicting_pairs = _duplicate_groups(demo)
    repeated_pairs = demo.loc[
        demo.duplicated(["caseid", "caseversion"], keep=False),
        ["caseid", "caseversion"],
    ]
    deleted_caseids = _load_deleted_caseids(datasets_dir)
    deleted_mask = demo["caseid"].astype("string").str.strip().isin(deleted_caseids)
    version_counts = demo.groupby("caseid")["caseversion"].nunique()
    metrics = {
        "DEMO rows": len(demo),
        "Unique primaryids": demo["primaryid"].nunique(),
        "Rows in repeated-primaryid groups": len(repeated),
        "Repeated primaryids": repeated["primaryid"].nunique(),
        "Extra primaryid occurrences": demo["primaryid"].duplicated().sum(),
        "Exact duplicate rows beyond first": repeated.duplicated().sum(),
        "Conflicting primaryid groups": len(conflicting_ids),
        "Rows in repeated case/version groups": len(repeated_pairs),
        "Repeated case/version pairs": len(repeated_pairs.drop_duplicates()),
        "Extra case/version occurrences": demo.duplicated(["caseid", "caseversion"]).sum(),
        "Conflicting case/version pairs": len(conflicting_pairs),
        "Unique cases": demo["caseid"].nunique(),
        "Cases with multiple available versions": version_counts.gt(1).sum(),
        "Initial reports (I)": demo["i_f_code"].eq("I").sum(),
        "Follow-up reports (F)": demo["i_f_code"].eq("F").sum(),
        "Other/missing report status": (~demo["i_f_code"].isin(["I", "F"])).sum(),
        "Unique DELETE caseids": len(deleted_caseids),
        "DELETE caseids matching DEMO": demo.loc[deleted_mask, "caseid"].nunique(),
        "DEMO rows matching DELETE caseids": deleted_mask.sum(),
        "Unique primaryids matching DELETE caseids": demo.loc[deleted_mask, "primaryid"].nunique(),
        "DELETE identifiers matching primaryid": demo["primaryid"].astype("string").isin(deleted_caseids).sum(),
    }
    return pd.DataFrame({"Metric": metrics.keys(), "Count": [int(value) for value in metrics.values()]})


def _record_cleaning_step(
    records: list[dict], table: str, step: str,
    before: pd.DataFrame, after: pd.DataFrame,
) -> None:
    """Record row/ID changes and DEMO report-status counts for one step."""
    before_counts = {"Rows": len(before), "Unique primaryids": before["primaryid"].nunique()}
    after_counts = {"Rows": len(after), "Unique primaryids": after["primaryid"].nunique()}
    if table == "DEMO":
        for code, label in [("I", "Initial reports (I)"), ("F", "Follow-up reports (F)")]:
            before_counts[label] = before["i_f_code"].eq(code).sum()
            after_counts[label] = after["i_f_code"].eq(code).sum()
    for metric, before_count in before_counts.items():
        after_count = after_counts[metric]
        records.append({
            "Table": table, "Step": step, "Metric": metric,
            "Before": int(before_count), "After": int(after_count),
            "Removed": int(before_count - after_count),
        })


def clean_report_versions(
    tables: dict[str, pd.DataFrame], datasets_dir: str | Path = "Datasets"
) -> tuple[dict[str, pd.DataFrame], set[str], pd.DataFrame]:
    """Return cleaned copies, the allowed primaryids, and a stage audit log.

    Resolve identical DEMO copies, exclude FDA-deleted cases, and keep the
    highest numeric caseversion available per case. Conflicting report keys
    require inspection and raise ValueError. Detail tables are filtered only
    by report membership, preserving their legitimate repeated primaryids.
    No input frame is changed and no complete dataset is written to disk.
    """
    demo = tables["DEMO"]
    if demo[["primaryid", "caseid", "caseversion"]].isna().any().any():
        raise ValueError("DEMO report identifiers and caseversion must be non-missing.")
    _, conflicting_ids, conflicting_pairs = _duplicate_groups(demo)
    if len(conflicting_ids):
        raise ValueError(
            "Conflicting DEMO rows share primaryid; inspect before cleaning. "
            f"Examples: {conflicting_ids.head(5).tolist()}"
        )
    if len(conflicting_pairs):
        raise ValueError(
            "Distinct primaryids share a DEMO (caseid, caseversion); inspect before cleaning. "
            f"Examples: {conflicting_pairs.head(5).to_dict('records')}"
        )

    records = []
    unique_reports = demo.drop_duplicates("primaryid", keep="first")
    _record_cleaning_step(records, "DEMO", "identical_duplicates", demo, unique_reports)

    eligible = drop_deleted_caseids(unique_reports, datasets_dir)
    _record_cleaning_step(records, "DEMO", "fda_deletions", unique_reports, eligible)

    versions = pd.to_numeric(eligible["caseversion"], errors="raise")
    valid_versions = versions.notna() & versions.gt(0) & versions.mod(1).eq(0)
    if not valid_versions.fillna(False).all():
        raise ValueError("DEMO caseversion must contain positive integer version numbers.")
    latest_versions = versions.groupby(eligible["caseid"]).transform("max")
    demo_clean = eligible.loc[versions.eq(latest_versions)].copy()
    if demo_clean["caseid"].duplicated().any():
        examples = demo_clean.loc[
            demo_clean["caseid"].duplicated(keep=False), "caseid"
        ].drop_duplicates().head(5).tolist()
        raise ValueError(f"Ambiguous numeric caseversions; inspect these caseids: {examples}")
    _record_cleaning_step(records, "DEMO", "latest_caseversion", eligible, demo_clean)

    # Duplicate-copy removal keeps its ID. Only the final surviving DEMO
    # determines report membership; filtering the original DEMO would restore copies.
    allowed_primaryids = set(demo_clean["primaryid"].astype("string"))
    cleaned_tables = {"DEMO": demo_clean}
    for table, df in tables.items():
        if table == "DEMO":
            continue
        cleaned = df.loc[df["primaryid"].astype("string").isin(allowed_primaryids)].copy()
        cleaned_tables[table] = cleaned
        _record_cleaning_step(records, table, "allowed_primaryids", df, cleaned)

    cleaning_log = pd.DataFrame(
        records, columns=["Table", "Step", "Metric", "Before", "After", "Removed"]
    )
    return cleaned_tables, allowed_primaryids, cleaning_log
