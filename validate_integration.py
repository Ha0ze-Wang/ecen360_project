"""Reconcile integrated analysis views against their cleaned source tables."""

import reprlib

import pandas as pd

from derive_doses import DOSE_DERIVED_COLUMNS
from integrate_tables import OUTCOME_CODES, SEQUENCE_COLUMNS, TABLES


DERIVED_COLUMNS = {
    "DEMO_OUTC": ["n_outcome_rows", "n_outcomes", "outcome_codes"]
    + [f"outc_{code}" for code in OUTCOME_CODES],
    "DRUG_THER_INDI": [
        "drug_row_id", "n_therapy_rows", "n_indication_rows",
        "n_indications", "indication_terms",
    ] + list(DOSE_DERIVED_COLUMNS),
    "REPORT_ANALYSIS": ["n_outcome_rows", "n_outcomes", "outcome_codes"]
    + [f"outc_{code}" for code in OUTCOME_CODES]
    + [
        "n_drug_rows", "n_drugs", "n_suspect_drugs",
        "n_reaction_rows", "n_reactions", "n_therapy_rows",
        "n_indication_rows", "n_indications", "n_rpsr_rows",
        "n_rpsr_codes", "rpsr_codes",
    ],
}
ROW_COUNT_TOTALS = {
    "n_drug_rows": "DRUG", "n_reaction_rows": "REAC",
    "n_therapy_rows": "THER", "n_indication_rows": "INDI",
    "n_rpsr_rows": "RPSR",
}
DISTINCT_SOURCES = {
    "n_drugs": ("DRUG", "drug_seq"),
    "n_reactions": ("REAC", "pt"),
    "n_indications": ("INDI", "indi_pt"),
    "n_rpsr_codes": ("RPSR", "rpsr_cod"),
}


def _record(records, category, check, target, source, expected, observed):
    """Append one reconciliation outcome with a derived pass or fail status."""
    status = "PASS" if expected == observed else "FAIL"
    records.append({
        "Category": category, "Check": check,
        "Target Table": target, "Source Table": source,
        "Expected": expected, "Observed": observed, "Status": status,
    })


def _check_columns(records, source_tables, integrated_tables):
    """Confirm original headers survive and only known derived columns are added."""
    for view, source in [
        ("DEMO_OUTC", "DEMO"), ("REPORT_ANALYSIS", "DEMO"),
        ("DRUG_THER_INDI", "DRUG"),
    ]:
        source_columns = list(source_tables[source].columns)
        view_columns = list(integrated_tables[view].columns)
        preserved = [column for column in source_columns if column in view_columns]
        _record(
            records, "Columns", "Original headers preserved", view, source,
            len(source_columns), len(preserved),
        )
        extra = [column for column in view_columns if column not in source_columns]
        unexpected = sorted(set(extra) - set(DERIVED_COLUMNS[view]))
        _record(
            records, "Columns", "Only known derived columns added", view, source,
            [], unexpected,
        )
        suffixed = sorted(c for c in view_columns if c.endswith("_x") or c.endswith("_y"))
        _record(
            records, "Columns", "No merge-suffix collisions", view, source,
            [], suffixed,
        )
    for view in ("REAC", "RPSR"):
        _record(
            records, "Columns", "Pass-through headers identical", view, view,
            list(source_tables[view].columns), list(integrated_tables[view].columns),
        )


def _check_row_conservation(records, source_tables, integrated_tables):
    """Confirm integration conserves report and drug source-row counts exactly."""
    for view in ("DEMO_OUTC", "REPORT_ANALYSIS"):
        _record(
            records, "Rows", "Report rows conserved", view, "DEMO",
            len(source_tables["DEMO"]), len(integrated_tables[view]),
        )
    _record(
        records, "Rows", "Drug source rows conserved", "DRUG_THER_INDI", "DRUG",
        len(source_tables["DRUG"]), len(integrated_tables["DRUG_THER_INDI"]),
    )
    for view in ("REAC", "RPSR"):
        identical = integrated_tables[view].equals(source_tables[view])
        _record(
            records, "Rows", "Pass-through table identical", view, view,
            True, bool(identical),
        )


def _check_aggregates(records, source_tables, integrated_tables):
    """Confirm report-level count sums tie back to source-table row totals."""
    report = integrated_tables["REPORT_ANALYSIS"]
    for column, source in ROW_COUNT_TOTALS.items():
        _record(
            records, "Aggregates", f"{column} sum ties to source", "REPORT_ANALYSIS", source,
            len(source_tables[source]), int(report[column].sum()),
        )
    _record(
        records, "Aggregates", "n_outcome_rows sum ties to source",
        "REPORT_ANALYSIS", "OUTC", len(source_tables["OUTC"]),
        int(report["n_outcome_rows"].sum()),
    )


def _check_keys(records, source_tables, integrated_tables):
    """Confirm report identity, uniqueness, and the drug-row bijection."""
    demo_ids = set(source_tables["DEMO"]["primaryid"])
    for view in ("DEMO_OUTC", "REPORT_ANALYSIS"):
        frame = integrated_tables[view]
        _record(
            records, "Keys", "primaryid set matches DEMO", view, "DEMO",
            demo_ids, set(frame["primaryid"]),
        )
        _record(
            records, "Keys", "primaryid unique", view, "DEMO",
            True, bool(frame["primaryid"].is_unique),
        )
    drug_view = integrated_tables["DRUG_THER_INDI"]
    expected_ids = list(range(len(source_tables["DRUG"])))
    _record(
        records, "Keys", "drug_row_id is a 0..n-1 bijection", "DRUG_THER_INDI", "DRUG",
        expected_ids, sorted(drug_view["drug_row_id"].tolist()),
    )


def _check_distinct_values(records, source_tables, integrated_tables):
    """Recompute distinct-value counts independently and compare them per report."""
    report = integrated_tables["REPORT_ANALYSIS"].set_index("primaryid")
    for column, (source, term) in DISTINCT_SOURCES.items():
        frame = source_tables[source]
        recomputed = (
            frame.dropna(subset=[term])
            .groupby("primaryid", sort=False, observed=True)[term]
            .nunique()
            .reindex(report.index, fill_value=0)
            .astype("int64")
        )
        observed = report[column].astype("int64")
        mismatches = int((recomputed != observed).sum())
        _record(
            records, "Distinct Values", f"{column} matches source nunique",
            "REPORT_ANALYSIS", source, 0, mismatches,
        )
    drug = source_tables["DRUG"]
    suspect = (
        drug.loc[drug["role_cod"].isin(["PS", "SS"])]
        .groupby("primaryid", sort=False, observed=True)["drug_seq"]
        .nunique()
        .reindex(report.index, fill_value=0)
        .astype("int64")
    )
    observed = report["n_suspect_drugs"].astype("int64")
    _record(
        records, "Distinct Values", "n_suspect_drugs matches source nunique",
        "REPORT_ANALYSIS", "DRUG", 0, int((suspect != observed).sum()),
    )
    outc = source_tables["OUTC"]
    outcomes = (
        outc.loc[outc["outc_cod"].isin(OUTCOME_CODES)]
        .groupby("primaryid", sort=False, observed=True)["outc_cod"]
        .nunique()
        .reindex(report.index, fill_value=0)
        .astype("int64")
    )
    observed = report["n_outcomes"].astype("int64")
    _record(
        records, "Distinct Values", "n_outcomes matches source nunique",
        "REPORT_ANALYSIS", "OUTC", 0, int((outcomes != observed).sum()),
    )


def _check_null_counts(records, source_tables, integrated_tables):
    """Confirm left joins leave preserved original cells and their nulls unchanged."""
    for view, source in [("DEMO_OUTC", "DEMO"), ("DRUG_THER_INDI", "DRUG")]:
        source_frame = source_tables[source]
        view_frame = integrated_tables[view]
        mismatches = sorted(
            column for column in source_frame.columns
            if column in view_frame.columns
            and int(view_frame[column].isna().sum()) != int(source_frame[column].isna().sum())
        )
        _record(
            records, "Null Counts", "Preserved column null counts unchanged",
            view, source, [], mismatches,
        )


def validate_integration(
    source_tables: dict[str, pd.DataFrame],
    integrated_tables: dict[str, pd.DataFrame],
    join_audit: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return a per-check audit reconciling integrated views with source tables.

    Collects column, row-conservation, aggregate, key, distinct-value, and
    null-count checks without modifying either input. The optional join audit
    confirms that every recorded left join preserved its left-table row count.
    Each row carries an Expected and Observed value and a PASS or FAIL status.
    """
    for name in TABLES:
        if name not in source_tables:
            raise ValueError(f"Missing source table: {name}")
    for name in ("DEMO_OUTC", "DRUG_THER_INDI", "REAC", "RPSR", "REPORT_ANALYSIS"):
        if name not in integrated_tables:
            raise ValueError(f"Missing integrated view: {name}")
    records: list[dict] = []
    _check_columns(records, source_tables, integrated_tables)
    _check_row_conservation(records, source_tables, integrated_tables)
    _check_aggregates(records, source_tables, integrated_tables)
    _check_keys(records, source_tables, integrated_tables)
    _check_distinct_values(records, source_tables, integrated_tables)
    _check_null_counts(records, source_tables, integrated_tables)
    if join_audit is not None:
        unequal = int(join_audit["Left Rows"].ne(join_audit["Output Rows"]).sum())
        _record(
            records, "Joins", "Every join preserves left rows", "REPORT_ANALYSIS",
            "integration_joins", 0, unequal,
        )
    return pd.DataFrame.from_records(records)


def assert_integration_valid(audit: pd.DataFrame) -> None:
    """Raise a descriptive ValueError listing any failed reconciliation checks."""
    failures = audit.loc[audit["Status"].ne("PASS")]
    if not failures.empty:
        examples = failures[["Category", "Check", "Target Table"]].to_dict("records")
        for example, (_, failure) in zip(examples, failures.iterrows()):
            for field in ("Expected", "Observed"):
                example[field] = reprlib.repr(failure[field])
        raise ValueError(f"Integration validation failed: {examples}")
