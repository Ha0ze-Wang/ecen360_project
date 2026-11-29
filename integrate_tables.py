"""Build report and drug analysis views from cleaned FDA AEMS tables."""

import pandas as pd

from validate_values import _AGE_FACTORS


OUTCOME_CODES = ("DE", "LT", "HO", "DS", "CA", "RI", "OT")
TABLES = ("DEMO", "DRUG", "REAC", "OUTC", "THER", "INDI", "RPSR")
SEQUENCE_COLUMNS = {"DRUG": "drug_seq", "THER": "dsg_drug_seq", "INDI": "indi_drug_seq"}


def _require_columns(tables: dict[str, pd.DataFrame], values: bool = False) -> None:
    """Require all seven source schemas before assessing or integrating them."""
    value_columns = {
        "DEMO": ["age", "age_cod"], "DRUG": ["role_cod", "route"], "REAC": ["pt"], "OUTC": ["outc_cod"],
        "INDI": ["indi_pt"], "RPSR": ["rpsr_cod"],
    }
    for name in TABLES:
        if name not in tables:
            raise ValueError(f"Missing source table: {name}")
        required = ["primaryid", "caseid"]
        if name in SEQUENCE_COLUMNS:
            required.append(SEQUENCE_COLUMNS[name])
        if values:
            required.extend(value_columns.get(name, []))
        missing = sorted(set(required) - set(tables[name].columns))
        if missing:
            raise ValueError(f"{name}: missing required columns {missing}")


def _membership(
    child: pd.DataFrame, parent: pd.DataFrame,
    child_keys: list[str], parent_keys: list[str],
) -> pd.Series:
    """Match complete keys without allowing pandas to match null keys."""
    complete = child[child_keys].notna().all(axis=1)
    valid_parent = parent.loc[parent[parent_keys].notna().all(axis=1), parent_keys]
    if len(child_keys) == 1:
        matches = child[child_keys[0]].isin(valid_parent[parent_keys[0]])
    else:
        parent_index = pd.MultiIndex.from_frame(valid_parent).unique()
        matches = pd.Series(
            pd.MultiIndex.from_frame(child[child_keys]).isin(parent_index),
            index=child.index,
        )
    return complete & matches


def assess_join_coverage(tables: dict[str, pd.DataFrame], stage: str) -> pd.DataFrame:
    """Assess report and drug-key coverage without changing or dropping rows.

    Denominators are distinct complete parent keys, even before DEMO duplicate
    cleaning. Repeated DRUG keys are legitimate source multiplicity. Conflicting
    DEMO case mappings are counted and excluded from case-ID comparisons.
    """
    _require_columns(tables)
    demo = tables["DEMO"]
    mappings = demo[["primaryid", "caseid"]].dropna().drop_duplicates()
    ambiguous = mappings["primaryid"].duplicated(keep=False)
    ambiguous_ids = mappings.loc[ambiguous, "primaryid"].nunique()
    case_lookup = mappings.loc[~ambiguous].set_index("primaryid")["caseid"]
    records = []
    relationships = [
        ("DEMO", name, ["primaryid"], ["primaryid"])
        for name in TABLES if name != "DEMO"
    ]
    relationships.extend(
        ("DRUG", name, ["primaryid", "drug_seq"], ["primaryid", SEQUENCE_COLUMNS[name]])
        for name in ("THER", "INDI")
    )
    for parent_name, child_name, parent_keys, child_keys in relationships:
        parent, child = tables[parent_name], tables[child_name]
        matched = _membership(child, parent, child_keys, parent_keys)
        parent_count = len(parent[parent_keys].dropna().drop_duplicates())
        matched_parents = len(child.loc[matched, child_keys].drop_duplicates())
        expected_case = child["primaryid"].map(case_lookup)
        mismatches = (
            expected_case.notna() & child["caseid"].notna()
            & child["caseid"].ne(expected_case)
        )
        repeated_keys = extra_rows = 0
        repeated_examples = "[]"
        if child_name == "DRUG":
            keys = ["primaryid", "drug_seq"]
            repeated = child.duplicated(keys, keep=False)
            repeated_pairs = child.loc[repeated, keys].drop_duplicates()
            repeated_keys = len(repeated_pairs)
            repeated_examples = repeated_pairs.head(5).to_json(orient="records")
            extra_rows = int(child.duplicated(keys).sum())
        records.append({
            "Stage": stage,
            "Relationship": f"{parent_name}->{child_name}",
            "Parent Table": parent_name,
            "Child Table": child_name,
            "Parent Keys": ", ".join(parent_keys),
            "Child Keys": ", ".join(child_keys),
            "Distinct Parent Keys": parent_count,
            "Child Rows": len(child),
            "Matched Child Rows": int(matched.sum()),
            "Unmatched Child Rows": int((~matched).sum()),
            "Missing Key Rows": int(child[child_keys].isna().any(axis=1).sum()),
            "Missing Caseid Rows": int(child["caseid"].isna().sum()),
            "Matched Parent Keys": matched_parents,
            "Coverage %": 100 * matched_parents / parent_count if parent_count else pd.NA,
            "Caseid Mismatch Rows": int(mismatches.sum()),
            "Ambiguous DEMO Primaryids": int(ambiguous_ids),
            "Repeated Drug Keys": repeated_keys,
            "Extra Drug Rows": extra_rows,
            "Repeated Drug Key Examples": repeated_examples,
        })
    return pd.DataFrame.from_records(records)


def _validate_inputs(tables: dict[str, pd.DataFrame], coverage: pd.DataFrame) -> None:
    """Reject unresolved parent keys and inconsistent report or drug links."""
    demo = tables["DEMO"]
    for key in ("primaryid", "caseid"):
        bad = demo[key].isna() | demo[key].duplicated(keep=False)
        if bad.any():
            examples = demo.loc[bad, ["primaryid", "caseid"]].head(5).to_dict("records")
            raise ValueError(
                f"DEMO: {key} must be non-missing and unique; examples: {examples}"
            )
    for name in TABLES:
        frame = tables[name]
        keys = ["primaryid", "caseid"] + ([SEQUENCE_COLUMNS[name]] if name in SEQUENCE_COLUMNS else [])
        bad = frame[keys].isna().any(axis=1)
        if bad.any():
            examples = frame.loc[bad, keys].head(5).to_dict("records")
            raise ValueError(f"{name}: missing join keys; examples: {examples}")
    for _, row in coverage.iterrows():
        parent, child = tables[row["Parent Table"]], tables[row["Child Table"]]
        parent_keys, child_keys = row["Parent Keys"].split(", "), row["Child Keys"].split(", ")
        if row["Unmatched Child Rows"]:
            bad = ~_membership(child, parent, child_keys, parent_keys)
            examples = child.loc[bad, child_keys].head(5).to_dict("records")
            raise ValueError(f"{row['Relationship']}: orphan join keys; examples: {examples}")
        if row["Caseid Mismatch Rows"]:
            expected = child["primaryid"].map(demo.set_index("primaryid")["caseid"])
            bad = child["caseid"].ne(expected)
            examples = child.loc[bad, ["primaryid", "caseid"]].head(5).to_dict("records")
            raise ValueError(f"{row['Relationship']}: conflicting caseid; examples: {examples}")


def _row_summary(frame: pd.DataFrame, keys: list[str], column: str) -> pd.DataFrame:
    """Count source rows per complete key, retaining empty source schemas."""
    return frame.groupby(keys, sort=False, observed=True).size().astype("Int64").rename(column).reset_index()


def _term_summary(
    frame: pd.DataFrame, keys: list[str], term: str,
    row_count: str, term_count: str, terms: str,
) -> pd.DataFrame:
    """Count rows and distinct observed terms, storing sorted tuples per key."""
    result = _row_summary(frame, keys, row_count).set_index(keys)
    distinct = frame[keys + [term]].dropna(subset=[term]).drop_duplicates()
    counts = distinct.groupby(keys, sort=False, observed=True).size()
    result[term_count] = counts.reindex(result.index, fill_value=0).astype("Int64")
    multiple = distinct.duplicated(keys, keep=False)
    singles = distinct.loc[~multiple].set_index(keys)[term].map(lambda value: (value,)).astype(object)
    groups = distinct.loc[multiple].groupby(keys, sort=False, observed=True)[term]
    collections = groups.agg(lambda values: tuple(sorted(values))).astype(object)
    result[terms] = pd.concat([singles, collections]).reindex(result.index).astype(object)
    result[terms] = result[terms].where(result[terms].notna(), pd.NA)
    return result.reset_index()


def _left_join(
    left: pd.DataFrame, right: pd.DataFrame, keys: list[str],
    left_name: str, right_name: str, cardinality: str,
    source_rows: int, records: list[dict],
) -> pd.DataFrame:
    """Perform a cardinality-checked left join and record its measured size."""
    collisions = (set(left.columns) & set(right.columns)) - set(keys)
    if collisions or "_integration_match" in left.columns:
        collisions |= {"_integration_match"} & set(left.columns)
        raise ValueError(f"{left_name}: integration column collision: {sorted(collisions)}")
    result = left.merge(
        right, on=keys, how="left", sort=False, validate=cardinality,
        indicator="_integration_match",
    )
    matched = result["_integration_match"].eq("both")
    records.append({
        "Left Table": left_name,
        "Right Table": right_name,
        "Keys": ", ".join(keys),
        "Join Type": "left",
        "Cardinality": cardinality,
        "Left Rows": len(left),
        "Left Columns": len(left.columns),
        "Right Source Rows": source_rows,
        "Right Rows": len(right),
        "Right Columns": len(right.columns),
        "Output Rows": len(result),
        "Output Columns": len(result.columns) - 1,
        "Matched Left Rows": int(matched.sum()),
        "Unmatched Left Rows": int((~matched).sum()),
    })
    if len(result) != len(left):
        raise ValueError(f"{left_name} + {right_name}: left row count changed")
    return result.drop(columns="_integration_match")


def _fill_counts(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Fill absent source counts with zero without filling observed-value fields."""
    for column in columns:
        frame[column] = frame[column].fillna(0).astype("Int64")
    return frame


def integrate_tables(
    tables: dict[str, pd.DataFrame],
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    """Return five analysis views, a join audit, and surviving-report coverage.

    Inputs must already have report/version and invalid-field cleaning applied.
    Every source DRUG row survives, including repeated report/sequence keys.
    REAC and RPSR are passed through; original THER/INDI/OUTC remain in tables.
    Collections contain distinct observed strings; no-match collections and
    outcome indicators remain missing. All outputs and audits stay in memory.
    """
    _require_columns(tables, values=True)
    coverage = assess_join_coverage(tables, "surviving_reports")
    _validate_inputs(tables, coverage)
    demo, drug, outc = (tables[name] for name in ("DEMO", "DRUG", "OUTC"))
    if "age_years" in demo.columns:
        raise ValueError("DEMO: integration column collision: age_years")
    numbers = pd.to_numeric(demo["age"], errors="coerce")
    years = numbers * demo["age_cod"].str.upper().map(_AGE_FACTORS)
    demo = demo.assign(age_years=years.astype("Float64"))
    records = []
    valid_outc = outc[["primaryid", "outc_cod"]].assign(
        outc_cod=outc["outc_cod"].where(outc["outc_cod"].isin(OUTCOME_CODES))
    )
    outcomes = _term_summary(
        valid_outc, ["primaryid"], "outc_cod",
        "n_outcome_rows", "n_outcomes", "outcome_codes",
    )
    for code in OUTCOME_CODES:
        present = valid_outc.loc[valid_outc["outc_cod"].eq(code), "primaryid"]
        outcomes[f"outc_{code}"] = (
            outcomes["primaryid"].isin(present).astype("boolean")
            .mask(outcomes["n_outcomes"].eq(0), pd.NA)
        )
    outcomes["target_DE_HO"] = (
        (outcomes["outc_DE"] | outcomes["outc_HO"]).astype("Int64")
        .mask(outcomes["n_outcomes"].eq(0), pd.NA)
    )
    demo_outc = _left_join(
        demo, outcomes, ["primaryid"], "DEMO", "OUTC_SUMMARY",
        "one_to_one", len(outc), records,
    )
    _fill_counts(demo_outc, ["n_outcome_rows", "n_outcomes"])
    demo_outc["outcome_codes"] = demo_outc["outcome_codes"].where(demo_outc["outcome_codes"].notna(), pd.NA)

    therapy = _row_summary(
        tables["THER"], ["primaryid", "dsg_drug_seq"], "n_therapy_rows",
    ).rename(columns={"dsg_drug_seq": "drug_seq"})
    indications = _term_summary(
        tables["INDI"], ["primaryid", "indi_drug_seq"], "indi_pt",
        "n_indication_rows", "n_indications", "indication_terms",
    ).rename(columns={"indi_drug_seq": "drug_seq"})
    if "drug_row_id" in drug.columns:
        raise ValueError("DRUG: integration column collision: drug_row_id")
    drug_view = drug.assign(drug_row_id=pd.RangeIndex(len(drug)))
    drug_view = _left_join(
        drug_view, therapy, ["primaryid", "drug_seq"], "DRUG", "THER_SUMMARY",
        "many_to_one", len(tables["THER"]), records,
    )
    drug_view = _left_join(
        drug_view, indications, ["primaryid", "drug_seq"], "DRUG_THER", "INDI_SUMMARY",
        "many_to_one", len(tables["INDI"]), records,
    )
    _fill_counts(drug_view, ["n_therapy_rows", "n_indication_rows", "n_indications"])
    drug_view["indication_terms"] = drug_view["indication_terms"].where(drug_view["indication_terms"].notna(), pd.NA)

    drug_summary = drug.groupby("primaryid", sort=False, observed=True).agg(
        n_drug_rows=("drug_seq", "size"), n_drugs=("drug_seq", "nunique"),
    )
    suspect = (
        drug.loc[drug["role_cod"].isin(["PS", "SS"])]
        .groupby("primaryid", sort=False, observed=True)["drug_seq"].nunique()
    )
    drug_summary["n_suspect_drugs"] = suspect.reindex(drug_summary.index, fill_value=0)
    reaction_summary = tables["REAC"].groupby("primaryid", sort=False, observed=True).agg(
        n_reaction_rows=("pt", "size"), n_reactions=("pt", "nunique"),
    ).reset_index()
    indication_summary = tables["INDI"].groupby("primaryid", sort=False, observed=True).agg(
        n_indication_rows=("indi_pt", "size"), n_indications=("indi_pt", "nunique"),
    ).reset_index()
    source_summary = _term_summary(
        tables["RPSR"], ["primaryid"], "rpsr_cod",
        "n_rpsr_rows", "n_rpsr_codes", "rpsr_codes",
    )
    summaries = [
        ("DRUG", drug_summary.reset_index(), ["n_drug_rows", "n_drugs", "n_suspect_drugs"]),
        ("REAC", reaction_summary, ["n_reaction_rows", "n_reactions"]),
        ("THER", _row_summary(tables["THER"], ["primaryid"], "n_therapy_rows"), ["n_therapy_rows"]),
        ("INDI", indication_summary, ["n_indication_rows", "n_indications"]),
        ("RPSR", source_summary, ["n_rpsr_rows", "n_rpsr_codes"]),
    ]
    report = demo_outc.copy()
    for name, summary, count_columns in summaries:
        report = _left_join(
            report, summary, ["primaryid"], "REPORT_ANALYSIS", f"{name}_REPORT_SUMMARY",
            "one_to_one", len(tables[name]), records,
        )
        _fill_counts(report, count_columns)
    route_summary = _term_summary(
        drug, ["primaryid"], "route", "n_route_rows", "n_route_codes", "route_codes",
    )
    report = _left_join(
        report, route_summary, ["primaryid"], "REPORT_ANALYSIS", "DRUG_ROUTE_SUMMARY",
        "one_to_one", len(drug), records,
    )
    _fill_counts(report, ["n_route_rows", "n_route_codes"])
    report["route_codes"] = report["route_codes"].where(report["route_codes"].notna(), pd.NA)
    report["rpsr_codes"] = report["rpsr_codes"].where(report["rpsr_codes"].notna(), pd.NA)
    views = {
        "DEMO_OUTC": demo_outc, "DRUG_THER_INDI": drug_view,
        "REAC": tables["REAC"], "RPSR": tables["RPSR"], "REPORT_ANALYSIS": report,
    }
    return views, pd.DataFrame.from_records(records), coverage
