"""Assess FDA-defined value domains and clear invalid fields with an audit."""

import numpy as np
import pandas as pd

from normalize_unknowns import DATE_COLUMNS


SNAPSHOT_DATE = "2025-06-30"
EARLIEST_REVIEW_DATE = "1900-01-01"
AGE_REVIEW_LIMIT_YEARS = 120

CODE_DOMAINS = {
    "DEMO": {
        "i_f_code": {"I", "F"},
        "rept_cod": {"EXP", "PER", "DIR", "5DAY", "30DAY"},
        "sex": {"M", "F"}, "e_sub": {"Y", "N"}, "to_mfr": {"Y", "N"},
        "age_cod": {"DEC", "YR", "MON", "WK", "DY", "HR"},
        "age_grp": {"N", "I", "C", "T", "A", "E"},
        "wt_cod": {"KG", "LBS", "GMS"},
        "occp_cod": {"MD", "PH", "OT", "HP", "LW", "CN"},
    },
    "DRUG": {
        "role_cod": {"PS", "SS", "C", "I", "DN"},
        "val_vbm": {"1", "2"},
        "dechal": {"Y", "N", "D"}, "rechal": {"Y", "N", "D"},
    },
    "OUTC": {"outc_cod": {"DE", "LT", "HO", "DS", "CA", "RI", "OT"}},
    "RPSR": {"rpsr_cod": {"FGN", "SDY", "LIT", "CSM", "HP", "UF", "CR", "DT", "OTH"}},
    "THER": {"dur_cod": {"YR", "MON", "WK", "DAY", "HR", "MIN", "SEC"}},
}

_NUMERIC_FIELDS = {"DEMO": {"age": "age_cod", "wt": "wt_cod"}, "THER": {"dur": "dur_cod"}}
_AGE_FACTORS = {"DEC": 10, "YR": 1, "MON": 1 / 12, "WK": 7 / 365.25, "DY": 1 / 365.25, "HR": 1 / 8766}
_SCIENTIFIC_NOTATION = r"[0-9]+(?:\.[0-9]+)?[eE][+-]?[0-9]+"
_PROTECTED_COLUMNS = {"primaryid", "caseid", "caseversion", "drug_seq", "dsg_drug_seq", "indi_drug_seq"}
_ASCII_SOURCE = "Bundled ASC_NTS.pdf, sections D-F (2022/2025 revisions)"
_PROJECT_SOURCE = "Project review policy; not an FDA acceptance limit"
_SUMMARY_COLUMNS = [
    "Table", "Rule", "Column", "Related Column", "Severity", "Action", "Total Rows",
    "Assessed Rows", "Passed Rows", "Flagged Rows", "Unique primaryids", "Flagged %",
    "Missing Inputs", "Invalid Inputs", "Indeterminate", "Decision", "Reason", "Source",
]
_FINDING_COLUMNS = [
    "Table", "Rule", "Column", "Related Column", "Row Position", "Source Index",
    "primaryid", "caseid", "Original Value", "Related Value", "Severity", "Action",
    "Decision", "Reason", "Source",
]
_LOG_COLUMNS = [
    "Table", "Step", "Metric", "Before", "After", "Removed", "Cells Cleared",
    "Rows Flagged", "Rule", "Decision", "Reason", "Source",
]


def _rule(table, column, check, reason, source, action="clear", related="") -> dict:
    """Describe one field-level decision independently of the input data."""
    return {
        "Table": table, "Column": column, "Related Column": related, "Check": check,
        "Rule": f"{table}.{column}.{check}",
        "Severity": "invalid" if action == "clear" else "review", "Action": action,
        "Decision": "Set affected field to missing; retain row" if action == "clear" else "Retain value and flag for review",
        "Reason": reason, "Source": source,
    }


def _rules(snapshot_date: str) -> list[dict]:
    """Build the release-aware domain rules and explicit project review rules."""
    rules = []
    for table, domains in CODE_DOMAINS.items():
        for column, domain in domains.items():
            source = _ASCII_SOURCE
            if column == "occp_cod":
                source += "; DEMO25Q2.pdf confirms HP alongside documented OT"
            if column == "role_cod":
                source += "; January 2025 revision adds DN from 2024Q4"
            rules.append(_rule(table, column, "domain", "Accepted codes: " + ", ".join(sorted(domain)), source))
    for table, fields in _NUMERIC_FIELDS.items():
        for column, unit in fields.items():
            relation = "positive" if column == "wt" else "non-negative"
            rules.append(_rule(
                table, column, "numeric", f"Observed values must be finite and {relation}; zero age/duration is valid.",
                _ASCII_SOURCE + "; FAQs question 51; basic numeric semantics",
            ))
            rules.append(_rule(
                table, column, "unit_unavailable", "An observed numeric value has no usable unit; do not infer a unit.",
                _ASCII_SOURCE, "review", unit,
            ))
    rules.append(_rule("DRUG", "nda_num", "numeric_identifier", "NDA numbers contain digits; accept integer-like .0 suffixes and review scientific notation separately.", _ASCII_SOURCE))
    rules.append(_rule(
        "DRUG", "nda_num", "scientific_notation", "Scientific notation can reflect float inference, lost leading zeros, or rounded identifiers; retain for raw-source review.",
        "Project ingestion-artifact review; numeric field definition in ASC_NTS section E", "review",
    ))
    rules.append(_rule(
        "DEMO", "age", "above_review_limit", f"Age exceeds {AGE_REVIEW_LIMIT_YEARS} years after documented unit conversion.",
        _PROJECT_SOURCE + "; FAQs question 6 explains large day-based ages", "review", "age_cod",
    ))
    for table, columns in DATE_COLUMNS.items():
        for column in columns:
            rules.append(_rule(
                table, column, "calendar", "Only calendar-valid YYYY, YYYYMM, or YYYYMMDD codes are accepted; year zero is invalid.",
                _ASCII_SOURCE + "; date note on page 11; FAQs question 3",
            ))
            rules.append(_rule(
                table, column, "possible_leading_zero_loss", "A shortened numeric date could have lost leading zeros during ingestion; retain for raw-source review without padding or imputing it.",
                "Project ingestion-artifact review; raw DEMO24Q3 includes 00010101", "review",
            ))
            rules.append(_rule(
                table, column, "before_review_date", f"Every possible date precedes {EARLIEST_REVIEW_DATE}.", _PROJECT_SOURCE, "review",
            ))
            if column != "exp_dt":
                rules.append(_rule(
                    table, column, "after_snapshot", f"Every possible historical date follows the dataset cutoff {snapshot_date}.",
                    _PROJECT_SOURCE, "review",
                ))
    for left in ("init_fda_dt", "event_dt", "mfr_dt", "rept_dt"):
        rules.append(_rule(
            "DEMO", left, "after_fda_dt", f"{left} is definitely after fda_dt; the conflicting field cannot be identified automatically.",
            _PROJECT_SOURCE + "; date meanings from ASC_NTS section D", "review", "fda_dt",
        ))
    rules.append(_rule(
        "THER", "start_dt", "after_end_dt", "Therapy definitely starts after it ends in the same row; retain both dates for review.",
        _PROJECT_SOURCE + "; therapy meanings from ASC_NTS section D", "review", "end_dt",
    ))
    return rules


def _snapshot(value) -> pd.Timestamp:
    """Require a fixed, timezone-naive cutoff for reproducible assessments."""
    result = pd.Timestamp(value)
    if pd.isna(result) or result.tzinfo is not None:
        raise ValueError("snapshot_date must be a non-missing, timezone-naive date.")
    return result.normalize().as_unit("us")


def validation_rule_catalog(snapshot_date: str = SNAPSHOT_DATE) -> pd.DataFrame:
    """Return every rule, its source, and the selected action, including zero-hit rules.

    Closed domains combine the four bundled releases. Dose frequency, dose
    units, free text, countries, and external MedDRA vocabularies are not closed
    domains here. Existing report-key checks remain the ID cleaner's concern.
    """
    cutoff = _snapshot(snapshot_date).date().isoformat()
    return pd.DataFrame(_rules(cutoff)).drop(columns="Check")


def _text(values: pd.Series) -> pd.Series:
    """Create a positional string view without changing the source column."""
    return values.reset_index(drop=True).astype("string").str.strip()


def _number(values: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Parse numeric observations while rejecting infinite values."""
    numbers = pd.to_numeric(values, errors="coerce")
    finite = pd.Series(np.isfinite(numbers.to_numpy(dtype=float, na_value=np.nan)), index=values.index)
    return numbers, finite


def _evaluate(rule: dict, frame: pd.DataFrame, dates: dict, cutoff: pd.Timestamp) -> tuple:
    """Return positional flag, missing, invalid-input, and uncertainty masks."""
    column = rule["Column"]
    check = rule["Check"]
    invalid = pd.Series(False, index=pd.RangeIndex(len(frame)))
    uncertain = invalid.copy()
    if check in {"domain", "numeric_identifier", "scientific_notation", "numeric", "unit_unavailable", "above_review_limit"}:
        values = _text(frame[column])
        missing = values.isna() | values.eq("").fillna(False)
    if check == "domain":
        codes = values.str.upper()
        if column == "val_vbm":
            codes = codes.str.replace(r"^([0-9]+)\.0+$", r"\1", regex=True)
        flagged = ~missing & ~codes.isin(CODE_DOMAINS[rule["Table"]][column])
    elif check == "numeric_identifier":
        flagged = ~missing & ~values.str.fullmatch(r"[0-9]+(?:\.0+)?", na=False) & ~values.str.fullmatch(_SCIENTIFIC_NOTATION, na=False)
    elif check == "scientific_notation":
        flagged = ~missing & values.str.fullmatch(_SCIENTIFIC_NOTATION, na=False)
    elif check in {"numeric", "unit_unavailable", "above_review_limit"}:
        numbers, finite = _number(values)
        valid_number = finite & (numbers.gt(0) if column == "wt" else numbers.ge(0)).fillna(False)
        if check == "numeric":
            flagged = ~missing & ~valid_number
        else:
            units = _text(frame[rule["Related Column"]]).str.upper()
            valid_unit = units.isin(CODE_DOMAINS[rule["Table"]][rule["Related Column"]])
            invalid = ~missing & ~valid_number
            if check == "unit_unavailable":
                flagged = valid_number & ~valid_unit
            else:
                missing |= units.isna() | units.eq("").fillna(False)
                invalid = ~missing & (~valid_number | ~valid_unit)
                years = numbers * units.map(_AGE_FACTORS)
                flagged = ~missing & ~invalid & years.gt(AGE_REVIEW_LIMIT_YEARS).fillna(False)
    else:
        metadata = dates[column].reset_index(drop=True)
        missing = metadata["Status"].eq("missing")
        invalid = metadata["Status"].eq("invalid")
        earliest, latest = metadata["Earliest"], metadata["Latest"]
        if check == "calendar":
            possible_zero_loss = metadata["Possible Leading Zero Loss"]
            flagged = invalid & ~possible_zero_loss
            invalid = possible_zero_loss.copy()
        elif check == "possible_leading_zero_loss":
            flagged = metadata["Possible Leading Zero Loss"].copy()
            invalid = invalid & ~flagged
        elif check == "before_review_date":
            boundary = pd.Timestamp(EARLIEST_REVIEW_DATE)
            flagged = latest.lt(boundary)
            uncertain = earliest.lt(boundary) & latest.ge(boundary)
        elif check == "after_snapshot":
            flagged = earliest.gt(cutoff)
            uncertain = earliest.le(cutoff) & latest.gt(cutoff)
        else:
            other = dates[rule["Related Column"]].reset_index(drop=True)
            missing |= other["Status"].eq("missing")
            invalid = ~missing & (invalid | other["Status"].eq("invalid"))
            available = ~missing & ~invalid
            flagged = available & earliest.gt(other["Latest"])
            passed = available & latest.le(other["Earliest"])
            uncertain = available & ~flagged & ~passed
    return flagged.fillna(False), missing, invalid, uncertain


def assess_invalid_values(
    tables: dict[str, pd.DataFrame], date_metadata: dict[str, dict[str, pd.DataFrame]],
    *, snapshot_date: str = SNAPSHOT_DATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assess normalized tables without removing rows or changing source values.

    Return per-rule counts and row-level findings. Missing inputs, malformed
    date inputs, and overlapping date ranges are counted separately. Row
    positions identify findings even with duplicate indexes or repeated IDs.
    Metadata must describe these exact frames; rebuild it after ID cleaning.
    """
    cutoff = _snapshot(snapshot_date)
    summaries, findings = [], []
    for table, df in tables.items():
        for column in DATE_COLUMNS.get(table, ()):
            if column in df.columns:
                metadata = date_metadata.get(table, {}).get(column)
                if metadata is None or len(metadata) != len(df) or not metadata.index.equals(df.index):
                    raise ValueError(f"Date metadata for {table}.{column} must align with the assessed frame.")
    for rule in _rules(cutoff.date().isoformat()):
        table, column, related = rule["Table"], rule["Column"], rule["Related Column"]
        if table not in tables or column not in tables[table].columns:
            continue
        frame = tables[table]
        if related and related not in frame.columns:
            continue
        flagged, missing, invalid, uncertain = _evaluate(rule, frame, date_metadata.get(table, {}), cutoff)
        positions = np.flatnonzero(flagged.to_numpy(dtype=bool))
        matched = frame.iloc[positions]
        assessed = int((~missing & ~invalid).sum())
        common = {key: rule[key] for key in ["Table", "Rule", "Column", "Related Column", "Severity", "Action", "Decision", "Reason", "Source"]}
        summaries.append({
            **common, "Total Rows": len(frame), "Assessed Rows": assessed,
            "Passed Rows": assessed - len(positions) - int(uncertain.sum()),
            "Flagged Rows": len(positions),
            "Unique primaryids": int(matched["primaryid"].nunique()) if "primaryid" in matched else 0,
            "Flagged %": round(len(positions) / assessed * 100, 4) if assessed else 0.0,
            "Missing Inputs": int(missing.sum()), "Invalid Inputs": int(invalid.sum()),
            "Indeterminate": int(uncertain.sum()),
        })
        if len(positions):
            findings.append(pd.DataFrame({
                **common, "Row Position": positions, "Source Index": matched.index.map(str),
                "primaryid": matched["primaryid"].array if "primaryid" in matched else pd.NA,
                "caseid": matched["caseid"].array if "caseid" in matched else pd.NA,
                "Original Value": matched[column].array,
                "Related Value": matched[related].array if related else pd.NA,
            }))
    summary = pd.DataFrame(summaries, columns=_SUMMARY_COLUMNS)
    detail = pd.concat(findings, ignore_index=True)[_FINDING_COLUMNS] if findings else pd.DataFrame(columns=_FINDING_COLUMNS)
    return summary, detail


def clean_invalid_values(
    tables: dict[str, pd.DataFrame], findings: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Clear definite invalid non-key fields and record retained review findings.

    Apply findings assessed on these exact frames after report-version
    cleaning. Verify original field values and report IDs before acting, and
    reject stale findings or attempts to clear a key. Preserve every row,
    column, index, valid value, and source frame. Count cells separately from
    rows so multiple violations never inflate the number of cleared cells.
    """
    cleaned = {table: frame.copy() for table, frame in tables.items()}
    if findings.empty:
        return cleaned, pd.DataFrame(columns=_LOG_COLUMNS)
    if not set(_FINDING_COLUMNS).issubset(findings.columns):
        raise ValueError("Findings must come from assess_invalid_values.")
    if not findings["Action"].isin(["clear", "review"]).all():
        raise ValueError("Unknown invalid-value action.")
    for (table, column), group in findings.groupby(["Table", "Column"], sort=False):
        if table not in tables or column not in tables[table]:
            raise ValueError("Findings refer to an unavailable table or column.")
        frame = tables[table]
        positions = pd.to_numeric(group["Row Position"], errors="coerce")
        if not (positions.notna() & positions.ge(0) & positions.lt(len(frame)) & positions.mod(1).eq(0)).all():
            raise ValueError("Findings contain invalid row positions.")
        matched = frame.iloc[positions.astype(int).to_numpy()]
        for field, expected in [(column, "Original Value"), ("primaryid", "primaryid"), ("caseid", "caseid")]:
            if field in matched:
                actual = matched[field].reset_index(drop=True)
                original = group[expected].reset_index(drop=True)
                if not (actual.eq(original) | (actual.isna() & original.isna())).fillna(False).all():
                    raise ValueError("Stale findings do not match the supplied frame; reassess after filtering or editing.")
        if column in _PROTECTED_COLUMNS and group["Action"].eq("clear").any():
            raise ValueError("Invalid-value cleaning cannot clear report or drug-sequence keys.")
    records = []
    cleared = set()
    for (table, rule), group in findings.groupby(["Table", "Rule"], sort=False):
        first = group.iloc[0]
        column, action = first["Column"], first["Action"]
        positions = group["Row Position"].astype(int).unique()
        changed = [pos for pos in positions if (table, column, pos) not in cleared] if action == "clear" else []
        if changed:
            cleaned[table].iloc[changed, cleaned[table].columns.get_loc(column)] = pd.NA
            cleared.update((table, column, pos) for pos in changed)
        count = len(positions)
        records.append({
            "Table": table, "Step": "invalid_values" if action == "clear" else "value_review",
            "Metric": f"Flagged {column} cells" if action == "clear" else "Rows flagged for review",
            "Before": count, "After": count - len(changed), "Removed": 0,
            "Cells Cleared": len(changed), "Rows Flagged": count, "Rule": rule,
            "Decision": first["Decision"], "Reason": first["Reason"], "Source": first["Source"],
        })
    return cleaned, pd.DataFrame(records, columns=_LOG_COLUMNS)
