"""Derive auditable dose quantities from verbatim drug descriptions."""

from decimal import Decimal, DecimalException, localcontext
import re

import pandas as pd

from normalize_unknowns import GLOBAL_BLANKS, SENTINELS


DOSE_DERIVED_COLUMNS = (
    "dose_amt_from_vbm", "dose_unit_from_vbm", "dose_basis_from_vbm",
    "dose_parse_status", "dose_parse_rule",
)
PARSED_STATUSES = (
    "parsed_both_missing", "parsed_partial_structured",
    "consistent_with_structured", "review_structured_difference",
)
PARSE_STATUSES = ("missing_verbatim", "unsupported_or_ambiguous") + PARSED_STATUSES
_IDENTIFIERS = ("drug_row_id", "primaryid", "caseid", "drug_seq")
_REQUIRED = _IDENTIFIERS + ("dose_vbm", "dose_amt", "dose_unit")
_UNIT_NAMES = {
    "MG": ("milligram",), "GM": ("g", "gram"),
    "UG": ("mcg", "microgram"), "NG": ("nanogram",),
    "PG": ("picogram",), "KG": ("kilogram",),
    "ML": ("milliliter", "millilitre"), "L": ("liter", "litre"),
    "UL": ("microliter", "microlitre"), "IU": ("international unit",),
    "MEQ": ("milliequivalent",), "MMOL": ("millimole",),
    "MG/KG": ("milligram/kg", "milligrams/kg"), "UG/KG": ("mcg/kg",),
    "MG/M**2": ("mg/m2", "mg/m^2"),
    "UG/M**2": ("mcg/m2", "ug/m2", "mcg/m^2", "ug/m^2"),
    "DF": ("dosage form",),
}
UNIT_ALIASES = {code.lower(): code for code in _UNIT_NAMES}
for _code, _names in _UNIT_NAMES.items():
    for _name in _names:
        UNIT_ALIASES[_name] = _code
        if _name[-1].isalpha() and "/" not in _name and _name not in {"g", "mcg"}:
            UNIT_ALIASES[_name + "s"] = _code

FREQUENCY_ALIASES = {
    code.lower(): code for code in (
        "1X", "BID", "BIW", "HS", "PRN", "Q12H", "Q2H", "Q3H", "Q3W",
        "Q4H", "Q5H", "Q6H", "Q8H", "Q24H", "QD", "QH", "QID", "QM",
        "QOD", "QOW", "QW", "TID", "TIW",
    )
}
FREQUENCY_ALIASES.update({
    "daily": "QD", "every day": "QD", "once a day": "QD", "once daily": "QD",
    "1/day": "QD", "1x/day": "QD", "1d": "QD",
    "twice a day": "BID", "two times a day": "BID", "twice daily": "BID",
    "three times a day": "TID", "four times a day": "QID",
    "weekly": "QW", "once a week": "QW", "1/week": "QW",
    "monthly": "QM", "every other day": "QOD",
})
UNKNOWN_FREQUENCIES = {
    "unk", "unknown", "unknown freq", "unknown freq.",
    "unknown frequency", "not specified",
}
_SCALES = {
    "KG": ("mass", "1000"), "GM": ("mass", "1"), "MG": ("mass", ".001"),
    "UG": ("mass", ".000001"), "NG": ("mass", ".000000001"),
    "PG": ("mass", ".000000000001"), "L": ("volume", "1"),
    "ML": ("volume", ".001"), "UL": ("volume", ".000001"),
    "MG/KG": ("mass_per_kg", ".001"), "UG/KG": ("mass_per_kg", ".000001"),
    "MG/M**2": ("mass_per_m2", ".001"), "UG/M**2": ("mass_per_m2", ".000001"),
}
_RULES = {
    "scalar_unit_v1": "One positive decimal amount and one explicit unit; dose basis unspecified.",
    "scalar_unit_frequency_v1": "One positive decimal amount and explicit unit, followed by one recognized or unknown frequency after a comma.",
}
_REASONS = {
    "missing_verbatim": "Description is absent or matches a current unknown-value code.",
    "unsupported_frequency": "Comma suffix is not one recognized frequency or unknown-frequency marker.",
    "unsupported_dose_expression": "Description is not one complete scalar dose with an explicit supported unit; ranges, concentrations, strengths, and multiple doses are excluded.",
    "nonpositive_amount": "Zero or negative amounts are retained in the source for review, without derivation.",
    "parsed": "Quantity is explicitly present in the verbatim description; no clinical dose inference was made.",
}
_EXPRESSION = re.compile(
    r"([0-9]+(?:\.[0-9]+)?|\.[0-9]+)\s*("
    + "|".join(re.escape(alias) for alias in sorted(UNIT_ALIASES, key=len, reverse=True))
    + r")"
)


def _text(value: str) -> str:
    """Normalize comparison text without modifying reported strings."""
    return re.sub(r"\s+", " ", value.strip().casefold()).replace("µ", "u").replace("μ", "u")


def _decimal_text(value: str) -> str | None:
    """Canonicalize finite decimals without rounding or scientific notation."""
    if re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", value) is None:
        return None
    try:
        number = Decimal(value)
    except DecimalException:
        return None
    if not number.is_finite() or abs(number.adjusted()) > 1000:
        return None
    result = format(number, "f")
    return result.rstrip("0").rstrip(".") if "." in result else result


def _parse_description(text: str, missing_codes: set[str]) -> tuple:
    """Extract only complete, unambiguous scalar descriptions."""
    if text in missing_codes:
        return None, None, None, None, "missing_verbatim"
    head, separator, suffix = text.partition(",")
    suffix = suffix.strip()
    if separator and suffix not in FREQUENCY_ALIASES and suffix not in UNKNOWN_FREQUENCIES:
        return None, None, None, None, "unsupported_frequency"
    match = _EXPRESSION.fullmatch(head.strip())
    if match is None:
        return None, None, None, None, "unsupported_dose_expression"
    amount = _decimal_text(match[1])
    if amount is None or Decimal(amount) <= 0:
        return None, None, None, None, "nonpositive_amount"
    basis = "per_administration" if separator and suffix in FREQUENCY_ALIASES else "unspecified"
    rule = "scalar_unit_frequency_v1" if separator else "scalar_unit_v1"
    return amount, UNIT_ALIASES[match[2]], basis, rule, "parsed"


def _source_values(values: pd.Series, column: str) -> pd.Series:
    """Interpret current missing codes on a temporary source-field projection."""
    codes = {_text(value) for value in GLOBAL_BLANKS | SENTINELS.get(column, set())}
    unique = values.dropna().unique()
    lookup = {value: None if _text(value) in codes else value.strip() for value in unique}
    return values.map(lookup).astype("string")


def _equivalent(left_amount: str, left_unit: str, right_amount: str, right_unit: str) -> bool:
    """Compare exact quantities within compatible mass or volume dimensions."""
    if left_unit not in _SCALES or right_unit not in _SCALES:
        return False
    left_kind, left_factor = _SCALES[left_unit]
    right_kind, right_factor = _SCALES[right_unit]
    if left_kind != right_kind:
        return False
    try:
        left, right = Decimal(left_amount), Decimal(right_amount)
        with localcontext() as context:
            context.prec = max(28, len(left.as_tuple().digits) + len(right.as_tuple().digits) + 20)
            return left * Decimal(left_factor) == right * Decimal(right_factor)
    except DecimalException:
        return False


def dose_rule_catalog() -> pd.DataFrame:
    """Describe the versioned grammar, aliases, exclusions, and output statuses."""
    records = [
        {"Kind": "rule", "Code": code, "Alias": "", "Meaning": meaning}
        for code, meaning in _RULES.items()
    ]
    for kind, aliases in [("unit", UNIT_ALIASES), ("frequency", FREQUENCY_ALIASES)]:
        records.extend(
            {"Kind": kind, "Code": code, "Alias": alias, "Meaning": "Explicit case-insensitive alias"}
            for alias, code in sorted(aliases.items())
        )
    records.extend(
        {"Kind": "unknown_frequency", "Code": "unspecified", "Alias": alias,
         "Meaning": "Amount and unit may be extracted; frequency and dose basis are unknown"}
        for alias in sorted(UNKNOWN_FREQUENCIES)
    )
    records.extend(
        {"Kind": "reason", "Code": code, "Alias": "", "Meaning": meaning}
        for code, meaning in _REASONS.items()
    )
    records.extend(
        {"Kind": "status", "Code": status, "Alias": "", "Meaning": status.replace("_", " ")}
        for status in PARSE_STATUSES
    )
    result = pd.DataFrame.from_records(records)
    result["Source"] = "Bundled FDA ASC_NTS.pdf section E; explicit project extraction policy v1"
    return result


def derive_doses(drug_view: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Append five dose derivations and return summary and review findings.

    Original fields, index, row order, and run-local row identifiers survive.
    Existing owned derivation columns are recomputed on repeated execution.
    Missing original dose fields are never filled. DF remains a dosage-form
    count, and frequency is never used to force a match to a structured dose.
    """
    missing = sorted(set(_REQUIRED) - set(drug_view.columns))
    if missing:
        raise ValueError(f"Dose derivation: missing required columns {missing}")
    if not drug_view.columns.is_unique:
        raise ValueError("Dose derivation: column names must be unique")
    if drug_view["drug_row_id"].isna().any() or not drug_view["drug_row_id"].is_unique:
        raise ValueError("Dose derivation: drug_row_id must be non-missing and unique")
    result = drug_view.drop(columns=list(DOSE_DERIVED_COLUMNS), errors="ignore").copy(deep=False)
    descriptions = drug_view["dose_vbm"].astype("string")
    missing_codes = {_text(code) for code in GLOBAL_BLANKS | SENTINELS.get("dose_vbm", set())}
    unique = pd.Index(descriptions.dropna().unique())
    normalized = {value: _text(value) for value in unique}
    parsed = {value: _parse_description(value, missing_codes) for value in set(normalized.values())}
    lookup = pd.DataFrame.from_records(
        [parsed[normalized[value]] for value in unique], index=unique,
        columns=["amount", "unit", "basis", "rule", "reason"],
    )
    for output, field in zip(
        DOSE_DERIVED_COLUMNS[:3] + (DOSE_DERIVED_COLUMNS[4],),
        ("amount", "unit", "basis", "rule"),
    ):
        result[output] = descriptions.map(lookup[field]).astype("string")
    reasons = descriptions.map(lookup["reason"]).astype("string").fillna("missing_verbatim")
    amount, unit = result[DOSE_DERIVED_COLUMNS[0]], result[DOSE_DERIVED_COLUMNS[1]]
    successful = amount.notna()
    old_amount = _source_values(drug_view["dose_amt"].astype("string"), "dose_amt")
    old_unit = _source_values(drug_view["dose_unit"].astype("string"), "dose_unit")
    has_amount, has_unit = old_amount.notna(), old_unit.notna()
    canonical_amount = old_amount.map({value: _decimal_text(value) for value in old_amount.dropna().unique()}).astype("string")
    canonical_unit = old_unit.map({value: UNIT_ALIASES.get(_text(value)) for value in old_unit.dropna().unique()}).astype("string")
    same_amount = amount.eq(canonical_amount).fillna(False)
    same_unit = unit.eq(canonical_unit).fillna(False)
    matches = same_amount & same_unit
    conversion = successful & has_amount & has_unit & canonical_amount.notna() & canonical_unit.notna() & ~same_unit
    positions = conversion.to_numpy().nonzero()[0]
    for position in positions:
        matches.iloc[position] = _equivalent(
            amount.iloc[position], unit.iloc[position],
            canonical_amount.iloc[position], canonical_unit.iloc[position],
        )
    status = pd.Series("unsupported_or_ambiguous", index=result.index, dtype="string")
    status.loc[reasons.eq("missing_verbatim")] = "missing_verbatim"
    status.loc[successful] = "review_structured_difference"
    status.loc[successful & has_amount & has_unit & matches] = "consistent_with_structured"
    partial = successful & (has_amount ^ has_unit)
    status.loc[partial & (~has_amount | same_amount) & (~has_unit | same_unit)] = "parsed_partial_structured"
    status.loc[successful & ~has_amount & ~has_unit] = "parsed_both_missing"
    result["dose_parse_status"] = status
    result = result[list(drug_view.columns.drop(list(DOSE_DERIVED_COLUMNS), errors="ignore")) + list(DOSE_DERIVED_COLUMNS)]
    summary_input = pd.DataFrame({
        "dose_parse_status": status, "dose_parse_rule": result["dose_parse_rule"],
        "dose_unit_from_vbm": unit, "Parse Reason": reasons,
        "Rows": 1, "Missing Source Amount": (~has_amount).astype("int64"),
        "Missing Source Unit": (~has_unit).astype("int64"),
        "Missing Both Source Fields": (~has_amount & ~has_unit).astype("int64"),
    })
    groups = ["dose_parse_status", "dose_parse_rule", "dose_unit_from_vbm", "Parse Reason"]
    summary = summary_input.groupby(groups, dropna=False, sort=True).sum().reset_index()
    review = status.isin(["parsed_partial_structured", "review_structured_difference"])
    findings = result.loc[review, list(_REQUIRED) + list(DOSE_DERIVED_COLUMNS)].copy()
    findings["Reason"] = findings["dose_parse_status"].map({
        "parsed_partial_structured": "Available structured field agrees, but the structured dose pair is incomplete.",
        "review_structured_difference": "Structured quantity differs or is not comparable; no frequency multiplication or source replacement was applied.",
    }).astype("string")
    return result, summary, findings.reset_index(drop=True)


def validate_dose_derivation(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    """Check source preservation and coherence of the five derived fields."""
    records = []

    def record(check, expected, observed):
        """Record one preservation or derivation invariant."""
        records.append({
            "Category": "Dose Derivation", "Check": check, "Target Table": "DRUG_THER_INDI",
            "Source Table": "DRUG_THER_INDI before dose derivation",
            "Expected": expected, "Observed": observed,
            "Status": "PASS" if expected == observed else "FAIL",
        })

    originals = [column for column in before.columns if column not in DOSE_DERIVED_COLUMNS]
    record("Drug rows conserved during dose derivation", len(before), len(after))
    record("Drug index and order preserved", True, before.index.equals(after.index))
    record("Exactly five owned dose columns appended", originals + list(DOSE_DERIVED_COLUMNS), list(after.columns))
    preserved = set(originals).issubset(after.columns) and before[originals].equals(after[originals])
    record("Every pre-existing analysis column identical", True, bool(preserved))
    if not set(DOSE_DERIVED_COLUMNS).issubset(after.columns) or not after.columns.is_unique:
        return pd.DataFrame.from_records(records)
    record("Dose derivation columns use nullable strings", True, all(str(after[column].dtype) == "string" for column in DOSE_DERIVED_COLUMNS))
    status = after["dose_parse_status"]
    record("Every row has a known dose parse status", True, bool(status.isin(PARSE_STATUSES).all()))
    parsed = status.isin(PARSED_STATUSES)
    fields = after[[column for column in DOSE_DERIVED_COLUMNS if column != "dose_parse_status"]]
    coherent = fields.loc[parsed].notna().all().all() and fields.loc[~parsed].isna().all().all()
    record("Parsed quantities and provenance are complete together", True, bool(coherent))
    amounts = after.loc[parsed, "dose_amt_from_vbm"]
    valid_amounts = {
        value: bool(re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", value)) and Decimal(value) > 0
        for value in amounts.dropna().unique()
    }
    record("Derived amounts are positive ordinary decimals", True, bool(amounts.notna().all() and amounts.map(valid_amounts).fillna(False).all()))
    record("Derived units belong to the supported vocabulary", True, bool(after.loc[parsed, "dose_unit_from_vbm"].isin(_UNIT_NAMES).all()))
    record("Derived dose basis is explicit or unspecified", True, bool(after.loc[parsed, "dose_basis_from_vbm"].isin(["per_administration", "unspecified"]).all()))
    record("Parsed rows carry a versioned rule", True, bool(after.loc[parsed, "dose_parse_rule"].isin(_RULES).all()))
    return pd.DataFrame.from_records(records)
