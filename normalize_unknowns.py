"""Normalize unknown codes and prepare precision-preserving date views."""

from calendar import monthrange
from datetime import date
import re

import pandas as pd


SENTINELS = {
    "sex": {"UNK", "NS", "UN", ""},
    "age_cod": {""},
    "route": {"UNKNOWN", "OTHER", ""},
    "dose_freq": {"UNK", ""},
    "occp_cod": {""},
    "rept_cod": {""},
    # U means unknown; D means does not apply and remains observed.
    "dechal": {"U", ""},
    "rechal": {"U", ""},
    "drugname": {"UNKNOWN", "UNSPECIFIED", "NOT SPECIFIED", "NAN", ""},
    "prod_ai": {"UNKNOWN", ""},
    "nda_num": {"0", ""},
    "mfr_sndr": {"UNKNOWN", ""},
    "reporter_country": {"NI", ""},
    "occr_country": {"NI", ""},
    "dose_vbm": {"UNK", "UNKNOWN", ""},
    "lot_num": {
        "UNKNOWN", "UNK", "ASKED BUT UNKNOWN", "ASKU",
        "NOT AVAILABLE", "NOT REPORTED", "NOT SPECIFIED", "NONE", "",
    },
    "dose_form": {"UNKNOWN", "UNK", "NOT SPECIFIED", "ASKU", ""},
    "indi_pt": {"PRODUCT USED FOR UNKNOWN INDICATION", ""},
}

GLOBAL_BLANKS = {"", ".", "-", "NULL", "N/A"}

DATE_COLUMNS = {
    "DEMO": ("event_dt", "mfr_dt", "init_fda_dt", "fda_dt", "rept_dt"),
    "DRUG": ("exp_dt",),
    "THER": ("start_dt", "end_dt"),
}

_DATE_AUDIT_COLUMNS = [
    "Table", "Column", "Total Rows", "Missing Before", "Parsed Full Dates",
    "Year Only", "Year-Month Only", "Invalid", "Missing After",
]


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with blank and column-specific unknown codes set to pd.NA.

    Convert every column to pandas' nullable string dtype and strip whitespace.
    Match codes without regard to case, preserving the case of observed values.
    Existing missing values remain missing. Rows, columns, and index are
    preserved; no missing-value indicator columns or companion frame are added.
    """
    out = df.copy()
    for col in out.columns:
        values = out[col].astype("string").str.strip()
        codes = values.str.upper()
        missing = values.isna() | codes.isin(GLOBAL_BLANKS)
        missing |= codes.isin(SENTINELS.get(col, set()))
        out[col] = values.mask(missing, pd.NA)

    return out


def _classify_date_code(value: str) -> tuple[date | None, date | None, str]:
    """Classify one distinct source string and bound its calendar uncertainty."""
    text = value.strip()
    if not text:
        return None, None, "missing"
    match = re.fullmatch(r"([0-9]{4}|[0-9]{6}|[0-9]{8})(?:\.0+)?", text)
    if match is None:
        return None, None, "invalid"
    code = match.group(1)
    year = int(code[:4])
    try:
        if len(code) == 4:
            return date(year, 1, 1), date(year, 12, 31), "year"
        month = int(code[4:6])
        if len(code) == 6:
            return date(year, month, 1), date(year, month, monthrange(year, month)[1]), "month"
        day = date(year, month, int(code[6:8]))
        return day, day, "day"
    except ValueError:
        return None, None, "invalid"


def _date_metadata(values: pd.Series) -> pd.DataFrame:
    """Return date bounds and precision aligned with every source row."""
    categories = ["missing", "invalid", "year", "month", "day"]
    if pd.api.types.is_datetime64_any_dtype(values.dtype):
        lower = values.dt.normalize().astype("datetime64[us]")
        upper = lower.copy()
        status = pd.Series("day", index=values.index).mask(values.isna(), "missing")
        possible_zero_loss = pd.Series(False, index=values.index)
    else:
        text = values.astype("string")
        unique = pd.Index(text.dropna().unique())
        if unique.empty:
            return pd.DataFrame({
                "Earliest": pd.Series(pd.NaT, index=values.index, dtype="datetime64[us]").array,
                "Latest": pd.Series(pd.NaT, index=values.index, dtype="datetime64[us]").array,
                "Status": pd.Categorical(["missing"] * len(values), categories=categories),
                "Possible Leading Zero Loss": False,
            }, index=values.index)
        classified = [_classify_date_code(value) for value in unique]
        lookup_lower = pd.Series([item[0] for item in classified], index=unique, dtype="datetime64[us]")
        lookup_upper = pd.Series([item[1] for item in classified], index=unique, dtype="datetime64[us]")
        lookup_status = pd.Series([item[2] for item in classified], index=unique, dtype="string")
        lower = text.map(lookup_lower).astype("datetime64[us]")
        upper = text.map(lookup_upper).astype("datetime64[us]")
        status = text.map(lookup_status).fillna("missing")
        ambiguity = []
        for value, item in zip(unique, classified):
            match = re.fullmatch(r"([0-9]{1,7})(?:\.0+)?", value.strip()) if item[2] == "invalid" else None
            ambiguity.append(bool(match) and any(
                _classify_date_code(match.group(1).zfill(width))[2] != "invalid"
                for width in (4, 6, 8) if width > len(match.group(1))
            ))
        lookup_ambiguity = pd.Series(ambiguity, index=unique, dtype="boolean")
        possible_zero_loss = text.map(lookup_ambiguity).fillna(False)
    return pd.DataFrame({
        "Earliest": lower.array,
        "Latest": upper.array,
        "Status": pd.Categorical(status, categories=categories),
        "Possible Leading Zero Loss": possible_zero_loss.to_numpy(dtype=bool),
    }, index=values.index)


def _date_audit(metadata: pd.DataFrame, table: str, column: str) -> dict:
    """Count original missingness, calendar errors, and retained precision."""
    counts = metadata["Status"].value_counts()
    return {
        "Table": table, "Column": column, "Total Rows": len(metadata),
        "Missing Before": int(counts["missing"]),
        "Parsed Full Dates": int(counts["day"]),
        "Year Only": int(counts["year"]), "Year-Month Only": int(counts["month"]),
        "Invalid": int(counts["invalid"]),
        "Missing After": int(len(metadata) - counts["day"]),
    }


def prepare_date_metadata(
    tables: dict[str, pd.DataFrame],
) -> tuple[dict[str, dict[str, pd.DataFrame]], pd.DataFrame]:
    """Prepare separate date bounds before invalid-value assessment.

    Keep source frames unchanged. Each configured date column gets a frame
    with Earliest, Latest, Status (missing/invalid/year/month/day), and a
    Possible Leading Zero Loss flag, aligned by row position even when indexes
    repeat. A shortened numeric code that could have lost zeros remains
    unparsed; its possible padded interpretations are never observations.
    Partial-date bounds represent uncertainty, never imputed observations.
    Calendar years 1--9999 use datetime64[us]. Return the same conversion-count
    schema as normalize_dates.
    """
    metadata = {}
    audit = []
    for table, df in tables.items():
        metadata[table] = {}
        for column in DATE_COLUMNS.get(table.upper(), ()):
            if column in df.columns:
                column_metadata = _date_metadata(df[column])
                metadata[table][column] = column_metadata
                audit.append(_date_audit(column_metadata, table.upper(), column))
    return metadata, pd.DataFrame(audit, columns=_DATE_AUDIT_COLUMNS)


def normalize_dates(
    df: pd.DataFrame, table_name: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return a date-parsed analysis copy and per-column conversion counts.

    Apply after unknown normalization and cleaning for the final analysis
    view. Complete YYYYMMDD codes become timezone-naive datetime64[us] values.
    Integer-like '.0' suffixes are accepted. Valid partial dates become NaT
    only in this copy, with their precision counted separately from malformed
    dates. Use prepare_date_metadata earlier for precision-aware validation.
    Other columns, row order, and index are unchanged; no flags are added.
    """
    out = df.copy()
    table_name = table_name.upper()
    audit = []
    for column in DATE_COLUMNS.get(table_name, ()):
        if column in df.columns:
            metadata = _date_metadata(df[column])
            out[column] = metadata["Earliest"].where(metadata["Status"].eq("day"))
            audit.append(_date_audit(metadata, table_name, column))
    return out, pd.DataFrame(audit, columns=_DATE_AUDIT_COLUMNS)
