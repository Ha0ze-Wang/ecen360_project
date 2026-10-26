"""Normalize unknown codes and create separate date-parsed analysis views."""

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


def normalize_dates(
    df: pd.DataFrame, table_name: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return a date-parsed copy and per-column conversion counts.

    Apply after unknown normalization and ID cleaning. Only configured date
    columns present in the frame are changed. Complete YYYYMMDD codes become
    timezone-naive datetime64[us] values. Integer-like '.0' suffixes from CSV
    inference are accepted; nonzero fractions and malformed dates are invalid.

    Valid year-only and year-month values become NaT in this analysis copy,
    with their precision counted separately from invalid dates. No day/month
    is imputed. Preserve the source frame for the original partial values.
    Other columns, row order, and index are unchanged; no flags are added.
    """
    out = df.copy()
    table_name = table_name.upper()
    audit = []
    for column in DATE_COLUMNS.get(table_name, ()):
        if column not in df.columns:
            continue
        values = df[column]
        if pd.api.types.is_datetime64_any_dtype(values.dtype):
            parsed = values.dt.normalize().astype("datetime64[us]")
            missing_before = int(values.isna().sum())
            year_only = month_only = invalid = 0
        else:
            # These tables repeat date codes millions of times. Parse each
            # distinct original string once, then map dates back to every row.
            text = values.astype("string")
            frequencies = text.value_counts()
            unique_text = pd.Series(frequencies.index, dtype="string")
            weights = pd.Series(frequencies.to_numpy(), index=unique_text.index)
            stripped = unique_text.str.strip()
            missing_before = int(text.isna().sum() + weights.loc[stripped.eq("")].sum())
            codes = stripped.str.replace(
                r"^([0-9]{4}|[0-9]{6}|[0-9]{8})\.0+$", r"\1", regex=True
            )

            # strptime may accept short codes such as 202511 as 2025-01-01.
            # Check width before parsing so partial precision is never invented.
            positive_year = codes.str[:4].ne("0000").fillna(False)
            complete = codes.str.fullmatch(r"[0-9]{8}", na=False) & positive_year
            full_dates = pd.to_datetime(
                codes.loc[complete], format="%Y%m%d", errors="coerce"
            ).astype("datetime64[us]")
            parsed_unique = pd.Series(pd.NaT, index=unique_text.index, dtype="datetime64[us]")
            parsed_unique.loc[complete] = full_dates.array
            lookup = pd.Series(parsed_unique.array, index=unique_text.array)
            if lookup.empty:
                parsed = pd.Series(pd.NaT, index=df.index, name=column, dtype="datetime64[us]")
            else:
                parsed = text.map(lookup).astype("datetime64[us]")

            year_candidates = codes.loc[codes.str.fullmatch(r"[0-9]{4}", na=False) & positive_year]
            month_candidates = codes.loc[codes.str.fullmatch(r"[0-9]{6}", na=False) & positive_year]
            years = pd.to_datetime(
                year_candidates, format="%Y", errors="coerce"
            )
            months = pd.to_datetime(
                month_candidates, format="%Y%m", errors="coerce"
            )
            year_only = int(weights.loc[years.dropna().index].sum())
            month_only = int(weights.loc[months.dropna().index].sum())
            invalid = len(values) - missing_before - int(parsed.notna().sum()) - year_only - month_only

        out[column] = parsed
        audit.append({
            "Table": table_name,
            "Column": column,
            "Total Rows": len(values),
            "Missing Before": missing_before,
            "Parsed Full Dates": int(parsed.notna().sum()),
            "Year Only": year_only,
            "Year-Month Only": month_only,
            "Invalid": invalid,
            "Missing After": int(parsed.isna().sum()),
        })
    return out, pd.DataFrame(audit, columns=_DATE_AUDIT_COLUMNS)
