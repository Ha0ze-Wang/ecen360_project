"""Measure DRUG name cardinality and standardize names toward active ingredients."""

from pathlib import Path

import pandas as pd

_SALT_SUFFIXES = (
    "HYDROCHLORIDE", "HYDROBROMIDE", "SODIUM", "POTASSIUM", "CALCIUM",
    "SULFATE", "SULPHATE", "PHOSPHATE", "MESYLATE", "MALEATE", "CITRATE",
    "TARTRATE", "ACETATE", "FUMARATE", "SUCCINATE", "BESYLATE", "DIHYDRATE",
)

_AUDIT_COLUMNS = ["Stage", "Unique Names", "Reduction vs Raw", "Reduction %"]


def count_unique_names(drug_df: pd.DataFrame) -> dict[str, float]:
    """Return raw cardinality and missingness for drugname and prod_ai.

    Counts exclude missing values. Ingredient count splits combination
    prod_ai values on the backslash separator into distinct single
    ingredients. The input DataFrame is unchanged.
    """
    drugname = drug_df["drugname"]
    prod_ai = drug_df["prod_ai"]
    total = len(drug_df)
    ingredients = explode_active_ingredients(prod_ai)
    return {
        "rows": total,
        "unique_drugname": int(drugname.nunique()),
        "unique_prod_ai": int(prod_ai.nunique()),
        "unique_active_ingredients": len(ingredients),
        "drugname_missing": int(drugname.isna().sum()),
        "prod_ai_missing": int(prod_ai.isna().sum()),
        "drugname_missing_pct": round(drugname.isna().mean() * 100, 4) if total else 0.0,
        "prod_ai_missing_pct": round(prod_ai.isna().mean() * 100, 4) if total else 0.0,
    }


def standardize_drugname(series: pd.Series, strip_salts: bool = False) -> pd.Series:
    """Return a conservatively standardized copy of a drug-name series.

    Uppercase, strip, collapse internal whitespace, then remove trailing
    punctuation and parenthetical trailers. Salt-suffix stripping is off by
    default because it can merge clinically distinct salts. Missing values
    stay missing; the input series is unchanged.
    """
    out = series.astype("string").str.upper().str.strip()
    out = out.str.replace(r"\s+", " ", regex=True)
    out = out.str.replace(r"\s*\([^()]*\)$", "", regex=True)
    out = out.str.replace(r"[.\s]+$", "", regex=True).str.strip()
    if strip_salts:
        pattern = r"\s+(?:" + "|".join(_SALT_SUFFIXES) + r")$"
        out = out.str.replace(pattern, "", regex=True).str.strip()
    return out.replace("", pd.NA)


def explode_active_ingredients(series: pd.Series) -> set[str]:
    """Return the set of distinct single active ingredients.

    Combination products store multiple ingredients joined by a backslash;
    split on backslash only. The forward slash is part of strain names and
    is never a separator. Each ingredient is uppercased and stripped;
    missing values are ignored.
    """
    values = series.dropna().astype("string").str.upper()
    parts = values.str.split(r"\\", regex=True).explode()
    parts = parts.str.strip()
    parts = parts[parts.ne("")]
    return set(parts.dropna().tolist())


def build_standardization_audit(drug_df: pd.DataFrame) -> pd.DataFrame:
    """Return per-stage unique drugname counts and reductions versus raw.

    Stages apply the standardization steps cumulatively so the shrinking
    cardinality is visible. The input DataFrame is unchanged.
    """
    drugname = drug_df["drugname"].astype("string")
    raw = int(drugname.nunique())

    cased = drugname.str.upper().str.strip().replace("", pd.NA)
    whitespace = cased.str.replace(r"\s+", " ", regex=True)
    punctuation = standardize_drugname(drugname, strip_salts=False)
    salts = standardize_drugname(drugname, strip_salts=True)

    stages = [
        ("Raw", raw),
        ("Uppercase + strip", int(cased.nunique())),
        ("Whitespace collapse", int(whitespace.nunique())),
        ("Punctuation trim", int(punctuation.nunique())),
        ("Salt strip (optional)", int(salts.nunique())),
    ]

    rows = []
    for stage, unique in stages:
        reduction = raw - unique
        rows.append({
            "Stage": stage,
            "Unique Names": unique,
            "Reduction vs Raw": reduction,
            "Reduction %": round(reduction / raw * 100, 2) if raw else 0.0,
        })
    return pd.DataFrame(rows, columns=_AUDIT_COLUMNS)


def write_audit_to_csv(
    audit: pd.DataFrame, output_dir: str | Path = "cleaning_audit"
) -> Path:
    """Write the standardization audit to drug_standardization.csv and return its path.

    Create the output directory when needed. Re-running replaces the file;
    the supplied audit is unchanged.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "drug_standardization.csv"
    audit.to_csv(csv_path, index=False)
    return csv_path
