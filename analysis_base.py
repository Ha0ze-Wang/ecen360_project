"""
Shared analysis base for the FDA AEMS project.
=============================================
One place for loading, de-duplicating and deriving per-report features, so
every notebook uses the same definitions (e.g. what counts as "serious").

Usage
-----
    import analysis_base as ab
    reports = ab.load_reports()      # one row per report (cleaned DEMO + derived features)
    drugs   = ab.load_drugs()        # DRUG rows for the kept reports (+ route_group)
    reac    = ab.load_reactions()    # REAC rows for the kept reports
    outc    = ab.load_outcomes()     # OUTC rows for the kept reports

The first call builds everything from Datasets/ and caches it as pickles in
cache/ (gitignored). Later calls load in seconds. Pass rebuild=True after
the cleaning rules change.

Cleaning rules (keep in sync with report Section 3.5)
-----------------------------------------------------
1. Stack the four quarters (2024Q3 .. 2025Q2).
2. Drop exact duplicate primaryid rows.
3. For each caseid keep only the latest version (max caseversion, then
   latest fda_dt, then max primaryid).
4. Drop caseids listed in the quarterly Deleted/DELETE*.txt files.
5. Child tables (DRUG, REAC, OUTC) are filtered to the kept primaryids.

Serious outcome: a report is serious if it has at least one OUTC row
(DE, LT, HO, DS, CA, RI, OT are all FDA "serious" categories). A report
with no OUTC row is non-serious.
"""

import glob
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
DATASETS_DIR = os.path.join(ROOT, "Datasets")
CACHE_DIR = os.path.join(ROOT, "cache")
FIGS_DIR = os.path.join(ROOT, "ECEN360_FPA_AEMS_Report", "figs")

# Folder -> calendar quarter label, in chronological order.
QUARTERS = {"Q3": "2024Q3", "Q4": "2024Q4", "Q1": "2025Q1", "Q2": "2025Q2"}

OUTCOME_LABELS = {
    "DE": "Death",
    "LT": "Life-threatening",
    "HO": "Hospitalization",
    "DS": "Disability",
    "CA": "Congenital anomaly",
    "RI": "Required intervention",
    "OT": "Other serious",
}

REPORTER_LABELS = {
    "MD": "Physician",
    "HP": "Health professional",
    "PH": "Pharmacist",
    "CN": "Consumer",
    "LW": "Lawyer",
}

# age_cod -> multiplier to years
_AGE_TO_YEARS = {
    "YR": 1.0,
    "DEC": 10.0,
    "MON": 1 / 12,
    "WK": 1 / 52.1775,
    "DY": 1 / 365.25,
    "HR": 1 / 8766.0,
}

DEMO_COLS = ["primaryid", "caseid", "caseversion", "event_dt", "fda_dt",
             "rept_cod", "age", "age_cod", "sex", "wt", "wt_cod",
             "occp_cod", "reporter_country", "occr_country"]
DRUG_COLS = ["primaryid", "drug_seq", "role_cod", "drugname", "prod_ai", "route"]
REAC_COLS = ["primaryid", "pt"]
OUTC_COLS = ["primaryid", "outc_cod"]


# --------------------------------------------------------------------------
# Raw loading
# --------------------------------------------------------------------------
def _read(fpath, usecols, dtype):
    kw = dict(sep="$", usecols=usecols, dtype=dtype, low_memory=False)
    try:
        return pd.read_csv(fpath, encoding="utf-8", **kw)
    except UnicodeDecodeError:
        return pd.read_csv(fpath, encoding="latin1", **kw)


def load_raw(table, usecols, dtype=None, categorical=()):
    """Stack one raw table across the four quarters and add a `quarter` column."""
    dfs = []
    for folder, label in QUARTERS.items():
        for fpath in glob.glob(os.path.join(DATASETS_DIR, folder, "ASCII", f"{table}*.txt")):
            df = _read(fpath, usecols, dtype)
            for c in categorical:
                df[c] = df[c].astype("category")
            df["quarter"] = label
            dfs.append(df)
    if not dfs:
        raise FileNotFoundError(f"No {table} files under {DATASETS_DIR}; run the setup in setup.ipynb first.")
    out = pd.concat(dfs, ignore_index=True)
    for c in categorical:  # categories differ per quarter; re-unify after concat
        out[c] = out[c].astype("category")
    out["quarter"] = pd.Categorical(out["quarter"], categories=list(QUARTERS.values()), ordered=True)
    return out


def load_deleted_caseids():
    ids = set()
    for folder in QUARTERS:
        for fpath in glob.glob(os.path.join(DATASETS_DIR, folder, "Deleted", "DELETE*.txt")):
            s = pd.read_csv(fpath, header=None, names=["caseid"], dtype=str)["caseid"]
            s = pd.to_numeric(s.str.strip().str.strip("$"), errors="coerce").dropna()
            ids.update(s.astype("int64"))
    return ids


# --------------------------------------------------------------------------
# Cleaning helpers
# --------------------------------------------------------------------------
def _parse_date(s):
    """FAERS dates are YYYYMMDD; partial dates (YYYY, YYYYMM) become NaT."""
    s = s.astype("string").str.replace(r"\.0$", "", regex=True)
    return pd.to_datetime(s.where(s.str.len() == 8), format="%Y%m%d", errors="coerce")


def age_in_years(age, age_cod):
    yrs = pd.to_numeric(age, errors="coerce") * age_cod.astype("string").map(_AGE_TO_YEARS).astype(float)
    return yrs.where((yrs >= 0) & (yrs <= 120))


def weight_in_kg(wt, wt_cod):
    w = pd.to_numeric(wt, errors="coerce")
    kg = np.where(wt_cod == "LBS", w * 0.45359237, np.where(wt_cod == "KG", w, np.nan))
    kg = pd.Series(kg, index=wt.index)
    return kg.where((kg > 0) & (kg <= 400))


def route_group(route):
    """Collapse ~100 free-text route values into a few groups. Unknown -> NA."""
    r = route.astype("string").str.lower()
    rules = [
        ("Oral", r"oral|buccal|sublingual|enteral|gastric|jejunal"),
        ("Intravenous", r"intravenous"),
        ("Subcutaneous", r"subcutaneous"),
        ("Intramuscular", r"intramuscular"),
        ("Inhalation", r"inhal|respiratory|endotracheal"),
        ("Transdermal", r"transdermal"),
        ("Topical/Cutaneous", r"topical|cutaneous|dermal"),
        ("Ophthalmic", r"ophthalmic|intraocular|intravitreal|conjunctival"),
        ("Nasal", r"nasal"),
        ("Transplacental", r"transplacental|transmammary"),
    ]
    out = pd.Series(pd.NA, index=route.index, dtype="string")
    for label, pattern in rules:
        hit = out.isna() & r.str.contains(pattern, regex=True, na=False)
        out[hit] = label
    other = out.isna() & r.notna() & ~r.isin(["unknown", "other", "unk"])
    out[other] = "Other"
    return out.astype("category")


# --------------------------------------------------------------------------
# Build + cache
# --------------------------------------------------------------------------
def _cache_path(name):
    return os.path.join(CACHE_DIR, f"{name}.pkl")


def build(verbose=True):
    """Build all cleaned tables from Datasets/ and write them to cache/."""
    log = print if verbose else (lambda *a, **k: None)
    os.makedirs(CACHE_DIR, exist_ok=True)

    # ---- DEMO: dedupe, latest version, drop deleted
    demo = load_raw("DEMO", DEMO_COLS, dtype={"event_dt": str, "fda_dt": str, "age": str, "wt": str},
                    categorical=("rept_cod", "age_cod", "sex", "wt_cod", "occp_cod",
                                 "reporter_country", "occr_country"))
    log(f"DEMO stacked: {len(demo):,} rows")
    demo = demo.drop_duplicates("primaryid")
    log(f"  after dropping duplicate primaryid: {len(demo):,}")
    demo = (demo.sort_values(["caseid", "caseversion", "fda_dt", "primaryid"])
                .drop_duplicates("caseid", keep="last"))
    log(f"  after keeping latest caseversion:   {len(demo):,}")
    deleted = load_deleted_caseids()
    demo = demo[~demo["caseid"].isin(deleted)]
    log(f"  after removing deleted caseids:     {len(demo):,}")

    keep = pd.Index(demo["primaryid"])

    # ---- Derived DEMO features
    reports = pd.DataFrame({
        "primaryid": demo["primaryid"].values,
        "caseid": demo["caseid"].values,
        "caseversion": demo["caseversion"].values,
        "quarter": demo["quarter"].values,
        "rept_cod": demo["rept_cod"].values,
        "fda_dt": _parse_date(demo["fda_dt"]).values,
        "event_dt": _parse_date(demo["event_dt"]).values,
        "age_yrs": age_in_years(demo["age"], demo["age_cod"]).values,
        "wt_kg": weight_in_kg(demo["wt"], demo["wt_cod"]).values,
        "sex": demo["sex"].where(demo["sex"].isin(["F", "M"])).astype("category").values,
        "occp_cod": demo["occp_cod"].values,
        "reporter_country": demo["reporter_country"].values,
        "occr_country": demo["occr_country"].values,
    })
    del demo
    # Typo'd event years (e.g. 0019) give absurd delays; treat pre-1950 as unknown.
    reports.loc[reports["event_dt"] < "1950-01-01", "event_dt"] = pd.NaT
    reports["delay_days"] = (reports["fda_dt"] - reports["event_dt"]).dt.days
    reports.loc[reports["delay_days"] < 0, "delay_days"] = np.nan
    reports = reports.set_index("primaryid")

    # ---- OUTC
    outc = load_raw("OUTC", OUTC_COLS, categorical=("outc_cod",))
    outc = outc[outc["primaryid"].isin(keep)].drop_duplicates(["primaryid", "outc_cod"])
    flags = pd.crosstab(outc["primaryid"], outc["outc_cod"]).astype(bool)
    reports["n_outcomes"] = outc.groupby("primaryid").size().reindex(reports.index, fill_value=0)
    reports["serious"] = reports["n_outcomes"] > 0
    for code in OUTCOME_LABELS:
        col = flags[code] if code in flags else pd.Series(False, index=flags.index)
        reports[f"outc_{code}"] = col.reindex(reports.index, fill_value=False)
    log(f"OUTC: {len(outc):,} rows; serious reports: {reports['serious'].mean():.1%}")

    # ---- REAC
    reac = load_raw("REAC", REAC_COLS, categorical=("pt",))
    reac = reac[reac["primaryid"].isin(keep)]
    reports["n_reactions"] = reac.groupby("primaryid").size().reindex(reports.index, fill_value=0)
    log(f"REAC: {len(reac):,} rows")

    # ---- DRUG
    drugs = load_raw("DRUG", DRUG_COLS, categorical=("role_cod", "drugname", "prod_ai", "route"))
    drugs = drugs[drugs["primaryid"].isin(keep)].reset_index(drop=True)
    drugs["route_group"] = route_group(drugs["route"])
    reports["n_drugs"] = drugs.groupby("primaryid").size().reindex(reports.index, fill_value=0)
    ps = (drugs[drugs["role_cod"] == "PS"].sort_values(["primaryid", "drug_seq"])
                .drop_duplicates("primaryid").set_index("primaryid"))
    # Active ingredient is more standardized than the brand/free-text drugname.
    ps_name = ps["prod_ai"].astype("string").fillna(ps["drugname"].astype("string")).str.upper().str.strip()
    reports["ps_drug"] = ps_name.reindex(reports.index).astype("category")
    reports["ps_route"] = ps["route_group"].reindex(reports.index).astype(drugs["route_group"].dtype)
    log(f"DRUG: {len(drugs):,} rows; reports with a PS drug: {reports['ps_drug'].notna().mean():.1%}")

    reports = reports.reset_index()
    for name, df in [("reports", reports), ("drugs", drugs), ("reactions", reac), ("outcomes", outc)]:
        df.reset_index(drop=True).to_pickle(_cache_path(name))
    log(f"Cached to {CACHE_DIR}")


def _load(name, rebuild):
    if rebuild or not os.path.exists(_cache_path(name)):
        build()
    return pd.read_pickle(_cache_path(name))


def load_reports(rebuild=False):
    """One row per cleaned report with derived features (see module docstring)."""
    return _load("reports", rebuild)


def load_drugs(rebuild=False):
    return _load("drugs", rebuild)


def load_reactions(rebuild=False):
    return _load("reactions", rebuild)


def load_outcomes(rebuild=False):
    return _load("outcomes", rebuild)


def save_fig(fig, name):
    """Save a figure as PDF into the report's figs/ folder for \\includegraphics."""
    os.makedirs(FIGS_DIR, exist_ok=True)
    path = os.path.join(FIGS_DIR, f"{name}.pdf")
    fig.savefig(path, bbox_inches="tight")
    return path


if __name__ == "__main__":
    build()
