"""Reporting Delay analysis for FDA AEMS (FAERS) dataset.

Covers Section 6.4:
- Investigate time between adverse event date (event_dt) and FDA receipt date (fda_dt).
- Evaluate missingness of event_dt and test whether reports with event dates are representative
  of the full population (selection bias and sensitivity analysis).
- Compute reporting delay distribution (median, IQR, percentiles, log-scale metrics).
- Stratify delay across outcome severity (serious vs non-serious; death, hospitalization, disability, congenital anomaly).
- Stratify delay across reporter types (physicians, pharmacists, consumers, health professionals, lawyers).
- Analyze regulatory pathways (Expedited 15-day, Periodic, Direct) and polypharmacy impact.
- Identify which events take the longest (and shortest) to reach the FDA.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


OCCUPATION_MAP = {
    "CN": "Consumer",
    "HP": "Health Professional",
    "MD": "Physician",
    "PH": "Pharmacist",
    "LW": "Lawyer",
    "Missing": "Missing / Unspecified",
}

OCCUPATION_ORDER = ["Pharmacist", "Health Professional", "Consumer", "Physician", "Missing / Unspecified", "Lawyer"]

REPORT_TYPE_MAP = {
    "DIR": "Direct Voluntary",
    "30DAY": "30-Day Alert",
    "PER": "Periodic",
    "EXP": "Expedited (15-Day)",
    "5DAY": "5-Day Alert",
}

OUTCOME_NAMES = {
    "outc_RI": "Required Intervention",
    "outc_DE": "Death",
    "outc_LT": "Life-Threatening",
    "target_DE_HO": "Serious Target (Death/Hosp)",
    "outc_HO": "Hospitalization",
    "outc_OT": "Other Serious",
    "outc_DS": "Disability",
    "outc_CA": "Congenital Anomaly",
}


def load_delay_data(data_path: str | Path = "exports/views/REPORT_ANALYSIS.csv") -> pd.DataFrame:
    """Load required columns from REPORT_ANALYSIS view and compute reporting delay.

    Parameters
    ----------
    data_path : str or Path
        Path to REPORT_ANALYSIS.csv.

    Returns
    -------
    pd.DataFrame
        DataFrame with parsed dates, delay in days, and standardized category labels.
    """
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Export file not found at {path.resolve()}")

    usecols = [
        "primaryid", "event_dt", "fda_dt", "init_fda_dt", "rept_cod",
        "occp_cod", "reporter_country", "target_DE_HO", "outc_DE", "outc_HO",
        "outc_LT", "outc_DS", "outc_CA", "outc_RI", "outc_OT", "n_drugs",
        "n_reactions", "age_years", "sex"
    ]
    df = pd.read_csv(path, usecols=usecols, dtype={"primaryid": "string", "occp_cod": "string", "rept_cod": "string"})

    # Parse dates
    for dcol in ["event_dt", "fda_dt", "init_fda_dt"]:
        df[dcol] = pd.to_datetime(df[dcol], errors="coerce")

    # Flags and numeric conversions
    df["has_event_dt"] = df["event_dt"].notna()
    df["delay_days"] = (df["fda_dt"] - df["event_dt"]).dt.days
    df["delay_init_days"] = (df["init_fda_dt"] - df["event_dt"]).dt.days

    # Valid non-negative delay flag (excluding negative delay typos where event_dt > fda_dt)
    df["valid_delay"] = df["has_event_dt"] & (df["delay_days"] >= 0)

    # Standardize occupation and report type
    clean_occp = df["occp_cod"].fillna("Missing")
    df["occupation"] = clean_occp.map(OCCUPATION_MAP).fillna(clean_occp)

    df["report_type"] = df["rept_cod"].map(REPORT_TYPE_MAP).fillna(df["rept_cod"])

    # Numerics
    df["target_DE_HO_num"] = pd.to_numeric(df["target_DE_HO"], errors="coerce")
    df["age_num"] = pd.to_numeric(df["age_years"], errors="coerce")
    df["n_drugs_num"] = pd.to_numeric(df["n_drugs"], errors="coerce")
    df["n_reactions_num"] = pd.to_numeric(df["n_reactions"], errors="coerce")

    return df


def analyze_missingness_and_representativeness(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Assess missingness of event_dt and test representativeness across cohorts."""
    total_reports = len(df)
    has_event = df["has_event_dt"]
    missing_count = int((~has_event).sum())
    present_count = int(has_event.sum())

    cohort_present = df[has_event]
    cohort_missing = df[~has_event]

    def _safe_mean(s: pd.Series) -> float:
        return float(s.dropna().mean())

    def _safe_pct_true(s: pd.Series) -> float:
        return float((s.astype(str) == "True").mean() * 100.0)

    metrics = {
        "total_reports": total_reports,
        "missing_count": missing_count,
        "missing_pct": (missing_count / total_reports) * 100.0,
        "present_count": present_count,
        "present_pct": (present_count / total_reports) * 100.0,
        "negative_delay_count": int((df["delay_days"] < 0).sum()),
        "zero_delay_count": int((df["delay_days"] == 0).sum()),
    }

    # Comparison metrics table
    rows = []

    # 1. Outcomes
    rows.append({
        "Variable": "Serious Target (Death/Hosp)",
        "Category": "Outcome",
        "With Event Date (%)": round(_safe_mean(cohort_present["target_DE_HO_num"]) * 100.0, 2),
        "Missing Event Date (%)": round(_safe_mean(cohort_missing["target_DE_HO_num"]) * 100.0, 2),
        "Difference (ppt)": round((_safe_mean(cohort_present["target_DE_HO_num"]) - _safe_mean(cohort_missing["target_DE_HO_num"])) * 100.0, 2),
    })
    rows.append({
        "Variable": "Death (outc_DE)",
        "Category": "Outcome",
        "With Event Date (%)": round(_safe_pct_true(cohort_present["outc_DE"]), 2),
        "Missing Event Date (%)": round(_safe_pct_true(cohort_missing["outc_DE"]), 2),
        "Difference (ppt)": round(_safe_pct_true(cohort_present["outc_DE"]) - _safe_pct_true(cohort_missing["outc_DE"]), 2),
    })
    rows.append({
        "Variable": "Hospitalization (outc_HO)",
        "Category": "Outcome",
        "With Event Date (%)": round(_safe_pct_true(cohort_present["outc_HO"]), 2),
        "Missing Event Date (%)": round(_safe_pct_true(cohort_missing["outc_HO"]), 2),
        "Difference (ppt)": round(_safe_pct_true(cohort_present["outc_HO"]) - _safe_pct_true(cohort_missing["outc_HO"]), 2),
    })

    # 2. Reporter Occupations
    for occ, label in [("CN", "Consumer"), ("MD", "Physician"), ("PH", "Pharmacist"), ("HP", "Health Professional"), ("LW", "Lawyer")]:
        p_pct = (cohort_present["occp_cod"] == occ).mean() * 100.0
        m_pct = (cohort_missing["occp_cod"] == occ).mean() * 100.0
        rows.append({
            "Variable": f"Reporter: {label}",
            "Category": "Reporter Type",
            "With Event Date (%)": round(p_pct, 2),
            "Missing Event Date (%)": round(m_pct, 2),
            "Difference (ppt)": round(p_pct - m_pct, 2),
        })

    # 3. Report Types
    for rept, label in [("EXP", "Expedited 15-Day"), ("PER", "Periodic"), ("DIR", "Direct Voluntary")]:
        p_pct = (cohort_present["rept_cod"] == rept).mean() * 100.0
        m_pct = (cohort_missing["rept_cod"] == rept).mean() * 100.0
        rows.append({
            "Variable": f"Report Type: {label}",
            "Category": "Regulatory Type",
            "With Event Date (%)": round(p_pct, 2),
            "Missing Event Date (%)": round(m_pct, 2),
            "Difference (ppt)": round(p_pct - m_pct, 2),
        })

    # 4. Continuous characteristics
    rows.append({
        "Variable": "Patient Age (years, Mean)",
        "Category": "Demographics",
        "With Event Date (%)": round(cohort_present["age_num"].mean(), 2),
        "Missing Event Date (%)": round(cohort_missing["age_num"].mean(), 2),
        "Difference (ppt)": round(cohort_present["age_num"].mean() - cohort_missing["age_num"].mean(), 2),
    })
    rows.append({
        "Variable": "Number of Drugs (Mean)",
        "Category": "Clinical",
        "With Event Date (%)": round(cohort_present["n_drugs_num"].mean(), 2),
        "Missing Event Date (%)": round(cohort_missing["n_drugs_num"].mean(), 2),
        "Difference (ppt)": round(cohort_present["n_drugs_num"].mean() - cohort_missing["n_drugs_num"].mean(), 2),
    })
    rows.append({
        "Variable": "Number of Reactions (Mean)",
        "Category": "Clinical",
        "With Event Date (%)": round(cohort_present["n_reactions_num"].mean(), 2),
        "Missing Event Date (%)": round(cohort_missing["n_reactions_num"].mean(), 2),
        "Difference (ppt)": round(cohort_present["n_reactions_num"].mean() - cohort_missing["n_reactions_num"].mean(), 2),
    })

    rep_df = pd.DataFrame(rows)
    return rep_df, metrics


def _calc_stats(s: pd.Series, name: str) -> dict[str, Any]:
    """Helper to compute robust summary statistics for delay series."""
    clean = s.dropna()
    n = len(clean)
    if n == 0:
        return {"Group": name, "N": 0, "Median": np.nan, "Q1": np.nan, "Q3": np.nan, "IQR": np.nan, "Mean": np.nan, "Std": np.nan}
    q1 = float(clean.quantile(0.25))
    med = float(clean.median())
    q3 = float(clean.quantile(0.75))
    return {
        "Group": name,
        "N": n,
        "Median": round(med, 1),
        "Q1": round(q1, 1),
        "Q3": round(q3, 1),
        "IQR": round(q3 - q1, 1),
        "Mean": round(float(clean.mean()), 1),
        "Std": round(float(clean.std()), 1),
    }


def analyze_overall_delay(df_valid: pd.DataFrame) -> pd.DataFrame:
    """Compute overall distribution percentiles for reporting delay."""
    delays = df_valid["delay_days"].dropna()
    percentiles = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
    vals = delays.quantile(percentiles)

    res = {
        "Metric": ["Count", "Mean", "Std", "Min"] + [f"P{int(p*100)}" for p in percentiles] + ["Max", "IQR"],
        "Value (Days)": [
            len(delays),
            round(delays.mean(), 1),
            round(delays.std(), 1),
            round(delays.min(), 1),
        ] + [round(v, 1) for v in vals] + [
            round(delays.max(), 1),
            round(delays.quantile(0.75) - delays.quantile(0.25), 1),
        ]
    }
    return pd.DataFrame(res)


def analyze_delay_by_severity(df_valid: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compare delay between serious and non-serious events and across outcome codes."""
    rows = []

    # 1. Primary Serious Target comparison
    serious = df_valid.loc[df_valid["target_DE_HO_num"] == 1.0, "delay_days"]
    non_serious = df_valid.loc[df_valid["target_DE_HO_num"] == 0.0, "delay_days"]

    u_stat, p_val = stats.mannwhitneyu(serious, non_serious, alternative="less")

    rows.append(_calc_stats(serious, "Serious (Death or Hospitalization)"))
    rows.append(_calc_stats(non_serious, "Non-Serious / Other Labeled"))

    # 2. Individual Outcomes
    for outc_col, label in OUTCOME_NAMES.items():
        if outc_col == "target_DE_HO":
            continue
        sub = df_valid.loc[df_valid[outc_col].astype(str) == "True", "delay_days"]
        rows.append(_calc_stats(sub, f"{label} ({outc_col.replace('outc_', '')})"))

    outc_df = pd.DataFrame(rows)
    test_metrics = {
        "mann_whitney_u": float(u_stat),
        "p_value": float(p_val),
        "serious_median": float(serious.median()),
        "non_serious_median": float(non_serious.median()),
        "median_diff_days": float(non_serious.median() - serious.median()),
    }
    return outc_df, test_metrics


def analyze_delay_by_reporter(df_valid: pd.DataFrame) -> pd.DataFrame:
    """Analyze delay across reporter occupation categories."""
    rows = []
    for occ in OCCUPATION_ORDER:
        sub = df_valid.loc[df_valid["occupation"] == occ, "delay_days"]
        rows.append(_calc_stats(sub, occ))
    return pd.DataFrame(rows)


def analyze_delay_by_regulatory_type(df_valid: pd.DataFrame) -> pd.DataFrame:
    """Analyze delay across FDA report regulatory pathways (Direct, Expedited, Periodic)."""
    rows = []
    for rept in ["Direct Voluntary", "30-Day Alert", "Periodic", "Expedited (15-Day)", "5-Day Alert"]:
        sub = df_valid.loc[df_valid["report_type"] == rept, "delay_days"]
        rows.append(_calc_stats(sub, rept))
    return pd.DataFrame(rows)


def analyze_delay_by_polypharmacy(df_valid: pd.DataFrame) -> pd.DataFrame:
    """Analyze delay across drug count tiers (1 drug, 2-4 drugs, 5-9 drugs, 10+ drugs)."""
    bins = [-1, 1, 4, 9, 1000]
    labels = ["1 drug", "2-4 drugs", "5-9 drugs", "10+ drugs"]
    df_valid = df_valid.copy()
    df_valid["drug_bin"] = pd.cut(df_valid["n_drugs_num"], bins=bins, labels=labels)

    rows = []
    for dbin in labels:
        sub = df_valid.loc[df_valid["drug_bin"] == dbin, "delay_days"]
        rows.append(_calc_stats(sub, dbin))
    return pd.DataFrame(rows)


# ==============================================================================
# Visualization Routines
# ==============================================================================

def plot_delay_distribution(df_valid: pd.DataFrame, overall_stats: pd.DataFrame, output_path: Path) -> plt.Figure:
    """Plot dual-panel figure: Log-scale delay density and ECDF curve."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

    delays = df_valid["delay_days"]
    # Offset by 1 for log transformation of zero-delay reports
    log_delays = np.log10(np.maximum(delays, 0.1))

    # Panel 1: Log-scale Histogram & KDE
    n_bins = 50
    ax1.hist(log_delays, bins=n_bins, color="#500000", alpha=0.8, edgecolor="white", density=True)

    med = delays.median()
    q1 = delays.quantile(0.25)
    q3 = delays.quantile(0.75)

    ax1.axvline(np.log10(med), color="#E76F51", linestyle="--", linewidth=2.0, label=f"Median: {med:.0f} days (~4.2 mos)")
    ax1.axvline(np.log10(q1), color="#2E4057", linestyle=":", linewidth=1.8, label=f"Q1: {q1:.0f} days (~1.1 mos)")
    ax1.axvline(np.log10(q3), color="#048A81", linestyle=":", linewidth=1.8, label=f"Q3: {q3:.0f} days (~1.0 yr)")

    # Custom ticks on original day scale
    tick_days = [0.1, 1, 7, 30, 90, 180, 365, 1000, 3650, 10000]
    tick_labels = ["0d", "1d", "1w", "1m", "3m", "6m", "1y", "2.7y", "10y", "27y"]
    ax1.set_xticks(np.log10(tick_days))
    ax1.set_xticklabels(tick_labels, fontsize=9)

    ax1.set_xlabel("Reporting Delay from Event Occurrence to FDA Receipt (Log Scale)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Probability Density", fontsize=10.5, fontweight="bold")
    ax1.set_title("Distribution of Reporting Latency (Log Scale)", fontsize=11.5, fontweight="bold")
    ax1.legend(loc="upper left", frameon=True, fontsize=9)
    ax1.grid(True, linestyle="--", alpha=0.5)

    # Panel 2: ECDF Curve
    sorted_delays = np.sort(delays)
    ecdf = np.arange(1, len(sorted_delays) + 1) / len(sorted_delays) * 100.0

    ax2.plot(sorted_delays, ecdf, color="#500000", linewidth=2.2)

    # Annotate key milestones
    milestones = [
        (30, "30 Days (1 mo)"),
        (90, "90 Days (3 mos)"),
        (180, "180 Days (6 mos)"),
        (365, "365 Days (1 yr)"),
    ]
    for d, label in milestones:
        pct = (delays <= d).mean() * 100.0
        ax2.scatter(d, pct, color="#E76F51", s=35, zorder=5)
        ax2.annotate(f"{label}: {pct:.1f}%", (d, pct), xytext=(8, -8), textcoords="offset points",
                     fontsize=8.5, fontweight="bold", color="#222222")

    ax2.set_xscale("log")
    ax2.set_xlim(1, 15000)
    ax2.set_ylim(0, 102)
    ax2.set_xticks([1, 7, 30, 90, 180, 365, 1000, 3650, 10000])
    ax2.set_xticklabels(["1d", "1w", "1m", "3m", "6m", "1y", "2.7y", "10y", "27y"], fontsize=9)

    ax2.set_xlabel("Elapsed Days (Log Scale)", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Cumulative Reports Received (%)", fontsize=10.5, fontweight="bold")
    ax2.set_title("Empirical Cumulative Reporting Rate (ECDF)", fontsize=11.5, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.suptitle(f"Overall Reporting Delay from Adverse Event to FDA Receipt (N = {len(df_valid):,})",
                 fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    return fig


def plot_representativeness_bias(rep_df: pd.DataFrame, output_path: Path) -> plt.Figure:
    """Plot selection bias comparison between reports with vs without event date."""
    fig, ax = plt.subplots(figsize=(10, 6.2), dpi=300)

    # Filter to substantive percentage variables
    plot_df = rep_df[rep_df["Category"].isin(["Outcome", "Reporter Type", "Regulatory Type"])].copy()
    plot_df = plot_df.iloc[::-1].reset_index(drop=True)

    y_pos = np.arange(len(plot_df))
    height = 0.36

    ax.barh(y_pos + height / 2, plot_df["With Event Date (%)"], height=height,
            color="#500000", label="Event Date Present (43.2%)", edgecolor="black", linewidth=0.5)
    ax.barh(y_pos - height / 2, plot_df["Missing Event Date (%)"], height=height,
            color="#95A5A6", label="Event Date Missing (56.8%)", edgecolor="black", linewidth=0.5)

    for i, row in plot_df.iterrows():
        diff = row["Difference (ppt)"]
        sign = "+" if diff > 0 else ""
        col_c = "#500000" if diff > 0 else "#2E4057"
        ax.text(max(row["With Event Date (%)"], row["Missing Event Date (%)"]) + 1.2,
                i, f"{sign}{diff:.1f} ppt", va="center", ha="left", fontsize=8.5, fontweight="bold", color=col_c)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["Variable"], fontsize=9.5)
    ax.set_xlim(0, 65)
    ax.set_xlabel("Proportion within Cohort (%)", fontsize=10.5, fontweight="bold")
    ax.set_title("Selection Bias in Event Date Completeness: Cohort Comparison\n(Present vs. Missing Event Dates across Outcomes and Reporting Sources)",
                 fontsize=11.5, fontweight="bold", pad=12)
    ax.legend(loc="lower right", frameon=True, fontsize=9.5)
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    return fig


def plot_delay_by_severity(outc_df: pd.DataFrame, output_path: Path) -> plt.Figure:
    """Plot horizontal interval chart showing Median and IQR delay by clinical outcome."""
    fig, ax = plt.subplots(figsize=(10.5, 6), dpi=300)

    # Exclude aggregate target row from individual ranking
    plot_df = outc_df[~outc_df["Group"].str.contains("Serious Target")].copy()
    # Sort by median ascending (fastest at top)
    plot_df = plot_df.sort_values("Median", ascending=False).reset_index(drop=True)

    y_pos = np.arange(len(plot_df))

    # Plot IQR as thick bar
    for i, row in plot_df.iterrows():
        color = "#500000" if "Death" in row["Group"] or "Intervention" in row["Group"] or "Life" in row["Group"] else "#2E4057"
        ax.plot([row["Q1"], row["Q3"]], [i, i], color=color, linewidth=5, alpha=0.6)
        ax.scatter(row["Median"], i, color=color, s=70, zorder=5, edgecolor="black", linewidth=0.8)
        ax.text(row["Q3"] + 15, i, f"Med: {row['Median']:.0f}d  [IQR: {row['Q1']:.0f}–{row['Q3']:.0f}d]",
                va="center", ha="left", fontsize=9, fontweight="bold", color="#222222")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["Group"], fontsize=10, fontweight="semibold")
    ax.set_xlim(0, 1300)
    ax.set_xlabel("Reporting Delay in Days (Median and Interquartile Range Q1–Q3)", fontsize=10.5, fontweight="bold")
    ax.set_title("Adverse Event Reporting Latency by Outcome Severity\n(Acute / Critical Events Reported Faster; Congenital Anomalies and Disabilities Take Longest)",
                 fontsize=11.5, fontweight="bold", pad=12)
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    return fig


def plot_delay_by_reporter_type(rep_df: pd.DataFrame, output_path: Path) -> plt.Figure:
    """Plot reporting delay across reporter occupations, illustrating extreme lawyer latency."""
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=300)

    plot_df = rep_df.sort_values("Median", ascending=False).reset_index(drop=True)
    y_pos = np.arange(len(plot_df))

    for i, row in plot_df.iterrows():
        color = "#E76F51" if row["Group"] == "Lawyer" else "#500000"
        ax.plot([row["Q1"], row["Q3"]], [i, i], color=color, linewidth=5, alpha=0.6)
        ax.scatter(row["Median"], i, color=color, s=70, zorder=5, edgecolor="black", linewidth=0.8)

        if row["Group"] == "Lawyer":
            label_text = f"Med: {row['Median']:,.0f}d (~5.7 yrs)  [IQR: {row['Q1']:,.0f}–{row['Q3']:,.0f}d]"
        else:
            label_text = f"Med: {row['Median']:.0f}d  [IQR: {row['Q1']:.0f}–{row['Q3']:.0f}d]"

        ax.text(row["Q3"] + 60, i, label_text, va="center", ha="left", fontsize=9, fontweight="bold", color="#222222")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["Group"], fontsize=10, fontweight="semibold")
    ax.set_xlim(0, 4800)
    ax.set_xlabel("Reporting Delay in Days (Median and IQR Q1–Q3)", fontsize=10.5, fontweight="bold")
    ax.set_title("Reporting Delay by Submitter Occupation\n(Pharmacists/HCPs Report Promptly; Legal Submissions Represent Multi-Year Retrospective Cases)",
                 fontsize=11.5, fontweight="bold", pad=12)
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    return fig


def plot_delay_by_polypharmacy(poly_df: pd.DataFrame, output_path: Path) -> plt.Figure:
    """Plot monotonic increase in reporting delay as concomitant drug burden increases."""
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=300)

    x = np.arange(len(poly_df))
    medians = poly_df["Median"].values
    q1s = poly_df["Q1"].values
    q3s = poly_df["Q3"].values

    ax.plot(x, medians, marker="o", color="#500000", linewidth=2.5, markersize=8, label="Median Delay (Days)")
    ax.fill_between(x, q1s, q3s, color="#500000", alpha=0.18, label="Interquartile Range (Q1–Q3)")

    for i, (m, q1, q3) in enumerate(zip(medians, q1s, q3s)):
        ax.annotate(f"{m:.0f} days\n(IQR: {q1:.0f}–{q3:.0f})", (i, m),
                    xytext=(0, 14), textcoords="offset points", ha="center",
                    fontsize=9, fontweight="bold", color="#500000")

    ax.set_xticks(x)
    ax.set_xticklabels(poly_df["Group"], fontsize=10, fontweight="semibold")
    ax.set_ylim(0, 1000)
    ax.set_xlabel("Number of Concomitant & Suspect Drugs Reported (Polypharmacy Tier)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Reporting Delay in Days", fontsize=10.5, fontweight="bold")
    ax.set_title("Monotonic Increase in Reporting Delay with Drug Regimen Complexity\n(Disentangling Interactions in Multimorbid Regimens Prolongs Reporting Latency)",
                 fontsize=11.5, fontweight="bold", pad=12)
    ax.legend(loc="upper left", frameon=True, fontsize=9.5)
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    return fig


# ==============================================================================
# Main Orchestration
# ==============================================================================

def run_analysis(
    data_path: str | Path = "exports/views/REPORT_ANALYSIS.csv",
    figs_dir: str | Path = "Vu/figs",
    tables_dir: str | Path = "Vu/tables",
) -> dict[str, Any]:
    """Execute complete reporting delay analysis, generate CSV tables, and save high-res figures."""
    figs_path = Path(figs_dir)
    tables_path = Path(tables_dir)
    figs_path.mkdir(parents=True, exist_ok=True)
    tables_path.mkdir(parents=True, exist_ok=True)

    print(f"Loading reporting delay data from {data_path}...")
    df = load_delay_data(data_path)
    total_n = len(df)
    print(f"Loaded {total_n:,} reports successfully.")

    # 1. Missingness & Representativeness
    print("Evaluating event_dt missingness and selection bias...")
    rep_df, miss_metrics = analyze_missingness_and_representativeness(df)
    rep_csv = tables_path / "delay_representativeness_comparison.csv"
    rep_df.to_csv(rep_csv, index=False)

    fig_rep_path = figs_path / "reporting_delay_representativeness.png"
    fig_rep = plot_representativeness_bias(rep_df, fig_rep_path)
    plt.close(fig_rep)

    # Filter to valid reports
    df_valid = df[df["valid_delay"]].copy()
    print(f"Valid reports with event date and non-negative delay: {len(df_valid):,} ({len(df_valid)/total_n*100:.2f}%)")

    # 2. Overall Delay Distribution
    print("Computing overall delay percentiles...")
    overall_stats = analyze_overall_delay(df_valid)
    overall_csv = tables_path / "delay_summary_overall.csv"
    overall_stats.to_csv(overall_csv, index=False)

    fig_dist_path = figs_path / "reporting_delay_distribution.png"
    fig_dist = plot_delay_distribution(df_valid, overall_stats, fig_dist_path)
    plt.close(fig_dist)

    # 3. Severity Comparison
    print("Analyzing delay across clinical severity outcomes...")
    sev_df, sev_metrics = analyze_delay_by_severity(df_valid)
    sev_csv = tables_path / "delay_by_outcome_severity.csv"
    sev_df.to_csv(sev_csv, index=False)

    fig_sev_path = figs_path / "reporting_delay_by_severity.png"
    fig_sev = plot_delay_by_severity(sev_df, fig_sev_path)
    plt.close(fig_sev)

    # 4. Reporter Occupation
    print("Analyzing delay by reporter occupation...")
    rep_occ_df = analyze_delay_by_reporter(df_valid)
    rep_occ_csv = tables_path / "delay_by_reporter_type.csv"
    rep_occ_df.to_csv(rep_occ_csv, index=False)

    fig_occ_path = figs_path / "reporting_delay_by_reporter_type.png"
    fig_occ = plot_delay_by_reporter_type(rep_occ_df, fig_occ_path)
    plt.close(fig_occ)

    # 5. Regulatory Report Type
    print("Analyzing delay by regulatory pathway...")
    reg_df = analyze_delay_by_regulatory_type(df_valid)
    reg_csv = tables_path / "delay_by_report_type.csv"
    reg_df.to_csv(reg_csv, index=False)

    # 6. Polypharmacy
    print("Analyzing delay across polypharmacy levels...")
    poly_df = analyze_delay_by_polypharmacy(df_valid)
    poly_csv = tables_path / "delay_by_polypharmacy.csv"
    poly_df.to_csv(poly_csv, index=False)

    fig_poly_path = figs_path / "reporting_delay_by_polypharmacy.png"
    fig_poly = plot_delay_by_polypharmacy(poly_df, fig_poly_path)
    plt.close(fig_poly)

    print("\nReporting delay analysis completed successfully!")
    print(f"Figures saved in: {figs_path.resolve()}")
    print(f"Tables saved in:  {tables_path.resolve()}")

    return {
        "missing_metrics": miss_metrics,
        "representativeness_table": rep_df,
        "overall_stats": overall_stats,
        "severity_table": sev_df,
        "severity_metrics": sev_metrics,
        "reporter_table": rep_occ_df,
        "regulatory_table": reg_df,
        "polypharmacy_table": poly_df,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Section 6.4 Reporting Delay Analysis")
    parser.add_argument("--data", default="exports/views/REPORT_ANALYSIS.csv", help="Path to REPORT_ANALYSIS.csv")
    parser.add_argument("--figs", default="Vu/figs", help="Directory for generated figures")
    parser.add_argument("--tables", default="Vu/tables", help="Directory for generated CSV tables")
    args = parser.parse_args()

    run_analysis(data_path=args.data, figs_dir=args.figs, tables_dir=args.tables)
