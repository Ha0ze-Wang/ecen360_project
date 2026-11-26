"""Reporter Profile analysis for FDA AEMS (FAERS) dataset.

Covers section 4.1.3:
- Explore who files the reports (Physicians, Pharmacists, Consumers, Lawyers, Other Health Professionals).
- Examine the reporter country distribution and international reporting concentration.
- Analyze longitudinal quarterly shifts in reporter type mix across 2024Q3 to 2025Q2.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Canonical FDA occupation codes and full descriptive names
OCCUPATION_MAP = {
    "CN": "Consumer",
    "HP": "Health Professional",
    "MD": "Physician",
    "PH": "Pharmacist",
    "LW": "Lawyer",
    "Missing": "Missing / Unspecified",
}

OCCUPATION_ORDER = ["Consumer", "Health Professional", "Physician", "Pharmacist", "Lawyer", "Missing / Unspecified"]

OCCUPATION_COLORS = {
    "Consumer": "#500000",            # Texas A&M Maroon
    "Health Professional": "#2E4057",  # Slate Navy
    "Physician": "#048A81",            # Teal / Pine Green
    "Pharmacist": "#F4A261",           # Warm Amber
    "Lawyer": "#9B59B6",               # Muted Purple
    "Missing / Unspecified": "#95A5A6" # Cool Gray
}

QUARTERS = ["2024Q3", "2024Q4", "2025Q1", "2025Q2"]


def load_reporter_data(data_path: str | Path = "exports/cleaned/DEMO.csv") -> pd.DataFrame:
    """Load required columns from DEMO or REPORT_ANALYSIS exports and parse dates.

    Parameters
    ----------
    data_path : str or Path
        Path to cleaned DEMO.csv or REPORT_ANALYSIS.csv.

    Returns
    -------
    pd.DataFrame
        DataFrame with standardized columns: 'primaryid', 'occp_cod', 'occupation',
        'reporter_country', 'fda_dt', and 'quarter'.
    """
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found at {path.resolve()}")

    usecols = ["primaryid", "occp_cod", "reporter_country", "fda_dt"]
    df = pd.read_csv(path, usecols=usecols, dtype={"primaryid": "string", "occp_cod": "string", "reporter_country": "string"})

    # Parse FDA receive date
    if df["fda_dt"].dtype == "object" and df["fda_dt"].str.contains("-", na=False).any():
        df["fda_dt"] = pd.to_datetime(df["fda_dt"], errors="coerce")
    else:
        df["fda_dt"] = pd.to_datetime(df["fda_dt"].astype(str), format="%Y%m%d", errors="coerce")

    # Construct calendar quarter label
    df["quarter"] = (
        df["fda_dt"].dt.year.astype("Int64").astype(str)
        + "Q"
        + df["fda_dt"].dt.quarter.astype("Int64").astype(str)
    )

    # Standardize occupation codes and readable labels
    clean_occp = df["occp_cod"].fillna("Missing")
    df["occupation"] = clean_occp.map(OCCUPATION_MAP).fillna(clean_occp)
    df["occp_cod_clean"] = clean_occp

    return df


def analyze_reporter_occupations(df: pd.DataFrame) -> pd.DataFrame:
    """Analyze overall distribution of report submitters by occupation.

    Returns a summary DataFrame with counts, fractions of total reports,
    and fractions among reports with known occupation.
    """
    total_reports = len(df)
    known_mask = df["occp_cod_clean"] != "Missing"
    known_reports = known_mask.sum()

    summary = []
    for label in OCCUPATION_ORDER:
        code_sub = [k for k, v in OCCUPATION_MAP.items() if v == label]
        code = code_sub[0] if code_sub else label
        cnt = (df["occupation"] == label).sum()
        pct_all = (cnt / total_reports) * 100.0
        pct_known = (cnt / known_reports) * 100.0 if label != "Missing / Unspecified" else np.nan

        summary.append({
            "occp_code": code,
            "occupation": label,
            "report_count": cnt,
            "pct_all_reports": round(pct_all, 2),
            "pct_known_reports": round(pct_known, 2) if not np.isnan(pct_known) else np.nan,
        })

    summary_df = pd.DataFrame(summary)
    return summary_df


def analyze_country_distribution(df: pd.DataFrame, top_n: int = 20) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Analyze geographic distribution of reporting countries and calculate coverage.

    Returns
    -------
    top_countries_df : pd.DataFrame
        Top N countries with report count, proportion, and cumulative coverage percentage.
    metrics : dict
        High-level metrics including total distinct countries, missingness, and
        thresholds for 50%, 80%, 90%, and 95% coverage.
    """
    total_reports = len(df)
    missing_countries = int(df["reporter_country"].isna().sum())
    unique_countries = int(df["reporter_country"].nunique())

    vc = df["reporter_country"].value_counts(dropna=False)
    cum_pct = (vc.cumsum() / total_reports) * 100.0

    top_df = pd.DataFrame({
        "country": vc.index.fillna("Missing"),
        "report_count": vc.values,
        "pct_total": (vc.values / total_reports) * 100.0,
        "cum_pct": cum_pct.values,
    }).head(top_n)

    metrics = {
        "total_reports": total_reports,
        "unique_countries": unique_countries,
        "missing_countries": missing_countries,
        "missing_country_pct": (missing_countries / total_reports) * 100.0,
        "us_report_count": int(vc.get("US", 0)),
        "us_share_pct": (vc.get("US", 0) / total_reports) * 100.0,
        "top5_share_pct": float(cum_pct.iloc[4]) if len(cum_pct) >= 5 else np.nan,
        "top10_share_pct": float(cum_pct.iloc[9]) if len(cum_pct) >= 10 else np.nan,
        "countries_for_80_pct": int((cum_pct <= 80.0).sum() + 1),
        "countries_for_90_pct": int((cum_pct <= 90.0).sum() + 1),
        "countries_for_95_pct": int((cum_pct <= 95.0).sum() + 1),
    }

    return top_df, metrics


def analyze_quarterly_mix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate quarterly distribution of reporter types across study quarters.

    Returns
    -------
    counts_df : pd.DataFrame
        Cross-tabulation counts of quarters by occupation.
    props_df : pd.DataFrame
        Row-normalized percentage distribution (% within each quarter).
    """
    df_study = df[df["quarter"].isin(QUARTERS)].copy()

    counts = pd.crosstab(
        df_study["quarter"],
        df_study["occupation"],
        margins=False,
    )
    # Reindex columns to standard order
    counts = counts.reindex(columns=[c for c in OCCUPATION_ORDER if c in counts.columns], fill_value=0)

    props = counts.div(counts.sum(axis=1), axis=0) * 100.0
    return counts, props


def analyze_reporter_by_country(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Analyze how reporter occupation mix differs across the top reporting countries."""
    top_countries = df["reporter_country"].value_counts().head(top_n).index.tolist()
    df_top = df[df["reporter_country"].isin(top_countries)].copy()

    counts = pd.crosstab(
        df_top["reporter_country"],
        df_top["occupation"],
    )
    counts = counts.reindex(index=top_countries, columns=[c for c in OCCUPATION_ORDER if c in counts.columns], fill_value=0)
    props = counts.div(counts.sum(axis=1), axis=0) * 100.0
    return props


# ==============================================================================
# Visualization Routines
# ==============================================================================

def plot_occupation_distribution(occ_summary: pd.DataFrame, output_path: Path) -> plt.Figure:
    """Plot bar chart of reporter occupations with counts and percentage labels."""
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=300)

    # Plot in reverse order for descending top-to-bottom display
    plot_df = occ_summary.iloc[::-1].reset_index(drop=True)
    colors = [OCCUPATION_COLORS.get(label, "#500000") for label in plot_df["occupation"]]

    bars = ax.barh(plot_df["occupation"], plot_df["report_count"], color=colors, height=0.62, edgecolor="black", linewidth=0.6)

    total_reports = occ_summary["report_count"].sum()
    max_count = plot_df["report_count"].max()

    for bar, (_, row) in zip(bars, plot_df.iterrows()):
        width = bar.get_width()
        pct_all = row["pct_all_reports"]
        if pd.notna(row["pct_known_reports"]):
            label_text = f" {width:,}  ({pct_all:.1f}% all | {row['pct_known_reports']:.1f}% known)"
        else:
            label_text = f" {width:,}  ({pct_all:.1f}%)"
        ax.text(width + (max_count * 0.012), bar.get_y() + bar.get_height() / 2, label_text,
                va="center", ha="left", fontsize=9.5, fontweight="semibold", color="#222222")

    ax.set_xlim(0, max_count * 1.35)
    ax.set_xlabel("Number of Reports", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_ylabel("Reporter Occupation Category", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_title(f"FDA AEMS Report Volume by Reporter Occupation (N = {total_reports:,})",
                 fontsize=12, fontweight="bold", pad=12)

    ax.grid(axis="x", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    plt.tight_layout()

    fig.savefig(output_path, bbox_inches="tight")
    return fig


def plot_country_distribution(top_countries: pd.DataFrame, metrics: dict[str, Any], output_path: Path) -> plt.Figure:
    """Plot dual-panel figure: top 15 reporter countries and cumulative Pareto coverage curve."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.8), dpi=300, gridspec_kw={"width_ratios": [1.2, 1.0]})

    # Panel 1: Top 15 Countries
    top15 = top_countries.head(15).iloc[::-1].reset_index(drop=True)
    bars = ax1.barh(top15["country"], top15["report_count"], color="#500000", height=0.65, edgecolor="black", linewidth=0.6)

    max_c = top15["report_count"].max()
    for bar, (_, row) in zip(bars, top15.iterrows()):
        width = bar.get_width()
        ax1.text(width + (max_c * 0.015), bar.get_y() + bar.get_height() / 2,
                 f" {width:,} ({row['pct_total']:.1f}%)",
                 va="center", ha="left", fontsize=8.5, fontweight="semibold")

    ax1.set_xlim(0, max_c * 1.25)
    ax1.set_xlabel("Number of Reports", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Reporter Country Code (ISO)", fontsize=10.5, fontweight="bold")
    ax1.set_title("Top 15 Reporting Countries", fontsize=11.5, fontweight="bold")
    ax1.grid(axis="x", linestyle="--", alpha=0.5)
    ax1.set_axisbelow(True)

    # Panel 2: Cumulative Pareto Coverage
    ranks = np.arange(1, len(top_countries) + 1)
    ax2.plot(ranks, top_countries["cum_pct"], marker="o", color="#500000", linewidth=2.2, markersize=5)
    ax2.axhline(80, color="#E76F51", linestyle="--", linewidth=1.2, label=f"80% Coverage ({metrics['countries_for_80_pct']} countries)")
    ax2.axhline(90, color="#2E4057", linestyle="--", linewidth=1.2, label=f"90% Coverage ({metrics['countries_for_90_pct']} countries)")
    ax2.axhline(95, color="#048A81", linestyle="--", linewidth=1.2, label=f"95% Coverage ({metrics['countries_for_95_pct']} countries)")

    ax2.set_xlim(0.5, len(top_countries) + 0.5)
    ax2.set_ylim(50, 102)
    ax2.set_xticks(range(1, len(top_countries) + 1, 2))
    ax2.set_xlabel("Top N Countries Ranked", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Cumulative Reports Covered (%)", fontsize=10.5, fontweight="bold")
    ax2.set_title("Cumulative Coverage Across Top 20 Countries", fontsize=11.5, fontweight="bold")
    ax2.legend(loc="lower right", frameon=True, fontsize=9)
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.suptitle(f"Geographic Distribution of FDA AEMS Reports ({metrics['unique_countries']} Total Countries)",
                 fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout()

    fig.savefig(output_path, bbox_inches="tight")
    return fig


def plot_quarterly_trends(counts: pd.DataFrame, props: pd.DataFrame, output_path: Path) -> plt.Figure:
    """Plot quarterly evolution of reporter types: 100% stacked bar & trend lines."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.5), dpi=300)

    # Left: 100% Stacked Bar Chart
    bottom = np.zeros(len(props))
    for col in OCCUPATION_ORDER:
        if col in props.columns:
            values = props[col].values
            color = OCCUPATION_COLORS.get(col, "#500000")
            ax1.bar(props.index, values, bottom=bottom, label=col, color=color, width=0.55, edgecolor="white", linewidth=0.7)
            bottom += values

    ax1.set_ylim(0, 100)
    ax1.set_ylabel("Share of Quarterly Reports (%)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("FDA Receive Quarter", fontsize=10.5, fontweight="bold")
    ax1.set_title("Quarterly Reporter Type Composition (100% Stacked)", fontsize=11.5, fontweight="bold")
    ax1.legend(loc="upper right", bbox_to_anchor=(1.0, 1.0), framealpha=0.95, fontsize=8.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    ax1.set_axisbelow(True)

    # Right: Trajectory lines for each occupation
    markers = {"Consumer": "s", "Health Professional": "^", "Physician": "o", "Pharmacist": "d", "Lawyer": "v", "Missing / Unspecified": "x"}
    for col in OCCUPATION_ORDER:
        if col in props.columns:
            color = OCCUPATION_COLORS.get(col, "#500000")
            marker = markers.get(col, "o")
            ax2.plot(props.index, props[col], marker=marker, linewidth=2.0, markersize=7, label=col, color=color)

            # Annotate endpoints
            first_val = props[col].iloc[0]
            last_val = props[col].iloc[-1]
            ax2.annotate(f"{last_val:.1f}%", (props.index[-1], last_val),
                         xytext=(6, -2), textcoords="offset points", fontsize=8.5, fontweight="bold", color=color)

    ax2.set_ylim(-1, 52)
    ax2.set_ylabel("Quarterly Share (%)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("FDA Receive Quarter", fontsize=10.5, fontweight="bold")
    ax2.set_title("Trajectory of Reporter Types Across Study Quarters", fontsize=11.5, fontweight="bold")
    ax2.legend(loc="upper right", frameon=True, fontsize=8.5)
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.suptitle("Quarterly Stability and Shift in Reporter Types (2024 Q3 – 2025 Q2)",
                 fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout()

    fig.savefig(output_path, bbox_inches="tight")
    return fig


def plot_reporter_by_country(props_country: pd.DataFrame, output_path: Path) -> plt.Figure:
    """Plot 100% horizontal stacked bar chart contrasting reporter types across top 10 countries."""
    fig, ax = plt.subplots(figsize=(11, 6), dpi=300)

    # Invert order so rank 1 (US) appears at top
    plot_df = props_country.iloc[::-1]
    left = np.zeros(len(plot_df))

    for col in OCCUPATION_ORDER:
        if col in plot_df.columns:
            values = plot_df[col].values
            color = OCCUPATION_COLORS.get(col, "#500000")
            ax.barh(plot_df.index, values, left=left, label=col, color=color, height=0.62, edgecolor="white", linewidth=0.8)
            left += values

    ax.set_xlim(0, 100)
    ax.set_xlabel("Proportion of Reports within Country (%)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Top 10 Reporting Countries", fontsize=11, fontweight="bold")
    ax.set_title("Reporter Type Composition Across Top 10 Reporting Countries\n(Contrasting Direct-to-Consumer vs. Clinician-Dominated Pharmacovigilance)",
                 fontsize=12, fontweight="bold", pad=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=True, fontsize=9.5)
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    return fig


# ==============================================================================
# Main Orchestration & Artifact Generation
# ==============================================================================

def run_analysis(
    data_path: str | Path = "exports/cleaned/DEMO.csv",
    figs_dir: str | Path = "Vu/figs",
    tables_dir: str | Path = "Vu/tables",
) -> dict[str, Any]:
    """Execute complete analysis, generate summary tables, and save high-res figures."""
    figs_path = Path(figs_dir)
    tables_path = Path(tables_dir)
    figs_path.mkdir(parents=True, exist_ok=True)
    tables_path.mkdir(parents=True, exist_ok=True)

    print(f"Loading reporter data from {data_path}...")
    df = load_reporter_data(data_path)
    total_n = len(df)
    print(f"Loaded {total_n:,} reports successfully.")

    # 1. Occupation Analysis
    print("Computing occupation distribution...")
    occ_summary = analyze_reporter_occupations(df)
    occ_csv = tables_path / "reporter_occupation_summary.csv"
    occ_summary.to_csv(occ_csv, index=False)

    fig1_path = figs_path / "reporter_occupation_distribution.png"
    fig1 = plot_occupation_distribution(occ_summary, fig1_path)
    plt.close(fig1)

    # 2. Country Analysis
    print("Computing country distribution and coverage metrics...")
    top_countries, country_metrics = analyze_country_distribution(df, top_n=20)
    country_csv = tables_path / "reporter_country_top20.csv"
    top_countries.to_csv(country_csv, index=False)

    fig2_path = figs_path / "reporter_country_distribution.png"
    fig2 = plot_country_distribution(top_countries, country_metrics, fig2_path)
    plt.close(fig2)

    # 3. Quarterly Mix
    print("Computing longitudinal quarterly mix...")
    q_counts, q_props = analyze_quarterly_mix(df)
    q_counts_csv = tables_path / "reporter_quarterly_counts.csv"
    q_props_csv = tables_path / "reporter_quarterly_percentages.csv"
    q_counts.to_csv(q_counts_csv)
    q_props.to_csv(q_props_csv)

    fig3_path = figs_path / "reporter_mix_quarterly_trends.png"
    fig3 = plot_quarterly_trends(q_counts, q_props, fig3_path)
    plt.close(fig3)

    # 4. Reporter by Top Countries
    print("Computing reporter breakdown across top countries...")
    country_mix_props = analyze_reporter_by_country(df, top_n=10)
    country_mix_csv = tables_path / "reporter_mix_by_top10_countries.csv"
    country_mix_props.to_csv(country_mix_csv)

    fig4_path = figs_path / "reporter_mix_by_top_countries.png"
    fig4 = plot_reporter_by_country(country_mix_props, fig4_path)
    plt.close(fig4)

    print("\nAll figures and tables generated successfully!")
    print(f"Figures saved in: {figs_path.resolve()}")
    print(f"Tables saved in:  {tables_path.resolve()}")

    return {
        "occ_summary": occ_summary,
        "top_countries": top_countries,
        "country_metrics": country_metrics,
        "quarterly_counts": q_counts,
        "quarterly_props": q_props,
        "country_mix_props": country_mix_props,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run EDA 4.1.3 Reporter Profile Analysis")
    parser.add_argument("--data", default="exports/cleaned/DEMO.csv", help="Path to cleaned DEMO.csv")
    parser.add_argument("--figs", default="Vu/figs", help="Directory for generated figures")
    parser.add_argument("--tables", default="Vu/tables", help="Directory for generated CSV tables")
    args = parser.parse_args()

    run_analysis(data_path=args.data, figs_dir=args.figs, tables_dir=args.tables)
