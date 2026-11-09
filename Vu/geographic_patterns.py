"""Geographic Reporting Patterns analysis for FDA AEMS (FAERS) dataset.

Covers Section 6.7:
- Investigate whether reporting patterns differ across countries.
- Compare the mix of reported drugs, outcome severity, and reporter types across top countries.
- Identify drugs reported almost exclusively from one country (extreme geographic concentration).
- Analyze regulatory, clinical, and marketing factors explaining geographic concentration.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


TOP_COUNTRIES = ["US", "CA", "JP", "GB", "FR", "CN", "DE", "IT", "ES", "AU"]

COUNTRY_NAMES = {
    "US": "United States",
    "CA": "Canada",
    "JP": "Japan",
    "GB": "Great Britain",
    "FR": "France",
    "CN": "China",
    "DE": "Germany",
    "IT": "Italy",
    "ES": "Spain",
    "AU": "Australia",
}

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
    "Physician": "#048A81",            # Teal
    "Pharmacist": "#F4A261",           # Amber
    "Lawyer": "#9B59B6",               # Purple
    "Missing / Unspecified": "#95A5A6" # Gray
}


def load_geographic_data(
    report_path: str | Path = "exports/views/REPORT_ANALYSIS.csv",
    drug_path: str | Path = "exports/cleaned/DRUG.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load report-level view and drug-level records.

    Returns
    -------
    reports_df : pd.DataFrame
        Demographic and severity metrics by report.
    drugs_df : pd.DataFrame
        Active ingredient records by report.
    """
    rep_cols = [
        "primaryid", "reporter_country", "occp_cod", "target_DE_HO",
        "outc_DE", "outc_HO", "outc_LT", "outc_DS", "outc_CA", "outc_RI", "n_outcomes"
    ]
    reports = pd.read_csv(report_path, usecols=rep_cols, dtype={"primaryid": "string", "reporter_country": "string", "occp_cod": "string"})

    # Clean categories
    reports["occp_clean"] = reports["occp_cod"].fillna("Missing").map(OCCUPATION_MAP).fillna("Missing / Unspecified")
    reports["target_DE_HO_num"] = pd.to_numeric(reports["target_DE_HO"], errors="coerce")
    reports["death"] = (reports["outc_DE"] == "True").astype(float)
    reports["hosp"] = (reports["outc_HO"] == "True").astype(float)
    reports["has_outcome"] = (pd.to_numeric(reports["n_outcomes"], errors="coerce") > 0).astype(float)

    # Load drugs
    drug_cols = ["primaryid", "prod_ai"]
    drugs = pd.read_csv(drug_path, usecols=drug_cols, dtype={"primaryid": "string", "prod_ai": "string"})
    drugs = drugs.dropna(subset=["prod_ai"]).drop_duplicates()

    # Split combination ingredients
    drugs["ingredient"] = drugs["prod_ai"].str.upper().str.split("\\")
    drugs = drugs.explode("ingredient")
    drugs["ingredient"] = drugs["ingredient"].str.strip()
    drugs = drugs[drugs["ingredient"].ne("")].drop_duplicates()

    return reports, drugs


def analyze_severity_by_country(reports: pd.DataFrame, top_countries: list[str] = TOP_COUNTRIES) -> pd.DataFrame:
    """Analyze outcome severity rates across the top reporting countries."""
    df_top = reports[reports["reporter_country"].isin(top_countries)].copy()

    summary = df_top.groupby("reporter_country").agg(
        reports=("primaryid", "count"),
        outc_records=("has_outcome", "sum"),
        outc_coverage=("has_outcome", lambda s: s.mean() * 100.0),
        target_labeled_pct=("target_DE_HO_num", lambda s: s.mean() * 100.0),
        death_labeled_pct=("death", lambda s: s[df_top.loc[s.index, "target_DE_HO_num"].notna()].mean() * 100.0),
        death_overall_pct=("death", lambda s: s.mean() * 100.0),
        hosp_labeled_pct=("hosp", lambda s: s[df_top.loc[s.index, "target_DE_HO_num"].notna()].mean() * 100.0),
        hosp_overall_pct=("hosp", lambda s: s.mean() * 100.0),
    ).loc[top_countries].reset_index()

    summary["country_name"] = summary["reporter_country"].map(COUNTRY_NAMES)
    return summary.round(2)


def analyze_reporter_mix_by_country(reports: pd.DataFrame, top_countries: list[str] = TOP_COUNTRIES) -> pd.DataFrame:
    """Cross-tabulate submitter occupation mix across top countries."""
    df_top = reports[reports["reporter_country"].isin(top_countries)].copy()

    counts = pd.crosstab(df_top["reporter_country"], df_top["occp_clean"])
    counts = counts.reindex(index=top_countries, columns=[c for c in OCCUPATION_ORDER if c in counts.columns], fill_value=0)
    props = counts.div(counts.sum(axis=1), axis=0) * 100.0
    return props.round(2)


def analyze_drug_mix_and_concentration(
    reports: pd.DataFrame,
    drugs: pd.DataFrame,
    top_countries: list[str] = TOP_COUNTRIES,
    min_global_reports: int = 500,
    concentration_threshold: float = 80.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Analyze top reported drugs per country and detect extreme geographic concentration."""
    # Link ingredient records to reporter country
    merged = drugs.merge(reports[["primaryid", "reporter_country"]], on="primaryid", how="inner")

    # Global ingredient counts
    global_counts = merged.groupby("ingredient").agg(
        global_reports=("primaryid", "nunique"),
        country_count=("reporter_country", "nunique")
    ).reset_index()

    # Ingredient by country counts
    country_counts = merged.groupby(["ingredient", "reporter_country"]).agg(
        country_reports=("primaryid", "nunique")
    ).reset_index()

    shares = country_counts.merge(global_counts, on="ingredient", how="inner")
    shares["country_pct"] = (shares["country_reports"] / shares["global_reports"]) * 100.0
    shares["country_name"] = shares["reporter_country"].map(COUNTRY_NAMES).fillna(shares["reporter_country"])

    # 1. Top 5 ingredients for each top country
    top_drugs_list = []
    for c in top_countries:
        c_sub = shares[shares["reporter_country"] == c].sort_values("country_reports", ascending=False).head(5)
        c_sub["rank"] = range(1, len(c_sub) + 1)
        top_drugs_list.append(c_sub)
    top_drugs_df = pd.concat(top_drugs_list, ignore_index=True)

    # 2. Extreme concentration (>= min_global_reports and >= concentration_threshold)
    filtered = shares[shares["global_reports"] >= min_global_reports].copy()
    extreme_conc = filtered[filtered["country_pct"] >= concentration_threshold].sort_values(
        ["country_pct", "global_reports"], ascending=[False, False]
    ).reset_index(drop=True)

    return top_drugs_df, extreme_conc


# ==============================================================================
# Visualization Routines
# ==============================================================================

def plot_outcome_severity_by_country(sev_df: pd.DataFrame, output_path: Path) -> plt.Figure:
    """Plot grouped bar chart comparing clinical severity rates across top 10 countries."""
    fig, ax = plt.subplots(figsize=(12, 5.8), dpi=300)

    x = np.arange(len(sev_df))
    width = 0.26

    rects1 = ax.bar(x - width, sev_df["target_labeled_pct"], width, label="Serious Target (Death/Hosp)",
                    color="#500000", edgecolor="black", linewidth=0.6)
    rects2 = ax.bar(x, sev_df["hosp_labeled_pct"], width, label="Inpatient Hospitalization",
                    color="#2E4057", edgecolor="black", linewidth=0.6)
    rects3 = ax.bar(x + width, sev_df["death_labeled_pct"], width, label="Patient Death",
                    color="#E76F51", edgecolor="black", linewidth=0.6)

    # Annotate values
    for rect in rects1:
        h = rect.get_height()
        ax.annotate(f"{h:.1f}%", (rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8, fontweight="bold")
    for rect in rects3:
        h = rect.get_height()
        ax.annotate(f"{h:.1f}%", (rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8, fontweight="bold", color="#900C3F")

    ax.set_xticks(x)
    labels = [f"{c}\n({COUNTRY_NAMES.get(c, c)})" for c in sev_df["reporter_country"]]
    ax.set_xticklabels(labels, fontsize=9.5, fontweight="semibold")
    ax.set_ylim(0, 68)
    ax.set_ylabel("Outcome Rate among Labeled Reports (%)", fontsize=10.5, fontweight="bold")
    ax.set_title("Adverse Event Outcome Severity across Top 10 Reporting Countries\n(Japan & France Exhibit High Clinical Severity; Great Britain & Canada Exhibit Milder Severity)",
                 fontsize=11.5, fontweight="bold", pad=12)
    ax.legend(loc="upper right", frameon=True, fontsize=9.5)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    return fig


def plot_reporter_mix_by_country(mix_df: pd.DataFrame, output_path: Path) -> plt.Figure:
    """Plot 100% horizontal stacked bar chart contrasting submitter mix across top 10 countries."""
    fig, ax = plt.subplots(figsize=(11, 5.8), dpi=300)

    plot_df = mix_df.iloc[::-1]
    left = np.zeros(len(plot_df))

    for col in OCCUPATION_ORDER:
        if col in plot_df.columns:
            values = plot_df[col].values
            color = OCCUPATION_COLORS.get(col, "#500000")
            ax.barh(plot_df.index, values, left=left, label=col, color=color, height=0.62, edgecolor="white", linewidth=0.8)
            left += values

    # Format y labels with country names
    y_pos = np.arange(len(plot_df))
    ax.set_yticks(y_pos)
    y_labels = [f"{c} ({COUNTRY_NAMES.get(c, c)})" for c in plot_df.index]
    ax.set_yticklabels(y_labels, fontsize=9.5, fontweight="semibold")

    ax.set_xlim(0, 100)
    ax.set_xlabel("Proportion of Reports within Country (%)", fontsize=10.5, fontweight="bold")
    ax.set_title("Submitter Occupation Composition Across Top 10 Reporting Countries\n(Contrasting Direct-to-Consumer Systems in US/GB vs. Clinician-Dominated Pharmacovigilance in JP/FR/DE)",
                 fontsize=11.5, fontweight="bold", pad=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=True, fontsize=9)
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    return fig


def plot_extreme_drug_concentrations(extreme_df: pd.DataFrame, output_path: Path) -> plt.Figure:
    """Plot horizontal lollipop / bar chart of drugs with extreme geographic concentration."""
    fig, ax = plt.subplots(figsize=(11, 6.5), dpi=300)

    plot_df = extreme_df.head(15).iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(plot_df))

    country_colors = {"US": "#500000", "CA": "#2E4057", "CN": "#E76F51", "JP": "#048A81"}
    colors = [country_colors.get(c, "#500000") for c in plot_df["reporter_country"]]

    bars = ax.barh(y_pos, plot_df["country_pct"], color=colors, height=0.55, edgecolor="black", linewidth=0.6)

    for i, row in plot_df.iterrows():
        cnt = int(row["country_reports"])
        tot = int(row["global_reports"])
        pct = row["country_pct"]
        c_code = row["reporter_country"]
        label_text = f" {pct:.1f}% ({cnt:,} / {tot:,} rpts)  [{c_code}]"
        ax.text(pct + 0.5, i, label_text, va="center", ha="left", fontsize=8.5, fontweight="bold", color="#222222")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["ingredient"], fontsize=9, fontweight="semibold")
    ax.set_xlim(70, 122)
    ax.set_xlabel("Share of Global Reports Originating from Single Country (%)", fontsize=10.5, fontweight="bold")
    ax.set_title("Drugs with Extreme Geographic Concentration (>=80% from a Single Country, N >= 500)\n(Driven by Exclusive Regional Approvals, Domestic Biologics, and Direct-to-Consumer Advertising)",
                 fontsize=11.5, fontweight="bold", pad=12)
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)

    # Custom legend for countries
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=country_colors["US"], label="United States (US)"),
        plt.Rectangle((0, 0), 1, 1, color=country_colors["CA"], label="Canada (CA)"),
        plt.Rectangle((0, 0), 1, 1, color=country_colors["CN"], label="China (CN)"),
        plt.Rectangle((0, 0), 1, 1, color=country_colors["JP"], label="Japan (JP)"),
    ]
    ax.legend(handles=handles, loc="lower right", frameon=True, fontsize=9)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    return fig


def plot_top_drugs_cross_country(top_drugs_df: pd.DataFrame, output_path: Path) -> plt.Figure:
    """Plot multi-panel comparison of the top 5 reported active ingredients for key countries."""
    countries = ["US", "CA", "JP", "GB", "FR", "CN"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5), dpi=300)
    axes = axes.flatten()

    for idx, c in enumerate(countries):
        ax = axes[idx]
        sub = top_drugs_df[top_drugs_df["reporter_country"] == c].head(5).iloc[::-1]

        bars = ax.barh(sub["ingredient"], sub["country_reports"], color="#500000", height=0.6, edgecolor="black", linewidth=0.5)
        max_v = sub["country_reports"].max()

        for bar, (_, row) in zip(bars, sub.iterrows()):
            w = bar.get_width()
            ax.text(w + (max_v * 0.02), bar.get_y() + bar.get_height() / 2,
                    f" {w:,} ({row['country_pct']:.1f}% global)",
                    va="center", ha="left", fontsize=7.5, fontweight="semibold")

        ax.set_xlim(0, max_v * 1.55)
        ax.set_title(f"{c} - {COUNTRY_NAMES.get(c, c)}", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Distinct Reports", fontsize=8.5, fontweight="bold")
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        ax.set_axisbelow(True)

    plt.suptitle("Top 5 Reported Active Ingredients Across Major Reporting Countries\n(Contrasting Biologic/GLP-1 Concentration in US vs. Oncology Focus in Japan/France vs. Domestic Biologics in China)",
                 fontsize=12.5, fontweight="bold", y=0.99)
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    return fig


# ==============================================================================
# Main Orchestration
# ==============================================================================

def run_analysis(
    report_path: str | Path = "exports/views/REPORT_ANALYSIS.csv",
    drug_path: str | Path = "exports/cleaned/DRUG.csv",
    figs_dir: str | Path = "Vu/figs",
    tables_dir: str | Path = "Vu/tables",
) -> dict[str, Any]:
    """Execute complete geographic patterns analysis, generate CSV tables, and save figures."""
    figs_path = Path(figs_dir)
    tables_path = Path(tables_dir)
    figs_path.mkdir(parents=True, exist_ok=True)
    tables_path.mkdir(parents=True, exist_ok=True)

    print("Loading reports and cleaned drugs...")
    reports, drugs = load_geographic_data(report_path, drug_path)
    print(f"Loaded {len(reports):,} reports and {len(drugs):,} drug records.")

    # 1. Severity by Country
    print("Analyzing outcome severity across top 10 countries...")
    sev_df = analyze_severity_by_country(reports)
    sev_csv = tables_path / "geo_severity_by_country.csv"
    sev_df.to_csv(sev_csv, index=False)

    fig1_path = figs_path / "geo_outcome_severity_by_country.png"
    fig1 = plot_outcome_severity_by_country(sev_df, fig1_path)
    plt.close(fig1)

    # 2. Reporter Mix by Country
    print("Analyzing submitter mix across top 10 countries...")
    mix_df = analyze_reporter_mix_by_country(reports)
    mix_csv = tables_path / "geo_reporter_mix_by_country.csv"
    mix_df.to_csv(mix_csv)

    fig2_path = figs_path / "geo_reporter_types_by_country.png"
    fig2 = plot_reporter_mix_by_country(mix_df, fig2_path)
    plt.close(fig2)

    # 3. Drug Mix & Concentration
    print("Analyzing drug mix and extreme geographic concentrations...")
    top_drugs_df, extreme_df = analyze_drug_mix_and_concentration(reports, drugs)
    top_drugs_csv = tables_path / "geo_top_drugs_per_country.csv"
    extreme_csv = tables_path / "geo_extreme_drug_concentrations.csv"
    top_drugs_df.to_csv(top_drugs_csv, index=False)
    extreme_df.to_csv(extreme_csv, index=False)

    fig3_path = figs_path / "geo_country_specific_drugs.png"
    fig3 = plot_extreme_drug_concentrations(extreme_df, fig3_path)
    plt.close(fig3)

    fig4_path = figs_path / "geo_top_drugs_by_country.png"
    fig4 = plot_top_drugs_cross_country(top_drugs_df, fig4_path)
    plt.close(fig4)

    print("\nGeographic patterns analysis completed successfully!")
    print(f"Figures saved in: {figs_path.resolve()}")
    print(f"Tables saved in:  {tables_path.resolve()}")

    return {
        "severity_table": sev_df,
        "reporter_mix_table": mix_df,
        "top_drugs_table": top_drugs_df,
        "extreme_drugs_table": extreme_df,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Section 6.7 Geographic Patterns Analysis")
    parser.add_argument("--reports", default="exports/views/REPORT_ANALYSIS.csv", help="Path to REPORT_ANALYSIS.csv")
    parser.add_argument("--drugs", default="exports/cleaned/DRUG.csv", help="Path to DRUG.csv")
    parser.add_argument("--figs", default="Vu/figs", help="Directory for figures")
    parser.add_argument("--tables", default="Vu/tables", help="Directory for tables")
    args = parser.parse_args()

    run_analysis(report_path=args.reports, drug_path=args.drugs, figs_dir=args.figs, tables_dir=args.tables)
