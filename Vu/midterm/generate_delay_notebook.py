"""Script to generate and execute Vu/reporting_delay.ipynb."""

from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient


def build_and_run_notebook():
    nb = nbf.v4.new_notebook()
    cells = []

    # Title & Metadata
    cells.append(nbf.v4.new_markdown_cell(
        "# Section 6.4: Research Analysis — Reporting Delay\n"
        "**Author:** Vu Le (Researcher 2, UIN: 834002394)  \n"
        "**Team:** Skibbidi  \n"
        "**Course:** ECEN 360 - Computational Data Science (Fall 2026)  \n"
        "**Project:** FDA Adverse Event Monitoring System (AEMS / FAERS) Data Quality & Integration  \n\n"
        "---\n\n"
        "## Research Question: *How long does it take for an adverse event to reach the FDA?*\n\n"
        "### Investigation Mandate:\n"
        "1. **Latency Measurement**: Investigate the time between when the adverse event occurred (`event_dt`) and when the FDA received the report (`fda_dt`).\n"
        "2. **Missingness & Representativeness**: Measure the fraction of reports containing `event_dt`. Evaluate whether reports with dates are representative of the full dataset (selection bias analysis across demographics, clinical severity, and reporter types).\n"
        "3. **Severity Latency Comparison**: Formally test whether serious events (death, hospitalization, life-threatening) are reported faster than non-serious ones.\n"
        "4. **Stratified Variations**: Examine how reporting delay varies across **reporter types**, **drug regimen complexity (polypharmacy)**, and **regulatory pathways**.\n"
        "5. **Patterns in Extremes**: Identify which types of events take the longest to reach the FDA, and uncover the regulatory and clinical drivers of reporting latency."
    ))

    # Environment setup & imports
    cells.append(nbf.v4.new_code_cell(
        "import sys\n"
        "from pathlib import Path\n"
        "import pandas as pd\n"
        "import numpy as np\n"
        "import matplotlib.pyplot as plt\n\n"
        "# Ensure repository root is in python path\n"
        "repo_root = Path('..').resolve()\n"
        "if str(repo_root) not in sys.path:\n"
        "    sys.path.insert(0, str(repo_root))\n\n"
        "from Vu.reporting_delay import (\n"
        "    load_delay_data,\n"
        "    analyze_missingness_and_representativeness,\n"
        "    analyze_overall_delay,\n"
        "    analyze_delay_by_severity,\n"
        "    analyze_delay_by_reporter,\n"
        "    analyze_delay_by_regulatory_type,\n"
        "    analyze_delay_by_polypharmacy,\n"
        "    plot_delay_distribution,\n"
        "    plot_representativeness_bias,\n"
        "    plot_delay_by_severity,\n"
        "    plot_delay_by_reporter_type,\n"
        "    plot_delay_by_polypharmacy,\n"
        ")\n\n"
        "figs_dir = Path('figs')\n"
        "figs_dir.mkdir(exist_ok=True)\n"
        "tables_dir = Path('tables')\n"
        "tables_dir.mkdir(exist_ok=True)"
    ))

    # Section 1: Data Loading
    cells.append(nbf.v4.new_markdown_cell(
        "## 1. Load Data & Compute Elapsed Days\n"
        "We load the integrated `REPORT_ANALYSIS` view containing standardized dates (`event_dt`, `fda_dt`, `init_fda_dt`), clinical severity outcomes, reporter occupations, and drug counts."
    ))

    cells.append(nbf.v4.new_code_cell(
        "data_file = repo_root / 'exports/views/REPORT_ANALYSIS.csv'\n"
        "df = load_delay_data(data_file)\n"
        "print(f'Total retained reports loaded: {len(df):,}')\n"
        "df[['primaryid', 'event_dt', 'fda_dt', 'init_fda_dt', 'delay_days', 'target_DE_HO', 'occupation', 'report_type']].head()"
    ))

    # Section 2: Missingness & Representativeness
    cells.append(nbf.v4.new_markdown_cell(
        "## 2. Event Date Missingness & Representativeness Assessment\n"
        "The adverse event date (`event_dt`) is not mandatory for initial report intake. We evaluate the missingness rate and test whether reports with documented event dates constitute a representative sample of the overall database."
    ))

    cells.append(nbf.v4.new_code_cell(
        "rep_df, miss_metrics = analyze_missingness_and_representativeness(df)\n"
        "print(f'Total Reports:           {miss_metrics[\"total_reports\"]:,}')\n"
        "print(f'Missing Event Date:      {miss_metrics[\"missing_count\"]:,} ({miss_metrics[\"missing_pct\"]:.2f}%)')\n"
        "print(f'Present Event Date:      {miss_metrics[\"present_count\"]:,} ({miss_metrics[\"present_pct\"]:.2f}%)')\n"
        "print(f'Negative Delay Anomalies: {miss_metrics[\"negative_delay_count\"]} (<0.01% typos where event_dt > fda_dt)')\n\n"
        "display(rep_df)\n"
        "rep_df.to_csv(tables_dir / 'delay_representativeness_comparison.csv', index=False)\n\n"
        "# Plot selection bias comparison\n"
        "fig_rep_path = figs_dir / 'reporting_delay_representativeness.png'\n"
        "fig_rep = plot_representativeness_bias(rep_df, fig_rep_path)\n"
        "plt.show()"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "### Key Insights: Selection Bias & Representativeness\n"
        "* **High Missingness**: Over half of all reports lack an adverse event date (**833,934 reports, 56.80% missing**), leaving **634,316 reports (43.20%)** with valid dates.\n"
        "* **Systematic Selection Bias Uncovered**:\n"
        "  * **Hospitalization Overrepresentation**: Reports with event dates are substantially more likely to involve hospitalization (**41.65% vs 32.55%**, a +9.1 ppt difference).\n"
        "  * **Post-Mortem Reporting Lag in Deaths**: Conversely, deaths (`outc_DE`) are less frequent in reports with event dates (**11.62% vs 15.74%**, -4.1 ppt), reflecting that retrospective mortality reports frequently lack an exact event onset date.\n"
        "  * **Submitter Bias**: Lawyers are disproportionately represented among reports with event dates (**68.55%** of lawyer reports have dates, due to litigation documentation requirements), as are Pharmacists (**57.46%**), whereas Consumer reports (**42.68%**) and Health Professional reports (**39.39%**) have higher missingness.\n"
        "  * **Regulatory Channel Bias**: 5-Day Alert reports (60.63%) and Direct FDA reports (49.78%) have higher event date completion than Periodic quarterly surveillance reports (38.08%).\n"
        "* **Verdict on Representativeness**: The subset of reports with event dates is **not representative** of the overall population. It is biased toward acute clinical interventions (hospitalizations), voluntary direct reports, and legally documented cases. Analyses of reporting delay must acknowledge this selection bias."
    ))

    # Section 3: Overall Distribution
    cells.append(nbf.v4.new_markdown_cell(
        "## 3. Overall Reporting Delay Distribution\n"
        "We filter the 23 typographical date errors where `event_dt > fda_dt` (negative delay anomalies), leaving **634,293 valid reports**. We analyze percentiles and log-scale dispersion."
    ))

    cells.append(nbf.v4.new_code_cell(
        "df_valid = df[df['valid_delay']].copy()\n"
        "overall_stats = analyze_overall_delay(df_valid)\n"
        "display(overall_stats)\n"
        "overall_stats.to_csv(tables_dir / 'delay_summary_overall.csv', index=False)\n\n"
        "# Plot distribution\n"
        "fig_dist_path = figs_dir / 'reporting_delay_distribution.png'\n"
        "fig_dist = plot_delay_distribution(df_valid, overall_stats, fig_dist_path)\n"
        "plt.show()"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "### Key Insights: Latency Distribution\n"
        "* **Median Delay**: **127.0 days (~4.2 months)** from event occurrence to FDA receipt.\n"
        "* **Interquartile Range (IQR)**: 25th percentile = **34.0 days (~1.1 months)**; 75th percentile = **381.0 days (~1.04 years)**. The middle 50% spans roughly one month to one year.\n"
        "* **Substantial Skewness**: The mean is **402.9 days**, heavily inflated by long-latency events and multi-year retrospective filings.\n"
        "* **ECDF Milestones**:\n"
        "  * Within 30 days: **23.5%** of reports reach the FDA.\n"
        "  * Within 90 days: **43.9%** reach the FDA.\n"
        "  * Within 180 days: **56.8%** reach the FDA.\n"
        "  * Within 1 year: **74.4%** reach the FDA.\n"
        "  * Over 1 year: **25.6%** (more than 1 in 4 reports) take longer than one full year to reach the FDA."
    ))

    # Section 4: Delay by Severity
    cells.append(nbf.v4.new_markdown_cell(
        "## 4. Are Serious Events Reported Faster Than Non-Serious Ones?\n"
        "We compare reporting latency between serious outcomes (`target_DE_HO == 1.0`: Death or Hospitalization) and non-serious outcomes (`target_DE_HO == 0.0`), followed by granular comparisons across specific MedDRA outcome categories."
    ))

    cells.append(nbf.v4.new_code_cell(
        "sev_df, sev_metrics = analyze_delay_by_severity(df_valid)\n"
        "print(f'Serious Median Delay:     {sev_metrics[\"serious_median\"]} days')\n"
        "print(f'Non-Serious Median Delay: {sev_metrics[\"non_serious_median\"]} days')\n"
        "print(f'Difference in Medians:    {sev_metrics[\"median_diff_days\"]} days faster for serious events')\n"
        "print(f'Mann-Whitney U Test:      stat={sev_metrics[\"mann_whitney_u\"]:.2e}, p-value={sev_metrics[\"p_value\"]:.2e}')\n\n"
        "display(sev_df)\n"
        "sev_df.to_csv(tables_dir / 'delay_by_outcome_severity.csv', index=False)\n\n"
        "# Plot severity comparisons\n"
        "fig_sev_path = figs_dir / 'reporting_delay_by_severity.png'\n"
        "fig_sev = plot_delay_by_severity(sev_df, fig_sev_path)\n"
        "plt.show()"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "### Key Findings: Serious Events Are Reported Faster\n"
        "* **Definitive Confirmation**: Serious events (Death or Hospitalization) reach the FDA **significantly faster** than non-serious events (Median: **130.0 days vs 168.0 days**, a 38-day advantage; Mann-Whitney $U = 1.78 \\times 10^{10}$, $p = 6.80 \\times 10^{-171}$).\n"
        "* **Outcome Latency Hierarchy (Fastest to Slowest)**:\n"
        "  1. **Required Intervention (`outc_RI`)**: **71.0 days** (IQR: 15–177d) — acute medical interventions trigger immediate clinical alert.\n"
        "  2. **Death (`outc_DE`)**: **97.0 days** (IQR: 26–441d) — fatal events are prioritized by reporters and mandatory reporting rules.\n"
        "  3. **Life-Threatening (`outc_LT`)**: **118.0 days** (IQR: 34–526d) — acute intensive care events.\n"
        "  4. **Hospitalization (`outc_HO`)**: **146.0 days** (IQR: 41–472d) — acute inpatient admissions.\n"
        "  5. **Disability / Incapacity (`outc_DS`)**: **200.0 days** (IQR: 40–780d) — permanence of disability requires months of clinical observation.\n"
        "  6. **Congenital Anomaly (`outc_CA`)**: **425.0 days (~1.2 years)** (IQR: 210–1,093d) — teratogenic effects inherently involve gestational delay between maternal drug exposure and diagnosis."
    ))

    # Section 5: Delay by Reporter Type
    cells.append(nbf.v4.new_markdown_cell(
        "## 5. Reporting Delay Across Reporter Occupations\n"
        "We examine how reporter occupation affects how quickly adverse events are transmitted to the FDA."
    ))

    cells.append(nbf.v4.new_code_cell(
        "rep_occ_df = analyze_delay_by_reporter(df_valid)\n"
        "display(rep_occ_df)\n"
        "rep_occ_df.to_csv(tables_dir / 'delay_by_reporter_type.csv', index=False)\n\n"
        "# Plot reporter delay\n"
        "fig_occ_path = figs_dir / 'reporting_delay_by_reporter_type.png'\n"
        "fig_occ = plot_delay_by_reporter_type(rep_occ_df, fig_occ_path)\n"
        "plt.show()"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "### Key Findings: Reporter Variations & The Lawyer Anomaly\n"
        "* **Pharmacists (`PH`) Report Fastest**: Median delay of **67.0 days** (IQR: 26–193d). Pharmacists identify adverse drug reactions during dispensing or inpatient monitoring and submit reports promptly.\n"
        "* **Health Professionals (`HP`) & Consumers (`CN`)**: Median delays of **99.0 days** and **109.0 days**, respectively.\n"
        "* **Physicians (`MD`)**: Median delay of **209.0 days** (IQR: 59–538d). Physicians often report during retrospective chart audits, medical conferences, or publication preparation rather than immediately during acute care.\n"
        "* **Lawyers (`LW`) — The Extreme Outlier**: Median delay of **2,075.0 days (5.68 YEARS!)** (IQR: 847–3,918 days = 2.3 to 10.7 years; Mean = 2,886.5 days = 7.9 years).\n"
        "  * **Crucial Explanation**: Legal submissions are virtually never real-time clinical pharmacovigilance reports. They represent product liability, mass-tort lawsuits, and multidistrict litigation filed years after drug exposure."
    ))

    # Section 6: Polypharmacy & Regulatory Pathways
    cells.append(nbf.v4.new_markdown_cell(
        "## 6. Regimen Complexity & Regulatory Pathways\n"
        "We evaluate the effect of polypharmacy (number of concomitant medications) and FDA regulatory submission pathways."
    ))

    cells.append(nbf.v4.new_code_cell(
        "reg_df = analyze_delay_by_regulatory_type(df_valid)\n"
        "print('Regulatory Pathway Delay Summary:')\n"
        "display(reg_df)\n"
        "reg_df.to_csv(tables_dir / 'delay_by_report_type.csv', index=False)\n\n"
        "poly_df = analyze_delay_by_polypharmacy(df_valid)\n"
        "print('\\nPolypharmacy Delay Summary:')\n"
        "display(poly_df)\n"
        "poly_df.to_csv(tables_dir / 'delay_by_polypharmacy.csv', index=False)\n\n"
        "# Plot polypharmacy monotonic gradient\n"
        "fig_poly_path = figs_dir / 'reporting_delay_by_polypharmacy.png'\n"
        "fig_poly = plot_delay_by_polypharmacy(poly_df, fig_poly_path)\n"
        "plt.show()"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "### Key Findings: Polypharmacy & Regulatory Mechanisms\n"
        "* **Monotonic Polypharmacy Gradient**: Reporting delay increases steadily with medication burden:\n"
        "  * **1 drug**: Median = **79.0 days** (IQR: 24–276d)\n"
        "  * **2–4 drugs**: Median = **130.0 days** (IQR: 36–377d)\n"
        "  * **5–9 drugs**: Median = **197.0 days** (IQR: 49–566d)\n"
        "  * **10+ drugs**: Median = **313.0 days** (IQR: 77–890d) — nearly **4 times longer** than single-drug reports.\n"
        "  * *Explanation*: In complex, multimorbid patients taking 10+ medications, clinicians face diagnostic challenges in determining which drug caused the adverse reaction, leading to prolonged evaluation and delayed reporting.\n"
        "* **Regulatory Submission Pathways**:\n"
        "  * **Direct Voluntary Reports (`DIR`)**: **Fastest channel** (Median = **17.0 days**, IQR: 3–78d). Bypasses manufacturer intermediaries directly to MedWatch.\n"
        "  * **Manufacturer Periodic Reports (`PER`)**: Median = **111.0 days** (IQR: 29–324d).\n"
        "  * **Manufacturer Expedited Reports (`EXP`)**: Median = **162.0 days** (IQR: 43–508d). While federal regulations require manufacturers to submit 15-Day Alert reports within 15 calendar days of *awareness*, patients and clinicians often take months to notify the manufacturer initially."
    ))

    # Section 7: Synthesis
    cells.append(nbf.v4.new_markdown_cell(
        "## 7. Synthesis: What Takes the Longest vs. Shortest to Reach the FDA?\n\n"
        "| Category | Fastest Cohorts (<100 Days) | Slowest Cohorts (>300 Days) |\n"
        "| :--- | :--- | :--- |\n"
        "| **Submission Source** | **Direct MedWatch Reports** (17d), **Pharmacists** (67d) | **Lawyer / Litigation Filings** (2,075d / 5.7 yrs) |\n"
        "| **Clinical Outcome** | **Interventions** (71d), **Deaths** (97d) | **Congenital Anomalies** (425d), **Disabilities** (200d) |\n"
        "| **Drug Regimen** | **Single Drug** (79d) | **Extreme Polypharmacy $\\ge$10 Drugs** (313d) |\n"
        "| **Patient Age** | **Elderly $\\ge$65** (95d) | **Pediatric 0–17** (141d) |\n\n"
        "### Regulatory & Data Science Takeaways:\n"
        "1. **Safety Signal Detection Lag**: Real-world safety surveillance is subject to a median information lag of 4.2 months (and over 1 year for 25% of cases). Early post-marketing surveillance algorithms must account for reporting latency to avoid false signals of safety during initial product launches.\n"
        "2. **Litigation Artifacts**: Lawyer-submitted reports must be treated separately or flagged in survival and time-to-event models to prevent multi-year retrospective tort claims from distorting contemporary risk estimates."
    ))

    nb["cells"] = cells

    nb_path = Path("Vu/reporting_delay.ipynb")
    with nb_path.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Notebook written to {nb_path.resolve()}")

    print("Executing notebook to populate all cell outputs...")
    client = NotebookClient(nb, timeout=600, kernel_name="python3")
    client.execute(cwd=str(Path("Vu").resolve()))

    with nb_path.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print("Notebook executed and saved successfully with embedded figures and tables!")


if __name__ == "__main__":
    build_and_run_notebook()
