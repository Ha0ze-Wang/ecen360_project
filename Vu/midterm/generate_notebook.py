"""Script to generate and execute Vu/reporter_profile.ipynb."""

from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient


def build_and_run_notebook():
    nb = nbf.v4.new_notebook()
    cells = []

    # Title & Metadata
    cells.append(nbf.v4.new_markdown_cell(
        "# Section 4.1.3: EDA (Univariate) - Reporter Profile\n"
        "**Author:** Vu Le (Researcher 2, UIN: 834002394)  \n"
        "**Team:** Skibbidi  \n"
        "**Course:** ECEN 360 - Computational Data Science (Fall 2026)  \n"
        "**Project:** FDA Adverse Event Monitoring System (AEMS / FAERS) Data Quality & Integration  \n\n"
        "---\n\n"
        "## Overview & Scope\n"
        "This notebook implements the complete exploratory data analysis for Section 4.1.3 (**Reporter Profile**).\n"
        "It investigates submitter demographics and reporting sources across all **1,468,250** retained FDA adverse event reports from four quarters (2024 Q3 through 2025 Q2).\n\n"
        "Specifically, it addresses:\n"
        "1. **Who files the reports?** What fraction of reports come from **physicians**, **pharmacists**, **consumers**, and **lawyers**?\n"
        "2. **How does the reporter country distribution look?** What is the international concentration of reports, and how dominant is the United States?\n"
        "3. **Has the mix of reporter types changed over the quarters?** How stable is submitter composition from 2024 Q3 to 2025 Q2?\n"
        "4. **Geographic Reporting Variation:** How does the balance between healthcare professionals (physicians, pharmacists, health professionals) and non-healthcare professionals (consumers, lawyers) vary across the top 10 reporting countries?"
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
        "from Vu.reporter_profile import (\n"
        "    load_reporter_data,\n"
        "    analyze_reporter_occupations,\n"
        "    analyze_country_distribution,\n"
        "    analyze_quarterly_mix,\n"
        "    analyze_reporter_by_country,\n"
        "    plot_occupation_distribution,\n"
        "    plot_country_distribution,\n"
        "    plot_quarterly_trends,\n"
        "    plot_reporter_by_country,\n"
        ")\n\n"
        "# Output paths\n"
        "figs_dir = Path('figs')\n"
        "figs_dir.mkdir(exist_ok=True)\n"
        "tables_dir = Path('tables')\n"
        "tables_dir.mkdir(exist_ok=True)"
    ))

    # Section 1: Data Loading
    cells.append(nbf.v4.new_markdown_cell(
        "## 1. Load Cleaned Reports\n"
        "We load the deduplicated demographic dataset (`DEMO.csv`) from the upstream data preparation pipeline."
    ))

    cells.append(nbf.v4.new_code_cell(
        "data_file = repo_root / 'exports/cleaned/DEMO.csv'\n"
        "df = load_reporter_data(data_file)\n"
        "print(f'Total retained reports loaded: {len(df):,}')\n"
        "df.head()"
    ))

    # Section 2: Reporter Occupations
    cells.append(nbf.v4.new_markdown_cell(
        "## 2. Who Files the Reports? (Reporter Occupations)\n\n"
        "Under FDA FAERS guidelines, reporters are categorized by `occp_cod`:\n"
        "* **`CN`**: Consumer (patients, family members, or non-healthcare caregivers)\n"
        "* **`MD`**: Physician (Medical Doctors)\n"
        "* **`HP`**: Other Health Professional (nurses, physician assistants, etc.)\n"
        "* **`PH`**: Pharmacist\n"
        "* **`LW`**: Lawyer (legal representatives)\n"
        "* **`Missing`**: Not reported or blank"
    ))

    cells.append(nbf.v4.new_code_cell(
        "occ_summary = analyze_reporter_occupations(df)\n"
        "display(occ_summary)\n\n"
        "# Save table\n"
        "occ_summary.to_csv(tables_dir / 'reporter_occupation_summary.csv', index=False)\n\n"
        "# Plot & save figure\n"
        "fig1_path = figs_dir / 'reporter_occupation_distribution.png'\n"
        "fig1 = plot_occupation_distribution(occ_summary, fig1_path)\n"
        "plt.show()"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "### Key Insights: Submitter Breakdown\n"
        "* **Consumers (`CN`)**: The single largest source of reports at **613,126 reports (41.76% of all reports, 44.68% of known reports)**.\n"
        "* **Physicians (`MD`)**: Submitted **328,012 reports (22.34% of all reports, 23.90% of known reports)**.\n"
        "* **Other Health Professionals (`HP`)**: Submitted **343,041 reports (23.36% of all reports, 25.00% of known reports)**.\n"
        "* **Pharmacists (`PH`)**: Submitted **81,564 reports (5.56% of all reports, 5.94% of known reports)**.\n"
        "* **Lawyers (`LW`)**: Submitted **6,500 reports (0.44% of all reports, 0.47% of known reports)**.\n"
        "* **Missing / Not Reported**: **96,007 reports (6.54% of all reports)** did not indicate the reporter's occupation.\n\n"
        "Collectively, Healthcare Professionals (`MD` + `HP` + `PH`) account for **51.26%** of all reports (or **54.85%** of reports with known occupation), while lay individuals and legal representatives (`CN` + `LW`) account for **42.20%** (or **45.15%** of known reports)."
    ))

    # Section 3: Country Distribution
    cells.append(nbf.v4.new_markdown_cell(
        "## 3. How Does the Reporter Country Distribution Look?\n"
        "We evaluate the geographical distribution of submitters across all 195 represented countries, assessing international concentration and coverage."
    ))

    cells.append(nbf.v4.new_code_cell(
        "top_countries, country_metrics = analyze_country_distribution(df, top_n=20)\n"
        "print(f'Total Unique Countries: {country_metrics[\"unique_countries\"]}')\n"
        "print(f'Missing Country Records: {country_metrics[\"missing_countries\"]} ({country_metrics[\"missing_country_pct\"]:.4f}%)')\n"
        "print(f'Top 5 Countries Coverage: {country_metrics[\"top5_share_pct\"]:.2f}%')\n"
        "print(f'Top 10 Countries Coverage: {country_metrics[\"top10_share_pct\"]:.2f}%')\n"
        "print(f'Countries required for 80% coverage: {country_metrics[\"countries_for_80_pct\"]}')\n"
        "print(f'Countries required for 90% coverage: {country_metrics[\"countries_for_90_pct\"]}')\n"
        "print(f'Countries required for 95% coverage: {country_metrics[\"countries_for_95_pct\"]}')\n"
        "display(top_countries)\n\n"
        "# Save table\n"
        "top_countries.to_csv(tables_dir / 'reporter_country_top20.csv', index=False)\n\n"
        "# Plot & save figure\n"
        "fig2_path = figs_dir / 'reporter_country_distribution.png'\n"
        "fig2 = plot_country_distribution(top_countries, country_metrics, fig2_path)\n"
        "plt.show()"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "### Key Insights: Geographic Distribution\n"
        "* **US Centrality**: The United States accounts for nearly two-thirds of all retained reports (**965,789 reports, 65.78%**).\n"
        "* **Extreme Concentration**: The top 5 countries (`US`, `CA`, `JP`, `GB`, `FR`) represent **82.91%** of all reports.\n"
        "* **Top 10 Threshold**: The top 10 countries account for **90.44%** of the database.\n"
        "* **Long Tail**: The remaining 185 countries collectively contribute less than 10% of total reports."
    ))

    # Section 4: Longitudinal Mix Over Quarters
    cells.append(nbf.v4.new_markdown_cell(
        "## 4. Has the Mix of Reporter Types Changed Over the Quarters?\n"
        "We analyze quarterly trends across 2024 Q3, 2024 Q4, 2025 Q1, and 2025 Q2 to track submitter composition shifts over time."
    ))

    cells.append(nbf.v4.new_code_cell(
        "q_counts, q_props = analyze_quarterly_mix(df)\n"
        "print('Quarterly Report Counts by Occupation:')\n"
        "display(q_counts)\n"
        "print('\\nQuarterly Percentage Distribution (% within quarter):')\n"
        "display(q_props.round(2))\n\n"
        "# Save tables\n"
        "q_counts.to_csv(tables_dir / 'reporter_quarterly_counts.csv')\n"
        "q_props.to_csv(tables_dir / 'reporter_quarterly_percentages.csv')\n\n"
        "# Plot & save figure\n"
        "fig3_path = figs_dir / 'reporter_mix_quarterly_trends.png'\n"
        "fig3 = plot_quarterly_trends(q_counts, q_props, fig3_path)\n"
        "plt.show()"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "### Key Insights: Longitudinal Quarterly Shifts\n"
        "1. **Decline in Consumer Share**: Consumer reporting decreased from **46.49%** in 2024Q3 to **38.94%** in 2025Q2 (a 7.55 percentage point drop).\n"
        "2. **Surge in Missing Values**: Unrecorded occupations grew nearly five-fold, from **8,045 (2.29%)** in 2024Q3 to **39,496 (10.05%)** in 2025Q2. This missingness surge explains a large portion of the relative decline in consumer and physician proportions.\n"
        "3. **Health Professionals Overtake Physicians**: Health professional (`HP`) volume expanded by 21.5% (from 78,725 to 95,675), reaching **24.35%** in 2025Q2 and surpassing Physicians (**20.70%**).\n"
        "4. **Lawyer Reports Doubled**: Although legal submissions are small, they grew from **1,121 (0.32%)** to **2,527 (0.64%)** (+125% growth).\n"
        "5. **Pharmacist Stability**: Pharmacist submissions remained exceptionally steady across all four quarters at **5.3%–5.8%** (~20k reports/quarter)."
    ))

    # Section 5: Reporter Mix Across Top Countries
    cells.append(nbf.v4.new_markdown_cell(
        "## 5. In-Depth Subgroup Analysis: Reporter Mix by Top 10 Countries\n"
        "We examine how reporter occupation composition varies across the 10 largest reporting countries to uncover structural reporting differences."
    ))

    cells.append(nbf.v4.new_code_cell(
        "country_mix_props = analyze_reporter_by_country(df, top_n=10)\n"
        "display(country_mix_props.round(2))\n\n"
        "# Save table\n"
        "country_mix_props.to_csv(tables_dir / 'reporter_mix_by_top10_countries.csv')\n\n"
        "# Plot & save figure\n"
        "fig4_path = figs_dir / 'reporter_mix_by_top_countries.png'\n"
        "fig4 = plot_reporter_by_country(country_mix_props, fig4_path)\n"
        "plt.show()"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "### Key Insights: Cross-National Pharmacovigilance Cultures\n"
        "* **Direct-to-Consumer Systems (US & UK)**:\n"
        "  * In the United States, **51.16%** of reports originate from consumers, followed by 21.64% HP and 15.60% MD. Crucially, **96.6%** of all lawyer reports worldwide originate from the US (0.65% vs <0.05% elsewhere).\n"
        "  * Great Britain also exhibits heavy consumer participation (**45.24%**).\n"
        "* **Clinician-Dominated Systems (East Asia & Continental Europe)**:\n"
        "  * In Japan, **64.09%** of reports are submitted by Physicians and 15.85% by Pharmacists; only 5.56% come from consumers.\n"
        "  * In France, **54.16%** are from Physicians and 23.63% from Pharmacists (only 6.05% from consumers).\n"
        "  * Germany, Italy, and Spain show similarly strong physician reporting (~50%).\n"
        "  * In China, **60.28%** of reports are submitted by Health Professionals and 19.02% by Physicians, with only 10.74% from consumers.\n\n"
        "**Methodological Implication:** Reported adverse event severities and hospitalization rates differ between countries in part because of **who reports** (patients with non-serious tolerability complaints vs clinicians reporting verified clinical events)."
    ))

    nb["cells"] = cells

    nb_path = Path("Vu/reporter_profile.ipynb")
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
