"""Script to generate and execute Vu/geographic_patterns.ipynb."""

from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient


def build_and_run_notebook():
    nb = nbf.v4.new_notebook()
    cells = []

    # Title & Metadata
    cells.append(nbf.v4.new_markdown_cell(
        "# Section 6.7: Research Analysis — Geographic Reporting Patterns\n"
        "**Author:** Vu Le (Researcher 2, UIN: 834002394)  \n"
        "**Team:** Skibbidi  \n"
        "**Course:** ECEN 360 - Computational Data Science (Fall 2026)  \n"
        "**Project:** FDA Adverse Event Monitoring System (AEMS / FAERS) Data Quality & Integration  \n\n"
        "---\n\n"
        "## Research Question: *Do different countries report differently?*\n\n"
        "### Investigation Scope:\n"
        "The FDA FAERS database is an international clearinghouse receiving adverse drug event reports from 195 countries worldwide. "
        "This analysis investigates structural differences in global pharmacovigilance across the **10 largest reporting countries** (which account for **90.44%** of the entire dataset).\n\n"
        "Specifically, it addresses:\n"
        "1. **Submitter Demographics**: How does the mix of reporting occupations (consumers, physicians, pharmacists, lawyers) differ across countries?\n"
        "2. **Outcome Severity**: Do reported rates of death (`outc_DE`) and hospitalization (`outc_HO`) vary internationally, and how does submitter mix explain these variations?\n"
        "3. **Drug Regimen Mix**: How do the most frequently reported active ingredients differ between North America, Europe, and East Asia?\n"
        "4. **Extreme Geographic Drug Concentrations**: Which drugs are reported almost exclusively ($\ge$80% to 100%) from a single country?\n"
        "5. **Explanatory Mechanisms**: What regulatory, commercial (Direct-to-Consumer advertising), clinical, and epidemiological mechanisms drive these geographic patterns?"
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
        "from Vu.geographic_patterns import (\n"
        "    load_geographic_data,\n"
        "    analyze_severity_by_country,\n"
        "    analyze_reporter_mix_by_country,\n"
        "    analyze_drug_mix_and_concentration,\n"
        "    plot_outcome_severity_by_country,\n"
        "    plot_reporter_mix_by_country,\n"
        "    plot_extreme_drug_concentrations,\n"
        "    plot_top_drugs_cross_country,\n"
        ")\n\n"
        "figs_dir = Path('figs')\n"
        "figs_dir.mkdir(exist_ok=True)\n"
        "tables_dir = Path('tables')\n"
        "tables_dir.mkdir(exist_ok=True)"
    ))

    # Section 1: Data Loading
    cells.append(nbf.v4.new_markdown_cell(
        "## 1. Load Data\n"
        "We load the report-level view (`REPORT_ANALYSIS.csv`) for clinical severity and submitter demographics, alongside cleaned drug records (`DRUG.csv`) for ingredient-level analysis."
    ))

    cells.append(nbf.v4.new_code_cell(
        "rep_file = repo_root / 'exports/views/REPORT_ANALYSIS.csv'\n"
        "drug_file = repo_root / 'exports/cleaned/DRUG.csv'\n"
        "reports, drugs = load_geographic_data(rep_file, drug_file)\n"
        "print(f'Retained reports loaded: {len(reports):,}')\n"
        "print(f'Distinct drug-ingredient pairs: {len(drugs):,}')"
    ))

    # Section 2: Submitter Composition Across Countries
    cells.append(nbf.v4.new_markdown_cell(
        "## 2. Submitter Composition Across Countries\n"
        "We compare the occupational distribution of reporters across the top 10 countries to evaluate direct-to-consumer vs clinician-driven reporting cultures."
    ))

    cells.append(nbf.v4.new_code_cell(
        "mix_df = analyze_reporter_mix_by_country(reports)\n"
        "display(mix_df)\n"
        "mix_df.to_csv(tables_dir / 'geo_reporter_mix_by_country.csv')\n\n"
        "# Plot submitter composition\n"
        "fig_mix_path = figs_dir / 'geo_reporter_types_by_country.png'\n"
        "fig_mix = plot_reporter_mix_by_country(mix_df, fig_mix_path)\n"
        "plt.show()"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "### Key Findings: Submitter Cultures\n"
        "* **Consumer-Driven Systems (US & UK)**:\n"
        "  * **United States (`US`)**: Over half (**51.16%**) of reports originate directly from consumers, followed by 21.64% HP and 15.60% MD. Furthermore, **96.6% of all lawyer reports worldwide originate from the US** (0.65% of US reports vs <0.05% in other countries), reflecting the unique US medical malpractice and product liability legal climate.\n"
        "  * **Great Britain (`GB`)**: Similarly high consumer engagement (**45.24%** consumer reports).\n"
        "* **Clinician-Dominated Systems (East Asia & Continental Europe)**:\n"
        "  * **Japan (`JP`)**: Healthcare professionals account for **92.9%** of all reports (Physicians: **64.09%**, Pharmacists: **15.85%**, Health Professionals: **12.97%**), with consumers contributing only **5.56%**.\n"
        "  * **France (`FR`)**: Over **92%** from HCPs (Physicians: **54.16%**, Pharmacists: **23.63%**, Health Professionals: **14.27%**), with only **6.05%** consumer reports.\n"
        "  * **Germany (`DE`), Italy (`IT`), and Spain (`ES`)**: Physicians submit approximately **50%** of all reports.\n"
        "  * **China (`CN`)**: Driven by hospital-based Health Professionals (**60.28%**) and Physicians (**19.02%**)."
    ))

    # Section 3: Outcome Severity Across Countries
    cells.append(nbf.v4.new_markdown_cell(
        "## 3. Clinical Outcome Severity Across Countries\n"
        "We evaluate how reported rates of serious adverse outcomes (death and hospitalization) vary across the top reporting countries."
    ))

    cells.append(nbf.v4.new_code_cell(
        "sev_df = analyze_severity_by_country(reports)\n"
        "display(sev_df[['reporter_country', 'country_name', 'reports', 'outc_coverage', 'target_labeled_pct', 'hosp_labeled_pct', 'death_labeled_pct']])\n"
        "sev_df.to_csv(tables_dir / 'geo_severity_by_country.csv', index=False)\n\n"
        "# Plot severity comparisons\n"
        "fig_sev_path = figs_dir / 'geo_outcome_severity_by_country.png'\n"
        "fig_sev = plot_outcome_severity_by_country(sev_df, fig_sev_path)\n"
        "plt.show()"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "### Key Findings: Geographic Severity Divergence & The Reporting Mechanism\n"
        "* **Highest Mortality in Japan**: Japan records the highest death rate among labeled reports (**18.79%**), followed by Australia (13.58%), Spain (13.36%), and Canada (13.06%).\n"
        "* **Highest Inpatient Severity in France & Spain**: France and Spain exhibit the highest serious target rates (**56.52%** and **53.41%**, respectively), with hospitalization rates exceeding **44–48%**.\n"
        "* **Milder Profiles in the UK & US**: Great Britain records the lowest serious target rate (**33.08%**) and lowest death rate (**8.33%**).\n"
        "* **US Outcome Recording Anomaly**: In the US, **64.31% of reports have no entry in OUTC** (only 35.69% coverage). Among labeled US reports, 48.06% are serious.\n\n"
        "**Core Insight**: The dramatic difference in clinical severity between Japan/France (high severity) and the US/UK (milder severity) is **directly explained by who is reporting**. In Japan and France, physicians report confirmed clinical emergencies and fatal hospitalizations. In the US and UK, patients report non-serious tolerability side effects, injection-site reactions, and mild discomfort."
    ))

    # Section 4: Drug Regimen Mix Across Countries
    cells.append(nbf.v4.new_markdown_cell(
        "## 4. Mix of Reported Drugs Across Countries\n"
        "We compare the top 5 reported active ingredients in each major reporting country to observe regional therapeutic patterns."
    ))

    cells.append(nbf.v4.new_code_cell(
        "top_drugs_df, extreme_df = analyze_drug_mix_and_concentration(reports, drugs)\n"
        "display(top_drugs_df.head(20))\n"
        "top_drugs_df.to_csv(tables_dir / 'geo_top_drugs_per_country.csv', index=False)\n\n"
        "# Plot cross-country drug comparison\n"
        "fig_drugs_path = figs_dir / 'geo_top_drugs_by_country.png'\n"
        "fig_drugs = plot_top_drugs_cross_country(top_drugs_df, fig_drugs_path)\n"
        "plt.show()"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "### Key Findings: Regional Therapeutic Profiles\n"
        "* **United States (`US`)**: Heavily concentrated in consumer-advertised chronic biologics and GLP-1 agonists:\n"
        "  * **`DUPILUMAB` (Dupixent)**: #1 drug in the US with **116,764 reports (98.47% of all global reports)**.\n"
        "  * **`TIRZEPATIDE` (Mounjaro/Zepbound)**: #2 drug with **41,602 reports (90.43% of all global reports)**.\n"
        "* **Japan (`JP`)**: Almost exclusively focused on **inpatient oncology chemotherapies and immune checkpoint inhibitors**:\n"
        "  * **`PEMBROLIZUMAB` (Keytruda)**: #1 drug with **6,370 reports (33.65% of global reports)**.\n"
        "  * **`NIVOLUMAB` (Opdivo)**: #3 drug with **3,066 reports (33.16% of global reports)**.\n"
        "  * Also heavily represented: `CARBOPLATIN` and `PACLITAXEL`.\n"
        "* **China (`CN`)**: Characterized by domestic Chinese biologics and hospital infusion diluents:\n"
        "  * **`TISLELIZUMAB` (Baizean)**: #2 drug with **2,909 reports (97.72% of all global reports)** — domestically developed by BeiGene in China.\n"
        "* **Canada (`CA`)**: Characterized by gastroenterology biologics (`VEDOLIZUMAB`, Entyvio: 11,005 reports, 59.51% of global total) and immunosuppressants (`PREDNISONE`, `METHOTREXATE`).\n"
        "* **Great Britain (`GB`)**: Primary care cardiovascular and gastrointestinal agents (`ATORVASTATIN`, `OMEPRAZOLE`, `LANSOPRAZOLE`)."
    ))

    # Section 5: Extreme Geographic Concentrations
    cells.append(nbf.v4.new_markdown_cell(
        "## 5. Drugs Reported Almost Exclusively from One Country\n"
        "We identify medications that exhibit extreme geographic concentration ($\ge$80% to 100% of global reports originating from a single country, with $N \ge 500$ global reports)."
    ))

    cells.append(nbf.v4.new_code_cell(
        "display(extreme_df.head(20)[['ingredient', 'reporter_country', 'country_name', 'country_reports', 'global_reports', 'country_pct']])\n"
        "extreme_df.to_csv(tables_dir / 'geo_extreme_drug_concentrations.csv', index=False)\n\n"
        "# Plot extreme geographic concentrations\n"
        "fig_conc_path = figs_dir / 'geo_country_specific_drugs.png'\n"
        "fig_conc = plot_extreme_drug_concentrations(extreme_df, fig_conc_path)\n"
        "plt.show()"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "### Key Findings: Highly Concentrated Medications\n\n"
        "| Drug Active Ingredient | Primary Country | Country Reports | Global Reports | Concentration (%) | Clinical Indication / Regulatory Status |\n"
        "| :--- | :---: | :---: | :---: | :---: | :--- |\n"
        "| **`PIMAVANSERIN TARTRATE`** | **US** | 10,958 | 10,959 | **99.99%** | Nuplazid (Parkinson's psychosis); FDA-approved US exclusive |\n"
        "| **`TROFINETIDE`** | **US** | 3,023 | 3,024 | **99.97%** | Daybue (Rett syndrome); FDA approval in 2023, US market only |\n"
        "| **`CENEGERMIN-BKBJ`** | **US** | 2,524 | 2,526 | **99.92%** | Oxervate (neurotrophic keratitis); US specialty biologic |\n"
        "| **`CALCIUM/MAGNESIUM OXYBATE`**| **US** | 2,645 | 2,655 | **99.62%** | Xywav (narcolepsy); US strict REMS restricted distribution |\n"
        "| **`DUPILUMAB`** | **US** | 116,764 | 118,573 | **98.47%** | Dupixent (atopic dermatitis); massive US DTC television advertising |\n"
        "| **`TIRZEPATIDE`** | **US** | 41,602 | 46,004 | **90.43%** | Mounjaro/Zepbound (GLP-1/GIP); US weight-loss boom & patient reporting |\n"
        "| **`PHTHALYLSULFATHIAZOLE`** | **CA** | 2,718 | 2,718 | **100.00%** | Intestinal antimicrobial; specific Canadian market distribution |\n"
        "| **`FLUMETHASONE PIVALATE`** | **CA** | 1,994 | 1,996 | **99.90%** | Locacorten; topical steroid formulation marketed in Canada |\n"
        "| **`PANTOPRAZOLE MAGNESIUM`**| **CA** | 1,082 | 1,086 | **99.63%** | Tecta; proprietary magnesium salt formulation marketed in Canada |\n"
        "| **`TISLELIZUMAB`** | **CN** | 2,909 | 2,977 | **97.72%** | Baizean; anti-PD-1 biologic developed & widely used in China |\n"
        "| **`DAPRODUSTAT`** | **JP** | 557 | 558 | **99.82%** | Duvroq (renal anemia); approved in Japan (PMDA) in 2020 before US |\n"
    ))

    # Section 6: Explanatory Mechanisms
    cells.append(nbf.v4.new_markdown_cell(
        "## 6. What Explains These Geographic Concentrations?\n\n"
        "Four primary structural mechanisms explain why certain drugs are reported almost exclusively from one country:\n\n"
        "1. **Jurisdictional Regulatory Approvals & Market Exclusivity**:\n"
        "   * Many medications obtain regulatory approval years earlier in their home jurisdiction or are never submitted for approval abroad.\n"
        "   * *Examples*: **Tislelizumab** was approved by China's NMPA in 2019 and used in hundreds of Chinese oncology centers; **Daprodustat** was approved in Japan in 2020 by the PMDA years before Western adoption; **Trofinetide** was approved by the US FDA in 2023 as the first Rett syndrome therapy and remains exclusively marketed in the US.\n\n"
        "2. **Direct-to-Consumer (DTC) Advertising & Patient Support Programs**:\n"
        "   * The United States and New Zealand are the **only two developed nations allowing DTC broadcast advertising** for prescription drugs.\n"
        "   * Intensive television and social media advertising for **Dupilumab** (Dupixent) and **Tirzepatide** (Mounjaro/Zepbound) creates high consumer brand awareness, leading patients to directly submit tens of thousands of adverse event reports. In Europe and Japan, where DTC advertising is strictly prohibited, consumer reports for these drugs are near zero.\n\n"
        "3. **Mandatory Risk Evaluation and Mitigation Strategies (REMS)**:\n"
        "   * Controlled drugs like **Oxybate salts** (`Xywav`) and **Pimavanserin** (`Nuplazid`) are distributed through restricted specialty pharmacy networks under strict FDA REMS mandates. Every patient adverse event is captured by the specialty pharmacy and channeled directly into FAERS, creating near 100% US concentration.\n\n"
        "4. **Country-Specific Formulations & Brand Franchises**:\n"
        "   * Specific chemical salts (e.g., **Pantoprazole Magnesium** in Canada, or **Flumethasone Pivalate**) represent regional patent-extension formulations marketed by pharmaceutical subsidiaries exclusively in specific Commonwealth or national markets."
    ))

    nb["cells"] = cells

    nb_path = Path("Vu/geographic_patterns.ipynb")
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
