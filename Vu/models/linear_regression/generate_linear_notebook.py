"""Script to generate and execute Vu/models/linear_regression/linear_regression.ipynb."""

import json
import os
import sys
import tempfile
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient


def build_and_run_notebook() -> None:
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(nbf.v4.new_markdown_cell(
        "# Section 9: Regression — Linear Regression on `n_reactions`\n"
        "**Author:** Vu Le (Researcher 2, UIN: 834002394)  \n"
        "**Team:** Skibbidi  \n"
        "**Course:** ECEN 360 - Computational Data Science (Fall 2026)  \n"
        "**Project:** FDA Adverse Event Monitoring System (AEMS / FAERS) Data Quality & Integration\n\n"
        "---\n\n"
        "## Overview\n"
        "This notebook implements the Section 9 regression workflow using **Linear Regression (OLS)** to predict "
        "`n_reactions` (distinct nonmissing MedDRA adverse reaction terms per surviving report) across all **1,468,250** retained FDA AEMS reports from **2024 Q3 through 2025 Q2**.\n\n"
        "It covers every deliverable required in Section 9 of `ECEN360_FPA_AEMS_Report/report.tex`:\n"
        "* **9.1 Task Definition**: Predict `n_reactions`, investigate target skewness, and justify **RMSE** (with MAE, $R^2$, MedAE, and RMSLE alongside).\n"
        "* **9.2 Train/Test Split Strategy**: Strict chronological split by `fda_dt` (Train <= 2024 Q4, Validation = 2025 Q1, Held-Out Test = 2025 Q2).\n"
        "* **9.3 Feature Engineering**: Leakage-free predictors excluding all `REAC`-derived columns, identifiers, duplicate `n_route_rows`, and disjoint calendar month dummies.\n"
        "* **9.4 Baseline Model**: Training-mean `DummyRegressor` benchmark.\n"
        "* **9.5 Model 1 — Linear Regression**: Chronological validation across feature sets, count transforms (`log1p` vs. raw), target transforms (`raw` vs. `log1p` + Duan smearing), and Ridge L2 regularization; held-out test evaluation; standardized coefficients & permutation RMSE importance; subgroup and top-residual error analysis; and practical cost-of-errors discussion."
    ))

    cells.append(nbf.v4.new_code_cell(
        "import sys\n"
        "from pathlib import Path\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "import matplotlib.pyplot as plt\n\n"
        "repo_root = Path('../../..').resolve()\n"
        "if str(repo_root) not in sys.path:\n"
        "    sys.path.insert(0, str(repo_root))\n\n"
        "from Vu.models.linear_regression.linear_regression import (\n"
        "    load_regression_data,\n"
        "    chronological_split,\n"
        "    get_feature_catalog,\n"
        "    evaluate_baseline,\n"
        "    tune_linear_regression_chronological,\n"
        "    evaluate_final_linear_regression,\n"
        "    compute_feature_importance,\n"
        "    analyze_regression_errors,\n"
        "    plot_tuning_and_distribution,\n"
        "    plot_evaluation_diagnostics,\n"
        "    plot_feature_importance,\n"
        "    plot_error_analysis,\n"
        ")\n\n"
        "figs_dir = repo_root / 'Vu' / 'figs'\n"
        "tables_dir = repo_root / 'Vu' / 'tables' / 'linear_regression'\n"
        "figs_dir.mkdir(parents=True, exist_ok=True)\n"
        "tables_dir.mkdir(parents=True, exist_ok=True)"
    ))

    # 9.1 Task Definition
    cells.append(nbf.v4.new_markdown_cell(
        "## 9.1 Task Definition\n"
        "* **Target (`n_reactions`)**: Number of distinct nonmissing MedDRA preferred terms (`REAC.pt`) per surviving report across all **1,468,250** reports (0 missing `fda_dt`, 0 missing `n_reactions`).\n"
        "* **Distribution & Skewness**: `n_reactions` has **mean = 3.2538**, **SD = 5.1920**, **median = 2.0**, **IQR = 1.0–4.0**, **99th percentile = 22.0**, **max = 226**, and **skewness = 10.90**.\n"
        "* **Primary Metric — RMSE**: Root Mean Squared Error directly measures error in reaction-count units, corresponds to the squared-error loss minimized by OLS Linear Regression, and penalizes large misses on complex multi-reaction reports. We report **MAE**, **$R^2$**, **Median AE**, and **RMSLE** alongside it, and test both raw and $\\log(1+y)$ target transforms during validation."
    ))

    cells.append(nbf.v4.new_code_cell(
        "data_file = repo_root / 'exports' / 'views' / 'REPORT_ANALYSIS.csv'\n"
        "df, audit = load_regression_data(data_file)\n"
        "pd.DataFrame([audit])"
    ))

    # 9.2 Split Strategy
    cells.append(nbf.v4.new_markdown_cell(
        "## 9.2 Train/Test Split Strategy\n"
        "All 1,468,250 reports are ordered strictly by FDA receive date (`fda_dt`):\n"
        "* **Train (`<= 2024 Q4`, `< 2025-01-01`)**: **711,737** reports (`48.47%`; mean = `3.1555`)\n"
        "* **Validation (`2025 Q1`, `2025-01-01`–`2025-03-31`)**: **363,614** reports (`24.77%`; mean = `3.3246`)\n"
        "* **Train+Val refit (`<= 2025 Q1`, `< 2025-04-01`)**: **1,075,351** reports (`73.24%`; mean = `3.2127`)\n"
        "* **Held-Out Test (`2025 Q2`, `>= 2025-04-01`)**: **392,899** reports (`26.76%`; mean = `3.3663`)"
    ))

    cells.append(nbf.v4.new_code_cell(
        "train_df, val_df, test_df, split_summary = chronological_split(df)\n"
        "train_val_df = df[df['fda_dt'] < pd.Timestamp('2025-04-01')].copy()\n"
        "split_summary.to_csv(tables_dir / 'lr_split_summary.csv', index=False)\n"
        "display(split_summary)"
    ))

    # 9.3 Feature Engineering
    cells.append(nbf.v4.new_markdown_cell(
        "## 9.3 Feature Engineering & Anti-Circularity\n"
        "Every feature derived from `REAC` (`n_reaction_rows`, `n_reactions`, `REAC.pt`), identifiers (`primaryid`, `caseid`), duplicate `n_route_rows`, and disjoint calendar `month` dummies (which do not repeat across a single 12-month chronological split) is excluded. "
        "Because the target originates from `REAC`, non-circular `OUTC` features (`has_outcome`, `n_outcomes`, `outc_*`), follow-up status (`i_f_code`), and `fda_dt` day-of-week are included alongside demographic, drug-count, route, and reporter features (with all clipping bounds, imputation medians, vocabularies, zero-variance drops, and `StandardScaler` parameters fit strictly on training data)."
    ))

    cells.append(nbf.v4.new_code_cell(
        "feature_catalog = get_feature_catalog()\n"
        "feature_catalog.to_csv(tables_dir / 'lr_feature_catalog.csv', index=False)\n"
        "display(feature_catalog)"
    ))

    # 9.4 Baseline Model
    cells.append(nbf.v4.new_markdown_cell(
        "## 9.4 Baseline Model\n"
        "A constant `DummyRegressor(strategy='mean')` predicting the training-set mean (`3.1555` for Validation; `3.2127` for Test) provides the reference benchmark."
    ))

    cells.append(nbf.v4.new_code_cell(
        "base_val, base_test, tr_mean, tv_mean = evaluate_baseline(\n"
        "    train_df['n_reactions'].to_numpy(),\n"
        "    val_df['n_reactions'].to_numpy(),\n"
        "    test_df['n_reactions'].to_numpy(),\n"
        "    train_val_df['n_reactions'].to_numpy(),\n"
        ")\n"
        "pd.DataFrame([\n"
        "    {'Split': 'Validation (2025Q1)', 'Baseline Mean': round(tr_mean, 4), **base_val},\n"
        "    {'Split': 'Test (2025Q2)', 'Baseline Mean': round(tv_mean, 4), **base_test},\n"
        "])"
    ))

    # 9.5 Model 1 - Linear Regression: Training & Validation
    cells.append(nbf.v4.new_markdown_cell(
        "## 9.5 Model 1 — Linear Regression\n"
        "### Model Training & Chronological Validation\n"
        "We compare feature sets (`Core Sec 2.3` vs. `Extended Sec 9.3`), count scaling (`log1p` vs. `raw`), target transforms (`raw` clipped at 0 vs. `log1p` with Duan smearing), and L2 regularization (`OLS alpha=0` vs. `Ridge`) on the chronological `2025 Q1` validation split."
    ))

    cells.append(nbf.v4.new_code_cell(
        "tuning_df, best_cfg = tune_linear_regression_chronological(train_df, val_df)\n"
        "tuning_df.to_csv(tables_dir / 'lr_tuning_results.csv', index=False)\n"
        "display(tuning_df)\n\n"
        "fig_tune = plot_tuning_and_distribution(\n"
        "    df['n_reactions'].to_numpy(), tuning_df, figs_dir / 'lr_tuning_and_target_dist.png'\n"
        ")\n"
        "plt.show()"
    ))

    # Evaluation
    cells.append(nbf.v4.new_markdown_cell(
        "### Evaluation on Held-Out Test Set (2025 Q2)\n"
        "We refit the selected full-rank OLS Linear Regression on `Train+Val` (`<= 2025 Q1`, `N = 1,075,351`) and evaluate once on `2025 Q2` (`N = 392,899`), comparing training, validation, and test metrics alongside residual and decile calibration diagnostics."
    ))

    cells.append(nbf.v4.new_code_cell(
        "final_res = evaluate_final_linear_regression(train_val_df, test_df, best_cfg)\n"
        "comparison_df = pd.DataFrame([\n"
        "    {'Model': f'Baseline (Train Mean = {tr_mean:.2f})', 'Split': 'Validation (2025Q1)', **{k: round(v, 5) for k, v in base_val.items()}},\n"
        "    {'Model': f'Baseline (Train+Val Mean = {tv_mean:.2f})', 'Split': 'Test (2025Q2)', **{k: round(v, 5) for k, v in base_test.items()}},\n"
        "    {'Model': f\"Model 1 - {best_cfg['algorithm']}\", 'Split': 'Train+Val (<=2025Q1)', **{k: round(v, 5) for k, v in final_res['train_metrics'].items()}},\n"
        "    {'Model': f\"Model 1 - {best_cfg['algorithm']}\", 'Split': 'Validation (2025Q1)',\n"
        "     'RMSE': round(best_cfg['val_rmse'], 5), 'MAE': round(best_cfg['val_mae'], 5),\n"
        "     'R2': round(best_cfg['val_r2'], 5), 'MedAE': round(best_cfg['val_medae'], 5),\n"
        "     'RMSLE': round(best_cfg['val_rmsle'], 5)},\n"
        "    {'Model': f\"Model 1 - {best_cfg['algorithm']}\", 'Split': 'Test (2025Q2)', **{k: round(v, 5) for k, v in final_res['test_metrics'].items()}},\n"
        "])\n"
        "comparison_df.to_csv(tables_dir / 'lr_model_comparison.csv', index=False)\n"
        "display(comparison_df)\n\n"
        "fig_eval = plot_evaluation_diagnostics(\n"
        "    final_res['y_test'], final_res['y_test_pred'],\n"
        "    final_res['test_metrics'], figs_dir / 'lr_evaluation_diagnostics.png'\n"
        ")\n"
        "plt.show()"
    ))

    # Feature Importance
    cells.append(nbf.v4.new_markdown_cell(
        "### Feature Importance\n"
        "We report both the **standardized OLS coefficients** (change in predicted `n_reactions` per 1-SD increase in each encoded feature) and **grouped permutation RMSE increase** across source predictor families on a deterministic 50,000-row held-out test sample."
    ))

    cells.append(nbf.v4.new_code_cell(
        "coef_df, perm_df = compute_feature_importance(\n"
        "    final_res['model'], final_res['preprocessor'],\n"
        "    final_res['X_test'], final_res['y_test'], best_cfg['target_transform'],\n"
        "    smear=final_res['smear'],\n"
        ")\n"
        "coef_df.to_csv(tables_dir / 'lr_coefficients.csv', index=False)\n"
        "perm_df.to_csv(tables_dir / 'lr_feature_importance.csv', index=False)\n"
        "display(perm_df)\n"
        "display(coef_df.head(15))\n\n"
        "fig_imp = plot_feature_importance(\n"
        "    coef_df, perm_df, figs_dir / 'lr_feature_importance.png',\n"
        "    target_transform=best_cfg['target_transform'],\n"
        ")\n"
        "plt.show()"
    ))

    # Error Analysis
    cells.append(nbf.v4.new_markdown_cell(
        "### Error Analysis & Largest Residuals\n"
        "We slice RMSE, MAE, and residual bias across drug-count bands, actual reaction bands, reporter occupation, reporter country, and initial vs. follow-up status, and inspect the 25 reports with the largest absolute errors."
    ))

    cells.append(nbf.v4.new_code_cell(
        "subgroup_df, top_errors_df = analyze_regression_errors(\n"
        "    test_df, final_res['y_test'], final_res['y_test_pred']\n"
        ")\n"
        "subgroup_df.to_csv(tables_dir / 'lr_error_by_subgroup.csv', index=False)\n"
        "top_errors_df.to_csv(tables_dir / 'lr_top_residuals.csv', index=False)\n"
        "display(subgroup_df)\n"
        "display(top_errors_df.head(10))\n\n"
        "fig_err = plot_error_analysis(subgroup_df, figs_dir / 'lr_error_analysis.png')\n"
        "plt.show()"
    ))

    # Cost of Errors & Limitations
    cells.append(nbf.v4.new_markdown_cell(
        "### Practical Cost of Errors & Limitations\n"
        "* **Under-predicting vs. Over-predicting**: For drug safety analysts prioritizing multi-symptom complex cases for triage, **under-predicting** `n_reactions` on extreme poly-reaction reports (`10+` reactions) is worse than slightly over-predicting on routine 1–2 reaction reports, because under-prediction pushes complex multi-system adverse events down the review queue.\n"
        "* **Limitations**: Voluntary reporting and missing demographics (`age_years` ~40% missing), MedDRA term granularity (coding administrative/product-use issues alongside clinical symptoms inflates counts), additive linearity (cannot capture nonlinear drug-count × occupation/country interactions that tree models like XGBoost can learn), and single-year temporal coverage (`2024 Q3–2025 Q2`)."
    ))

    nb["cells"] = cells

    nb_path = Path(__file__).resolve().parent / "linear_regression.ipynb"
    with nb_path.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Notebook written to {nb_path.resolve()}")

    print("Executing notebook to populate all cell outputs...")
    with tempfile.TemporaryDirectory() as tmp_jupyter:
        kdir = Path(tmp_jupyter) / "kernels" / "ecen360"
        kdir.mkdir(parents=True, exist_ok=True)
        (kdir / "kernel.json").write_text(
            json.dumps({
                "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                "display_name": "ECEN360",
                "language": "python",
            }),
            encoding="utf-8",
        )
        prev_jpath = os.environ.get("JUPYTER_PATH")
        os.environ["JUPYTER_PATH"] = tmp_jupyter + (os.pathsep + prev_jpath if prev_jpath else "")
        try:
            client = NotebookClient(nb, timeout=600, kernel_name="ecen360")
            client.execute(cwd=str(nb_path.parent))
        finally:
            if prev_jpath is None:
                os.environ.pop("JUPYTER_PATH", None)
            else:
                os.environ["JUPYTER_PATH"] = prev_jpath

    with nb_path.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print("Notebook executed and saved successfully!")


if __name__ == "__main__":
    build_and_run_notebook()
