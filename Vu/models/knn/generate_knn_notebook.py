"""Script to generate and execute Vu/models/knn/knn_classification.ipynb."""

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
        "# Section 8: Classification — K-Nearest Neighbors (KNN)\n"
        "**Author:** Vu Le (Researcher 2, UIN: 834002394)  \n"
        "**Team:** Skibbidi  \n"
        "**Course:** ECEN 360 - Computational Data Science (Fall 2026)  \n"
        "**Project:** FDA Adverse Event Monitoring System (AEMS / FAERS) Data Quality & Integration\n\n"
        "---\n\n"
        "## Overview\n"
        "This notebook implements the Section 8 classification workflow using a **K-Nearest Neighbors (KNN)** classifier "
        "to predict `target_DE_HO` (recorded Death or Hospitalization) on surviving FDA AEMS reports from **2024 Q3 through 2025 Q2**.\n\n"
        "It adheres strictly to the project specification in `ECEN360_FPA_AEMS_Report/report.tex`:\n"
        "* **8.1 Task Definition**: Predict `target_DE_HO` on outcome-labeled reports (`N = 804,540`), excluding unlabeled reports (`663,710`, 45.20%) and justifying ROC-AUC as the primary metric.\n"
        "* **8.2 Train/Test Split Strategy**: Chronological split ordered by `fda_dt` (Train <= 2024 Q4, Validation = 2025 Q1, Held-Out Test = 2025 Q2).\n"
        "* **8.3 Feature Selection**: Strictly restricted to the 12 leakage-free demographic, drug-profile, and report-metadata predictors (zero outcome, REAC, or INDI leakage).\n"
        "* **8.4 Baseline Model**: Majority-class classifier.\n"
        "* **8.5 Model — K-Nearest Neighbors**: Time-respecting hyperparameter tuning, held-out test evaluation, permutation feature importance, False Positive / False Negative error analysis, and practical cost-of-errors discussion."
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
        "from Vu.models.knn.knn_classifier import (\n"
        "    load_classification_data,\n"
        "    chronological_split,\n"
        "    get_feature_catalog,\n"
        "    evaluate_baseline,\n"
        "    tune_knn_chronological,\n"
        "    evaluate_final_knn,\n"
        "    compute_permutation_importance,\n"
        "    analyze_errors,\n"
        "    plot_tuning_curves,\n"
        "    plot_evaluation_curves,\n"
        "    plot_feature_importance,\n"
        "    plot_error_analysis,\n"
        ")\n\n"
        "figs_dir = repo_root / 'Vu' / 'figs'\n"
        "tables_dir = repo_root / 'Vu' / 'tables' / 'knn'\n"
        "figs_dir.mkdir(parents=True, exist_ok=True)\n"
        "tables_dir.mkdir(parents=True, exist_ok=True)"
    ))

    # 8.1 Task Definition
    cells.append(nbf.v4.new_markdown_cell(
        "## 8.1 Task Definition\n"
        "* **Target Variable (`target_DE_HO`)**:\n"
        "  * `1`: Death (`DE`) or Hospitalization (`HO`) recorded in `OUTC`.\n"
        "  * `0`: At least one other valid outcome (`LT`, `DS`, `CA`, `RI`, `OT`) recorded without `DE` or `HO`. Note: `0` does **not** guarantee clinical non-seriousness (e.g., life-threatening or disabling events without hospitalization/death still have `target_DE_HO = 0`).\n"
        "  * **Missing Outcome Handling**: **663,710** of **1,468,250** retained reports (**45.20%**) have no valid outcome record and are excluded from supervised classification rather than imputed as `0` (which would falsely conflate unrecorded outcomes with non-DE/HO cases). This leaves **804,540** labeled reports.\n"
        "* **Class Base Rate**: Across the 804,540 modeled reports, **383,386 (47.65%)** are positive (`DE/HO = 1`) and **421,154 (52.35%)** are negative (`0`).\n"
        "* **Primary Evaluation Metric — ROC-AUC**: Because the dataset is nearly balanced and regulators use predicted probabilities to prioritize reports along a risk spectrum rather than only at a fixed 0.5 cutoff, **ROC-AUC** is chosen as the primary discrimination metric (a naive majority-class baseline achieves **ROC-AUC = 0.5000**). We also report **PR-AUC**, **Accuracy**, **F1**, **Precision**, **Recall**, and **Brier score**."
    ))

    cells.append(nbf.v4.new_code_cell(
        "data_file = repo_root / 'exports' / 'views' / 'REPORT_ANALYSIS.csv'\n"
        "df, audit = load_classification_data(data_file)\n"
        "pd.DataFrame([audit])"
    ))

    # 8.2 Train/Test Split Strategy
    cells.append(nbf.v4.new_markdown_cell(
        "## 8.2 Train/Test Split Strategy\n"
        "Because AEMS reports arrive sequentially over time (`fda_dt`), a **random split** would leak future quarterly reporting trends, drug introductions, and follow-up patterns into training, inflating performance estimates.\n\n"
        "We enforce a strict **chronological split** on `fda_dt` (0 labeled reports are missing `fda_dt`):\n"
        "* **Training set (`<= 2024 Q4`, `fda_dt < 2025-01-01`)**: **380,781** reports (47.33% of labeled data; 48.01% `DE/HO`).\n"
        "* **Validation set (`2025 Q1`, `2025-01-01` to `2025-03-31`)**: **201,630** reports (25.06%; 48.21% `DE/HO`) — used exclusively for time-respecting hyperparameter tuning.\n"
        "* **Train+Val refit (`<= 2025 Q1`, `fda_dt < 2025-04-01`)**: **582,411** reports (72.39%; 48.08% `DE/HO`) — used to fit the final preprocessor and KNN index.\n"
        "* **Held-Out Test set (`2025 Q2`, `fda_dt >= 2025-04-01`)**: **222,129** reports (27.61%; 46.53% `DE/HO`) — evaluated once after hyperparameter selection."
    ))

    cells.append(nbf.v4.new_code_cell(
        "train_df, val_df, test_df, split_summary = chronological_split(df)\n"
        "train_val_df = df[df['fda_dt'] < pd.Timestamp('2025-04-01')].copy()\n"
        "split_summary.to_csv(tables_dir / 'knn_split_summary.csv', index=False)\n"
        "display(split_summary)"
    ))

    # 8.3 Feature Selection
    cells.append(nbf.v4.new_markdown_cell(
        "## 8.3 Feature Selection (Leakage & Confound Prevention)\n"
        "All predictors are restricted to the 12 non-circular Section 2.3 candidates:\n"
        "* **Excluded Circular/Confounded Fields**: All `outc_*` flags, `n_outcomes`, `n_outcome_rows`, `outcome_codes`, `target_DE_HO`, `REAC` preferred terms (which can restate death/hospitalization), `INDI` indication terms (which confound underlying disease severity), `rept_cod` (expedited rules encode seriousness), identifiers (`primaryid`, `caseid`), and the duplicate audit column `n_route_rows`.\n"
        "* **Fit-on-Train-Only Preprocessing**: Extreme continuous outliers (`age_years > 120`, extreme `wt_kg`) are clipped using `[0, 120]` and training `[0.1%, 99.9%]` quantiles; missing continuous values get explicit missingness flags + training medians; skewed drug/route counts use `log1p`; top-15 countries/routes and `rpsr_codes` vocabularies are learned strictly from the training split."
    ))

    cells.append(nbf.v4.new_code_cell(
        "feature_catalog = get_feature_catalog()\n"
        "feature_catalog.to_csv(tables_dir / 'knn_feature_catalog.csv', index=False)\n"
        "display(feature_catalog)"
    ))

    # 8.4 Baseline Model
    cells.append(nbf.v4.new_markdown_cell(
        "## 8.4 Baseline Model\n"
        "A majority-class `DummyClassifier(strategy='most_frequent')` predicts `0` (the 52.35% majority class in training) for every report. "
        "It achieves **ROC-AUC = 0.5000**, **Accuracy = 51.79%** on Validation (`2025 Q1`), **Accuracy = 53.47%** on Test (`2025 Q2`), and **F1 = 0.0000** for identifying `DE/HO`."
    ))

    cells.append(nbf.v4.new_code_cell(
        "base_val, base_test = evaluate_baseline(\n"
        "    train_df['target_DE_HO'].to_numpy(),\n"
        "    val_df['target_DE_HO'].to_numpy(),\n"
        "    test_df['target_DE_HO'].to_numpy(),\n"
        ")\n"
        "pd.DataFrame([\n"
        "    {'Split': 'Validation (2025Q1)', **base_val},\n"
        "    {'Split': 'Test (2025Q2)', **base_test},\n"
        "])"
    ))

    # 8.5 Model - KNN: Training & Hyperparameter Tuning
    cells.append(nbf.v4.new_markdown_cell(
        "## 8.5 Model — K-Nearest Neighbors (KNN)\n"
        "### Model Training & Chronological Hyperparameter Tuning\n"
        "We chose **K-Nearest Neighbors (`euclidean` metric, `algorithm='brute'`)** as a non-parametric, instance-based benchmark that classifies each report by comparing outcomes among the `k` most similar prior reports in scaled demographic, drug-regimen, route, and reporter space.\n\n"
        "We tuned three hyperparameters on the chronological **2025 Q1 validation set** (`N = 201,630`):\n"
        "1. `n_neighbors`: `[5, 11, 21, 35, 51, 75, 101, 151]`\n"
        "2. `weights`: `uniform` vs. `distance` ($1/d$)\n"
        "3. `scaling`: standardizing continuous features only vs. standardizing all encoded features (`StandardScaler`)\n\n"
        "**Key Tuning Finding**: `uniform` weighting consistently beats `distance` weighting by ~0.017 ROC-AUC (`0.6652` vs. `0.6481` at `k=75`). Because tabular FAERS records contain many exact categorical/count ties, inverse-distance weighting assigns excessive weight to exact-match or near-zero-distance duplicates, overfitting local noise. Standardizing all features (`all_features`) with `k = 75` and `uniform` voting maximizes validation ROC-AUC (**0.6652**, Accuracy **61.78%**)."
    ))

    cells.append(nbf.v4.new_code_cell(
        "tuning_df, best_cfg = tune_knn_chronological(train_df, val_df)\n"
        "tuning_df.to_csv(tables_dir / 'knn_tuning_results.csv', index=False)\n"
        "display(tuning_df.head(10))\n\n"
        "fig_tune = plot_tuning_curves(tuning_df, figs_dir / 'knn_k_tuning_curve.png')\n"
        "plt.show()"
    ))

    # Evaluation
    cells.append(nbf.v4.new_markdown_cell(
        "### Evaluation on Held-Out Test Set (2025 Q2)\n"
        "Refitting the `k = 75, uniform` KNN index and preprocessor on all `Train + Val` reports (`<= 2025 Q1`, `N = 582,411`) and evaluating on the held-out **2025 Q2** quarter (`N = 222,129`):\n"
        "* **Test ROC-AUC**: **0.6674** (+0.1674 over the 0.5000 baseline).\n"
        "* **Test Accuracy**: **62.33%** (+8.86 percentage points over the 53.47% majority-class baseline).\n"
        "* **Test PR-AUC**: **0.6258** (vs. 0.4653 base rate) | **Test F1**: **0.5699** | **Precision**: **60.80%** | **Recall**: **53.63%** | **Brier**: **0.2275**.\n"
        "* **Overfitting Check**: Training ROC-AUC on a 50,000-row sample is **0.6975** (including self) and **0.6799** (leave-one-out excluding self), compared to **0.6652** (Validation) and **0.6674** (Test)—a modest 0.0124 LOO-to-Test gap showing stable temporal generalization without severe overfitting."
    ))

    cells.append(nbf.v4.new_code_cell(
        "final_res = evaluate_final_knn(train_val_df, test_df, best_cfg)\n"
        "final_res['confusion_matrix_df'].to_csv(tables_dir / 'knn_confusion_matrix.csv', index=False)\n"
        "display(final_res['confusion_matrix_df'])\n\n"
        "comparison_df = pd.DataFrame([\n"
        "    {'Model': 'Baseline (Majority Class)', 'Split': 'Validation (2025Q1)', **{k: round(v, 5) for k, v in base_val.items()}},\n"
        "    {'Model': 'Baseline (Majority Class)', 'Split': 'Test (2025Q2)', **{k: round(v, 5) for k, v in base_test.items()}},\n"
        "    {'Model': f\"KNN (k={best_cfg['n_neighbors']}, {best_cfg['weights']})\", 'Split': 'Train Sample (incl. self)', **{k: round(v, 5) for k, v in final_res['train_metrics_incl'].items()}},\n"
        "    {'Model': f\"KNN (k={best_cfg['n_neighbors']}, {best_cfg['weights']})\", 'Split': 'Train Sample (LOO excl. self)', **{k: round(v, 5) for k, v in final_res['train_metrics_loo'].items()}},\n"
        "    {'Model': f\"KNN (k={best_cfg['n_neighbors']}, {best_cfg['weights']})\", 'Split': 'Validation (2025Q1)',\n"
        "     'ROC-AUC': round(best_cfg['val_roc_auc'], 5), 'PR-AUC': round(best_cfg['val_pr_auc'], 5),\n"
        "     'Accuracy': round(best_cfg['val_accuracy'], 5), 'F1': round(best_cfg['val_f1'], 5),\n"
        "     'Precision': round(best_cfg['val_precision'], 5), 'Recall': round(best_cfg['val_recall'], 5),\n"
        "     'Brier': round(best_cfg['val_brier'], 5)},\n"
        "    {'Model': f\"KNN (k={best_cfg['n_neighbors']}, {best_cfg['weights']})\", 'Split': 'Test (2025Q2)', **{k: round(v, 5) for k, v in final_res['test_metrics'].items()}},\n"
        "])\n"
        "comparison_df.to_csv(tables_dir / 'knn_model_comparison.csv', index=False)\n"
        "display(comparison_df)\n\n"
        "fig_eval = plot_evaluation_curves(\n"
        "    final_res['y_test'], final_res['y_test_prob'], final_res['confusion_matrix'],\n"
        "    final_res['test_metrics'], figs_dir / 'knn_evaluation_curves.png'\n"
        ")\n"
        "plt.show()"
    ))

    # Feature Importance
    cells.append(nbf.v4.new_markdown_cell(
        "### Feature Importance (Permutation ROC-AUC Drop)\n"
        "Because KNN has no parametric weights, we measure **permutation feature importance** across the 12 source predictors on a deterministic 25,000-row held-out test sample (3 repeats per feature):\n"
        "1. **`route_codes`** (Mean AUC Drop = **0.0614**) — administration route (e.g., intravenous/drip vs. oral/subcutaneous) is the single strongest separator of inpatient/fatal severity.\n"
        "2. **`reporter_country`** (**0.0605**) and **`occp_cod`** (**0.0450**) — reporting system origin (e.g., clinician-heavy JP/FR vs. consumer-heavy US/GB; pharmacists vs. lawyers/consumers) strongly shapes neighborhood outcome rates.\n"
        "3. **Patient Demographics** (`age_years`: **0.0230**, `sex`: **0.0187**, `age_grp`: **0.0179**, `wt_kg`: **0.0146**) form the middle tier, followed by drug counts (`n_drug_rows`: **0.0085**, `rpsr_codes`: **0.0078**, `n_drugs`: **0.0077**, `n_suspect_drugs`: **0.0039**, `n_route_codes`: **0.0003**)."
    ))

    cells.append(nbf.v4.new_code_cell(
        "imp_df = compute_permutation_importance(\n"
        "    test_df, final_res['preprocessor'], final_res['nn_model'],\n"
        "    final_res['y_train_val'], best_cfg,\n"
        ")\n"
        "imp_df.to_csv(tables_dir / 'knn_feature_importance.csv', index=False)\n"
        "display(imp_df)\n\n"
        "fig_imp = plot_feature_importance(imp_df, figs_dir / 'knn_feature_importance.png')\n"
        "plt.show()"
    ))

    # Error Analysis
    cells.append(nbf.v4.new_markdown_cell(
        "### Error Analysis (False Positives vs. False Negatives)\n"
        "Examining the **35,744 False Positives** (30.10% FPR) and **47,931 False Negatives** (46.37% FNR) on `2025 Q2` reveals clear, interpretable error regimes:\n"
        "* **False Negatives Concentrate in Consumer / Legal / Low-Acuity Channels**:\n"
        "  * **Lawyers (`LW`)**: 70.03% FNR (only 15.73% actual `DE/HO`, so KNN predicts low probability ~16.16% and misses the rare positive legal reports).\n"
        "  * **Great Britain (`GB`) & Consumers (`CN`)**: 76.92% FNR in GB and 58.88% FNR among `CN` reports (many consumer reports lack `DE/HO`, pulling `k=75` neighborhoods below 0.5).\n"
        "  * **Missing Age (`75,814` test reports)**: 60.39% FNR vs. 29.81% FNR for `65+`.\n"
        "* **False Positives Concentrate in Clinician-Heavy / High-Burden Channels**:\n"
        "  * **France (`FR`) & Japan (`JP`)**: 55.37% FPR and 51.31% FPR, alongside **Pharmacists (`PH`, 51.24% FPR)**, **Age 65+ (49.47% FPR)**, and **10+ Drugs (46.51% FPR)**—in these high-risk neighborhoods, >50% of neighbors have `DE/HO`, causing non-`DE/HO` cases (95.70% of which carry `outc_OT` Other Serious, plus 5.03% `outc_LT`) to be flagged positive."
    ))

    cells.append(nbf.v4.new_code_cell(
        "subgroup_err_df, outcome_err_df = analyze_errors(\n"
        "    test_df, final_res['y_test'], final_res['y_test_prob'], final_res['y_test_pred']\n"
        ")\n"
        "subgroup_err_df.to_csv(tables_dir / 'knn_error_by_subgroup.csv', index=False)\n"
        "outcome_err_df.to_csv(tables_dir / 'knn_error_outcome_breakdown.csv', index=False)\n"
        "display(outcome_err_df)\n"
        "display(subgroup_err_df)\n\n"
        "fig_err = plot_error_analysis(subgroup_err_df, figs_dir / 'knn_error_analysis.png')\n"
        "plt.show()"
    ))

    # Cost of Errors & Limitations
    cells.append(nbf.v4.new_markdown_cell(
        "### Practical Cost of Errors & Limitations\n"
        "* **False Negatives vs. False Positives**: For post-market pharmacovigilance triage, **False Negatives (missing a Death or Hospitalization, 46.37% FNR at threshold 0.5)** are substantially costlier than **False Positives (30.10% FPR)**, because delayed detection of fatal or inpatient safety signals risks continued patient harm, whereas a false positive triggers secondary analyst review (especially since 95.7% of FPs still carry an `Other Serious` outcome code). In deployment, regulators can lower the KNN probability threshold below 0.5 along the well-calibrated reliability curve (`Brier = 0.2275`) to trade precision for higher recall.\n"
        "* **Limitations**:\n"
        "  1. **Voluntary & Missing-Outcome Selection**: 45.20% of retained reports lack valid outcome codes and are excluded; `target_DE_HO = 0` includes other serious outcomes (`LT`, `DS`, `CA`).\n"
        "  2. **No Drug-Identity or Indication Features**: By Section 2.3 design (avoiding confounding and high-dimensional text leakage), KNN sees drug counts and routes, not specific active ingredients (`prod_ai`), capping maximum achievable discrimination (~0.67 ROC-AUC).\n"
        "  3. **Curse of Dimensionality & Inference Cost**: Euclidean KNN weights all scaled dimensions equally and requires scanning the 582,411-row reference index at inference time, making tree-based or linear parametric models (`Logistic Regression`, `XGBoost`) faster at scoring and better suited for feature interaction learning."
    ))

    nb["cells"] = cells

    nb_path = Path(__file__).resolve().parent / "knn_classification.ipynb"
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
            client = NotebookClient(nb, timeout=1200, kernel_name="ecen360")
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
