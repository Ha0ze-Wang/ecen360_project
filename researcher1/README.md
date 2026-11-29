# Researcher 1 — XGBoost Poisson regression

Copy this folder into the repository root. Activate the ECEN360 environment and install `python -m pip install 'xgboost>=2.1,<4'`.

Use the team's existing validated `exports/views/REPORT_ANALYSIS.csv` (ask the data engineer for this export if absent). From the repository root run:

```
python researcher1/xgboost_poisson.py --trials 12 --jobs 4
```

Default FDA receipt-date cutoffs: before 2025-01-01 training; January–March validation; April–June test. Confirm these cutoffs with the other regression owners before reporting scores; override with `--validation-start`, `--test-start`, `--test-end`. All models should use identical eligible reports and metric. Missing/invalid dates and invalid targets are excluded; zero targets retained as recorded distinct-term counts, not proof of no clinical reactions. The latest-version snapshot can introduce retrospective selection bias; this is not a fully prospective clinical validation.

The model uses only allowlisted demographics, drug/route/indication counts, reporter metadata and receipt calendar fields. No reaction-derived predictors or outcomes. Categorical levels are learned on training only; numeric missing values use XGBoost native handling. Twelve reproducible random configurations are tuned using validation MAE and early stopping. The best training-only model is retained without refitting; test data are not used for selection. Mean and median training-only constant baselines are evaluated with MAE, RMSE, R² and Poisson deviance. Outputs appear under `exports/regression/researcher1/` (git ignored). Copy appropriate small charts/tables into report figures or your own tracked results folder. Check `audit.json`, `metrics.csv`, `tuning.csv`, `best_parameters.json`, and error breakdowns before writing conclusions. The model estimates recorded counts, not causal drug risks. AI assistance should be disclosed and the student should verify and understand the implementation.
