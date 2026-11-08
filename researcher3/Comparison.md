# README rerun compared with the previous report
Both runs use repository commit `171a88e0a5ab3a102455c7af843afabf1e473247` and the same four raw archives. The new run executes the complete README notebook before analysis.
| Measure | Previous | README rerun | Difference |
|---|---:|---:|---:|
| Surviving reports | 1,468,250 | 1,468,250 | 0 |
| Outcome-labeled reports | 804,540 | 804,540 | 0 |
| DE/HO outcomes | 383,386 | 383,386 | 0 |
| Missing outcomes | 663,710 | 663,710 | 0 |
| Missing age | 587,334 | 587,334 | 0 |
| Any 1.5 IQR flag | 317,585 | 317,585 | 0 |
| Age above 120 | 21 | 21 | 0 |

| Adjusted total-drug contrast | Previous OR | Rerun OR | Rerun 95% CI |
|---|---:|---:|---|
| 2-4 vs 1 | 1.037649935 | 1.037649935 | 1.026517-1.048904 |
| 5-9 vs 1 | 1.166510787 | 1.166510787 | 1.150704-1.182535 |
| 10+ vs 1 | 1.625296495 | 1.625296495 | 1.601843-1.649094 |

## Full-data checks
- Reports found only in the previous/new run: 0/0.
- 23 analysis columns compared across every common report: 0 differing cells.
- All 13 result tables compared: 0 differ beyond numerical tolerance.
- Summary metrics differing: 0.
- Row-level outlier flags differing: 0.
Numeric input tolerance is rtol=atol=1e-12. Computed-result tolerance is rtol=1e-10, atol=1e-12. Counts and categories compare exactly. See the comparison CSV files for every checked field and table.

**Conclusion: the earlier numerical findings reproduce through the complete README workflow. No reported numerical conclusion needs correction. Use the revised export-based workflow going forward.**

## Missing-value representation correction
The official export preserves missing values in each individual OUTC indicator for 663,710 reports without valid outcomes. The previous shortcut stored False in those indicator columns. The new analysis preserves the official nullable Boolean representation. Observed indicator values agree; the primary DE/HO target was missing in both runs and is unchanged. These individual indicators were not model predictors, so this representation correction does not alter the tested outcomes, rates or models.
The complete README workflow also validates and exports therapy, indication, report-source and dose features that the earlier shortcut did not process. Reproduction of these four analyses is not a claim that the earlier shortcut reproduced every column of every upstream view.

## Environment comparison
| Component | Previous | README rerun |
|---|---|---|
| python | 3.13.14 | 3.15.2 |
| numpy | 2.5.2 | 2.5.4 |
| pandas | 3.0.5 | 3.1.1 |
| scipy | 1.18.1 | 1.18.1 |
| matplotlib | 3.11.1 | 3.11.2 |
| statsmodels | 0.15.0 | 0.15.0 |

The README does not pin versions. The rerun used the named ECEN360 conda environment; a PyYAML pip build issue was resolved by installing the conda package, then installing the README requirements. The repository processing source is unchanged.
The notebook was executed programmatically with a fresh ECEN360 Jupyter kernel, repository-root working directory, all 17 code cells in order. An initial normalize_now=True run rebuilt all seven caches before a heatmap type error. A single plotting fix, to_numpy(dtype=float), enabled the completed restart with normalize_now=False and the freshly validated caches, as the README permits. No cleaning or integration logic was modified. It was not replaced by a separate four-table pipeline.
See workflow_verification.json, environment.yml, results/provenance.json and the comparison/ tables. The full executed notebooks and audit logs are retained in the separately delivered evidence package.
The supplied report folder is the integration base for the revised report. Its existing Outcome by Reporter Type section and existing figures/style are preserved. The integrated source and compiled PDF are included in this repository.
