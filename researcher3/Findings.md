# Researcher 3 analysis - README workflow rerun

Sina Saberi | Researcher 3 | ECEN 360 | README workflow rerun | November 8, 2026

Scope: Statistical Outlier Detection (5 TM), Outcome by Drug Role (2 TM), Reaction Count by Demographics (2 TM), and Polypharmacy and Risk (5 TM): 14 TM total. The attached project plan determines these assignments; the report template contribution examples are not treated as assignments.

All four committed quarterly archives, 2024Q3 through 2025Q2, were analyzed without sampling. From 1,610,006 DEMO rows, the repository rules removed 131 duplicate copies, 5,018 FDA-deleted report versions and 136,607 superseded versions. The result is 1,468,250 unique case/report pairs. The latest version means the latest available in these four files, not necessarily the latest ever filed.

The endpoint is recorded death OR hospitalization (DE/HO), matching the draft report. It is observed for 804,540 reports; 383,386 have DE/HO. The remaining 663,710 reports (45.20%) have no valid outcome and are excluded from outcome rates and models. A zero means other valid outcomes were recorded without DE/HO; it does not mean non-seriousness.

Drug count is the number of distinct drug_seq values per surviving report. Suspect count includes PS or SS sequences. It is not a count of unique ingredients, verified concurrent medicines, or all medicines a patient takes. Reaction count is the number of distinct nonmissing MedDRA preferred terms per report. Detail tables are aggregated before joining to DEMO, preventing multiplicative joins.

The complete setup.ipynb workflow processed all seven source tables in the ECEN360 conda environment before this analysis loaded the validated REPORT_ANALYSIS and cleaned DRUG exports. All statistical findings concern submitted reports. Reporting selection, missingness, underlying illness, unmeasured indications and possible duplicate cases with different identifiers limit interpretation. The FDA states that these reports cannot establish causation or event incidence [1].

## Statistical Outlier Detection

Method. Screen age in years, total drug entries, suspect drug entries and distinct reactions using values outside Q1 - 1.5 IQR or Q3 + 1.5 IQR; also tabulate 3 IQR flags [2]. Quantiles use pandas linear interpolation and exclude missing values. These are descriptive screens, not normal-distribution tests. Counts are strongly skewed, so large-count flags need review rather than automatic deletion. Separate age >120 flags preserve the upstream review rule.

Results. At least one 1.5 IQR rule flags 317,585 reports (21.63%). Age has 587,334 unavailable values, which are not classified as outliers. The age upper fence is 117.5 years; all 21 flagged ages also exceed 120. The total-drug and reaction upper fences are 8.5; the suspect-drug fence is 3.5. Per-variable denominators and both thresholds are in outlier_summary.csv.

Source investigation. Report 246989092 records age=800 and age_cod=DEC in the original file, giving 8,000 years. This is biologically implausible and is evidence of a source value/unit error, not a conversion bug; the intended age cannot be recovered. Report 238409473 contains 4,113 distinct drug sequence numbers but only 201 distinct raw drug names, and 84 reaction rows representing 70 distinct terms. Its high count is present in the source and is not join inflation. It does not establish 4,113 concurrent medications. The raw_extreme_audit.csv file records checks for the top five records in each screened variable.

Decision. Retain the original records and statistical flags, without capping or deleting the primary descriptive data. Do not invent corrected ages or classify unverified large counts as genuine clinical extremes. A secondary fit excludes all 1.5 IQR flags; a separate complete-demographics fit excludes ages over 120. statistical_cleaning_log.csv records zero rows removed and zero values capped in the main analysis. The sensitivity fit cannot estimate the 10+ drug contrast because all those reports exceed the total-drug fence.

![Statistical Outlier Detection](../ECEN360_FPA_AEMS_Report/figs/researcher3/outliers.png)

## Outcome by Drug Role

Method. A report may contain both primary-suspect (PS) and concomitant (C) drugs. Therefore the main comparison uses mutually exclusive PS+C and PS-without-C report groups. Each report contributes once. SS, I and DN can coexist in those groups. Overlapping role-specific summaries are provided separately and must not be treated as independent samples. The role refers to reporter attribution, not established drug causation.

Results. PS+C reports have 135,870 DE/HO outcomes among 267,490 labeled reports (50.79%), versus 247,516 of 537,049 (46.09%) for PS without C: a 4.71 percentage-point difference. Missing outcomes affect 117,200 of 384,690 PS+C reports and 546,510 of 1,083,559 PS-without-C reports. Differential outcome availability can bias the comparison.

A two-group chi-square test with Yates correction gives chi-square=1585.23, df=1, p<0.001 and Cramer V=0.044. Expected counts exceed 127,000. One C-without-PS report has no DE/HO; it is shown descriptively but excluded from this test because it cannot support a meaningful group comparison. The error bars are 95% Wilson intervals [3].

Conclusion. Reports listing concomitant drugs alongside a primary suspect have a higher observed DE/HO proportion, but the association is small by Cramer V and unadjusted. Almost every report contains PS, so an independent PS-versus-C comparison is not identifiable here. Severity, medication burden and reporting practices may explain the difference.

![Outcome by Drug Role](../ECEN360_FPA_AEMS_Report/figs/researcher3/drug_role.png)

## Reaction Count by Demographics

Method. Compare recorded reaction counts across age bands 0-17, 18-44, 45-64 and 65+, sex, and reporter occupation. Ages are converted using the repository unit factors. Missing groups are shown descriptively and omitted from their respective hypothesis tests. Kruskal-Wallis tests compare rank distributions, with tie correction and Holm adjustment across the three tests [4]. Epsilon-squared is max(0, (H-k+1)/(N-k)); This effect size is reported alongside p-values. Spearman correlation evaluates the age-count trend without assuming linearity.

Results. Mean reaction counts are 3.23, 4.07, 3.63 and 3.26 across the four ascending age bands. Female reports average 3.61 reactions versus 2.99 for male reports. The age, sex and reporter tests all have Holm-adjusted p<0.001, but epsilon-squared is only 0.00215, 0.00216 and 0.00303, respectively. Medians are 2 across all observed age and sex groups. These large-sample differences have small rank-based effect sizes.

Age and reaction count have a weak negative Spearman association (rho=-0.0505, N=880,916, p<0.001). Thus older patients do not consistently have more listed reactions in this dataset. The 18-44 group has the largest mean. Lawyer reports average 4.73 reactions (N=6,500), pharmacists 2.39 (N=81,564), consumers 3.12 and physicians 3.20. HP is retained as the separate source occupation code; it is not merged into MD or PH.

Conclusion. Reaction counts reflect reporting detail as well as patient experiences. Missing age affects 40.00% of reports; sex and occupation are also incomplete. Counts include MedDRA terms that may describe circumstances or product-use issues, not just distinct clinical injuries. These are descriptive associations, not demographic effects on biological susceptibility. No pairwise causal claim follows from the omnibus tests.

![Reaction Count by Demographics](../ECEN360_FPA_AEMS_Report/figs/researcher3/reaction_demographics.png)

## Polypharmacy and Risk

Question. Are patients taking more drugs at higher risk of serious outcomes? Operationally, this study asks whether reports listing more distinct drug sequence entries have higher recorded DE/HO proportions among outcome-labeled reports. It cannot estimate a patient risk or all-serious-outcome incidence.

Method. Compare total and suspect entry counts in prespecified bands 1, 2-4, 5-9 and 10+. Fit separate binomial logistic models for each count, with 1 as reference, adjusted for age band, sex, reporter occupation, receipt quarter and US versus other/missing reporter country. Missing demographic groups remain explicit categories. Grouped success/failure counts yield the same likelihood as report-level Bernoulli observations sharing those covariates [5]. Wald confidence intervals assume independent reports and a correctly specified additive logit; they do not incorporate reporting bias.

Three outcome-labeled reports have receipt quarters outside 2024Q3-2025Q2 and are excluded only from adjusted fits. A single zero-suspect report is also excluded from the suspect fit to avoid a separated sparse category. Total-model N=804,537; suspect-model N=804,536. All fits converged, have full-rank design matrices, and finite coefficients and interval endpoints.

Results. DE/HO proportions rise from 44.77% (1 entry) to 46.15% (2-4), 49.53% (5-9) and 57.82% (10+). For suspect entries the corresponding values are 45.65%, 48.80%, 51.60% and 56.67%. The 10+ versus 1 total-entry contrast is 13.05 percentage points before adjustment.

Adjusted total-entry odds ratios are 1.038 (95% CI 1.027-1.049) for 2-4, 1.167 (95% CI 1.151-1.183) for 5-9 and 1.625 (95% CI 1.602-1.649) for 10+, each versus 1. For 10+ suspect entries the adjusted odds ratio is 1.705 (95% CI 1.667-1.745). Odds ratios are not risk ratios, particularly with a common endpoint.

Sensitivity. Excluding all IQR-flagged reports leaves 573,903 eligible labeled reports; the 5-9 versus 1 odds ratio remains 1.125 (95% CI 1.104-1.147). This band now contains only 5-8 total entries, and the 10+ band is absent. It supports the direction at moderate counts, not robustness of the extreme contrast.

Restricting to observed age, sex and reporter occupation, with age at most 120, leaves 476,752 eligible reports. The 10+ odds ratio is 1.687 (95% CI 1.656-1.718). Counting only sequence numbers with PS, SS, C or I (excluding DN-only entries) gives a 10+ odds ratio of 1.625 (95% CI 1.602-1.649). Missing-category adjustment does not repair nonrandom missingness; complete-case results also concern a selected subset.

Answer. Yes, more listed drug entries are associated with higher odds of recorded death/hospitalization within these submitted reports, including after the measured adjustments. This does not show that taking more medicines causes serious outcomes. Underlying illness and indications are not controlled; medication timing and exposure denominators are unavailable. Follow-up case selection, reporting incentives, unresolved cross-case duplicates and selective outcome availability remain limitations. Use this as a signal for further case review, not prescribing advice.

Practical follow-up. Review the high-entry reports and implausible age units with the data engineer. For future work, harmonize product names and active ingredients, distinguish concurrent therapy from historical listings, and obtain clinical severity/indication information. Revisit missing-outcome selection before interpreting any clinical association.

![Polypharmacy and Risk](../ECEN360_FPA_AEMS_Report/figs/researcher3/drug_band.png)

![Polypharmacy and Risk](../ECEN360_FPA_AEMS_Report/figs/researcher3/suspect_band.png)

## Reproducibility and disclosure

Reproducibility and disclosure. The package includes the runnable analysis, raw-record audit, notebook, source hashes, cleaning logs, row-level outlier flags, all tables and plots. The upstream 142-test suite and five analysis edge-case tests were rerun in ECEN360 and passed. Assertions check unique case/report keys, detail-to-case agreement, suspect counts bounded by total counts, and model convergence/rank. Codex generated the code and draft narrative and ran these checks. Sina must review the output and be able to explain it; no human review is claimed. This work covers the four midterm assignments, not a final-project predictive model.

## Sources

- [[1] FDA, openFDA drug adverse event data: interpretation limits](https://open.fda.gov/apis/drug/event/)

- [[2] NIST, What are outliers in the data? IQR fences](https://itl.nist.gov/div898/handbook/prc/section1/prc16.htm)

- [[3] statsmodels, proportion_confint: Wilson intervals](https://www.statsmodels.org/stable/generated/statsmodels.stats.proportion.proportion_confint.html)

- [[4] SciPy, Kruskal-Wallis test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kruskal.html)

- [[5] statsmodels, Generalized Linear Model](https://www.statsmodels.org/stable/generated/statsmodels.genmod.generalized_linear_model.GLM.html)

- [[6] Source repository and quarterly archives (commit 171a88e0a5ab)](https://github.com/Ha0ze-Wang/ecen360_project/tree/171a88e0a5ab3a102455c7af843afabf1e473247)