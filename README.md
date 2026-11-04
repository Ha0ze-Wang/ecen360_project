# FDA AEMS Data Quality and Integration

## Set up the conda environment

Open a conda-enabled terminal in the repository root, then run:

```powershell
conda create --name ECEN360 python pip
conda activate ECEN360
python -m pip install -r requirements.txt
python -m ipykernel install --user --name ECEN360 --display-name "ECEN360"
python -m jupyterlab setup.ipynb
```

If the `ECEN360` environment already exists, skip the creation command. Select
the **ECEN360** kernel in JupyterLab. Keep the notebook's working directory at
the repository root so its relative paths resolve correctly.

`requirements.txt` includes the directly imported third-party packages:
NumPy, pandas, Matplotlib, missingno, and IPython. It also includes ipykernel
and JupyterLab to register the environment and run the notebook. Python's
standard-library modules and this repository's local modules do not need
separate pip entries. Package versions are not pinned.

## Prepare the raw data

`Datasets/` is git-ignored and is not populated by cloning the repository.
Create its four quarter directories and extract each archive from
`06_FDA_AEMS_Main/` into the matching directory:

| Archive | Extract into | DELETE file expected by the pipeline |
|---|---|---|
| `faers_ascii_2024q3.zip` | `Datasets/Q3/` | `Datasets/Q3/Deleted/DELETE24Q3.txt` |
| `faers_ascii_2024q4.zip` | `Datasets/Q4/` | `Datasets/Q4/Deleted/DELETE24Q4.txt` |
| `faers_ascii_2025q1.zip` | `Datasets/Q1/` | `Datasets/Q1/Deleted/DELETE25Q1.txt` |
| `faers_ascii_2025q2.zip` | `Datasets/Q2/` | `Datasets/Q2/Deleted/DELETE25Q2.txt` |

Ensure the extracted `ASCII/` and `Deleted/` directories sit directly inside
each quarter directory, without an extra archive-name directory. For example,
the first DEMO file belongs at `Datasets/Q3/ASCII/DEMO24Q3.txt`. The chronological
order is **Q3, Q4, Q1, Q2**, spanning July 2024 through June 2025. Do not commit
the extracted data or normalized caches.

## Run the notebook

Use [setup.ipynb](setup.ipynb) as the entrypoint. On the first run, set
`normalize_now = True` in the normalization cell and execute the notebook
<<<<<<< Updated upstream
from top to bottom. The checked-in value is `False` after this cache migration;
it requires compatible metadata and all seven normalized CSVs. After rebuilding,
set it to `False` to load those caches and optionally skip raw stacking. The extracted
DELETE files are still required for report assessment and cleaning.

Normalized caches require `normalization_manifest.json` with the current
normalization fingerprint and requested table names. Restart the ECEN360 kernel
before migrating rules so imports use the updated normalization and cache modules.
Missing, malformed, or outdated metadata stops loading before CSV data is read. Preserve legacy
caches under `Datasets/` for source review and rebuild from the raw extracts;
reapplying rules cannot restore previously cleared values. `NI` is Nicaragua
and remains observed in both country columns; literal `NA` is also preserved.
Cache saves invalidate old metadata before writing and publish a new manifest
atomically only after every table succeeds. Callers must supply frames already
normalized with current rules. Sentinel changes update the fingerprint
automatically; algorithm changes must increment `NORMALIZATION_ALGORITHM_VERSION`
in `normalized_datasets.py`. Cache API signatures remain unchanged.


The stage summaries below follow execution order. Section numbers refer to
the project guide, so section 3.3 integration runs after section 3.5 cleaning.
The notebook implements the workflow through export; its saved export cell
records a completed execution. Modeling, database construction, and
the unfinished report-template sections are outside this notebook's workflow.

## Drug distribution: report question 4.1.2

After integration, generate the analysis, report tables, and figures with:

```python
from drug_distribution import analyze_drug_distribution, save_drug_distribution

results = analyze_drug_distribution(
    integrated_tables["DRUG_THER_INDI"], integrated_tables["REPORT_ANALYSIS"]
)
artifacts = save_drug_distribution(results, top_n=20)
```

To reuse existing exports without rerunning preparation:

```python
from import_views import load_view_tables
from drug_distribution import analyze_drug_distribution, save_drug_distribution

views = load_view_tables(table_names=("DRUG_THER_INDI", "REPORT_ANALYSIS"))
results = analyze_drug_distribution(
    views["DRUG_THER_INDI"], views["REPORT_ANALYSIS"], checkpoints=(10, 20, 50)
)
artifacts = save_drug_distribution(results)
```

The drug input needs `primaryid`, `drug_seq`, `drugname`, `prod_ai`, and
`role_cod`. The report input can also be cleaned DEMO or DEMO_OUTC and must
contain unique, nonmissing string `primaryid` values covering every drug row.
Inputs are unchanged. Analysis returns `summary`, `ingredient_frequency`,
`report_coverage`, `coverage_checkpoints`, and `drug_roles` DataFrames.

Combinations split on backslashes only; forward slashes remain part of names.
Individual ingredients are uppercased and trimmed. Reordered combinations
match after splitting, and an ingredient counts once per report even when
several drug records mention it. Complete ingredient-string cardinality still
distinguishes different orderings. No synonyms, salts, or missing ingredients
are inferred. Literal `NA` strings are preserved.

Rankings use distinct report counts with alphabetical ties. Coverage counts
the union of reports containing at least one of the top-ranked ingredients.
Report percentages use all retained reports, including reports without usable
ingredients. Role counts use distinct `(primaryid, drug_seq, role_cod)`
assignments before ingredient splitting, with assignment totals as their
percentage denominator. PS, SS, C, I, and DN (Drug Not Administered) are
recognized; missing and unexpected codes remain visible. All roles enter the
ingredient rankings. These are mentions, not proof of administration or causation.

The default saver returns paths to 16 artifacts:

- Five analysis CSVs under `exports/eda/drug_distribution/`.
- Three PNGs under `Images/`, named `drug_distribution_top_ingredients.png`,
  `drug_distribution_report_coverage.png`, and `drug_distribution_drug_roles.png`.
- Four presentation tables, each as CSV and LaTeX, under
  `exports/eda/drug_distribution/report_tables/`:

| Table | Report question |
|---|---|
| `drug_diversity` | How many unique drugs and ingredients appear? |
| `top_ingredients` | Which ingredients appear in the most distinct reports? |
| `report_concentration` | What share of reports mention a top-10, top-20, or top-50 ingredient? |
| `drug_roles` | How are distinct drug-role assignments distributed? |

Presentation CSVs retain numeric counts and percentages. LaTeX fragments have
captions, stable labels, denominator notes, escaped names, and wrapped ingredient
columns. Counts use thousands separators; percentages use two decimals, with
tiny positive values shown as `<0.01%` and unavailable values as `--`.
No additional Python packages are needed. A TeX installation is required to
compile the report; the fragments use `booktabs`, included by `ecen360report.sty`.
From the report directory, include a generated table with:

```latex
\input{../exports/eda/drug_distribution/report_tables/top_ingredients.tex}
```

Other fragments use the corresponding table names. The top-ingredient table's
label is `tab:drug-distribution:top-ingredients`. No document preamble is generated.
Artifacts are git-ignored and must be generated or shared separately.

Use `include_report_tables=False` in `save_drug_distribution` for the original
eight artifacts only. Matching filenames are overwritten; existing presentation
files are left in place when this option is disabled. Returned presentation
paths use keys such as `report_tables/drug_roles.tex` to distinguish them from
analysis outputs. For tables alone, use `build_report_tables(results, top_n=20)`
and `save_report_tables(tables)` from `drug_distribution_report`. For plots alone,
use `plot_drug_distribution(results)` and close returned figures after use.
The coverage plot uses a logarithmic x-axis above one ingredient, retaining zero.
Empty inputs retain table schemas and produce labeled empty plots.

## Notebook stages
=======
from top to bottom. The checked-in value is `False`, which requires all
seven normalized CSVs to exist already. On later runs, leave it `False`
to load those caches and optionally skip the raw stacking cell. The extracted
DELETE files are still required for report assessment and cleaning. The
notebook is the source for the `Images/` figures and inline review; its saved
export cell does not record a completed execution.

## Generate the cleaned views and analysis tables

[`run_pipeline.py`](run_pipeline.py) is a headless driver that reproduces the
same data-preparation stages as `setup.ipynb` and writes the same artifacts.
Run it from the repository root so its flat module imports resolve as in the
notebook:
>>>>>>> Stashed changes

```powershell
python run_pipeline.py              # load cached normalized CSVs (default)
python run_pipeline.py --normalize  # restack raw quarters and rewrite caches
```

Prepare the raw data first (see above). The default run loads the seven
normalized CSVs under `Datasets/normalized/` and therefore requires that cache
plus the extracted DELETE files; `--normalize` restacks the raw quarters and
rewrites the cache before continuing. The driver groups the flat modules under
report-section banners (Data Source, 3.4.1 Missing Values, 3.4.2 Report
Versions, 3.4.3 Invalid Values, 3.4.4 Drug Names, 3.4.6 Join Coverage, 3.5 Data
Cleaning, Date Parsing, 3.3 Data Integration, Export), mirroring the notebook's
execution order. It does not render figures or inline tables.

<<<<<<< Updated upstream
### 2. Normalize unknown values and manage caches

`normalize_unknowns.normalize()` converts recognized global blanks and
column-specific unknown codes to `pd.NA`, strips surrounding whitespace, and
keeps every column as nullable strings. Matching unknown codes is insensitive
to case, while observed text retains its original case. The output dictionary,
`unknowns_normalized`, preserves the input rows, columns, and identifiers;
normalization does not remove duplicates or add missing-value indicator
columns. With `normalize_now = True`, the notebook normalizes the stacked
frames and saves one CSV per table under `Datasets/normalized/`. With `False`,
it reloads those cached files using `normalized_datasets.load_normalized_tables()`.
Cache loading preserves leading zeros and literal `NA`, treating empty fields
as missing. These normalized frames remain the reference for the initial
quality assessments, even after separate cleaned and analysis copies are
created later in the notebook.

### 3. Profile columns for the data dictionary

`profile_missingness.profile_missingness()` summarizes each column in the
normalized tables. Every profile records the table name, column name, pandas
data type, non-null count, missing count, and percentage missing. Profiling
after normalization ensures that recognized unknown codes contribute to
missingness instead of appearing as ordinary observations. The companion
`write_profiles_to_csv()` function writes one `<TABLE>_missingness.csv` file
per table under `missingness_profiles/`, replacing earlier profiles when the
stage is rerun. These files provide the quantitative basis for the report's
data dictionary and its missing-value descriptions. The stage only describes
the existing normalized frames; it does not infer numeric measurement types,
convert date strings, or clean records.

### 4. Plot overall missingness — 3.4.1 Missing Values

The notebook uses missingno and Matplotlib to visualize completeness for each
normalized table. It creates a bar chart for every table, labels the chart
with its table name and row total, and saves the resulting PNG as
`Images/<TABLE>_missing_values.png`. Each bar represents the proportion of
nonmissing observations in a column; shorter bars therefore indicate greater
missingness. Because this stage uses `unknowns_normalized`, recognized unknown
codes have already become missing values, while duplicate report copies and
older report versions are still included. The figures describe the data
before report or field cleaning, rather than completeness in the final merged
views. 

### 5. Compare missingness by reporter occupation

The reporter-occupation analysis checks whether demographic completeness varies
between report groups. It measures missing age, weight, event date, and sex
within each observed DEMO occupation code, with missing occupation represented
as its own group. Percentages use each occupation group's row count as the
denominator, and the heatmap displays both group sizes and annotated missing
percentages. All normalized DEMO rows remain included, including duplicate
copies and different versions of a case. The notebook saves the plot to
`Images/DEMO_missingness_by_reporter_occupation.png` and exports the group sizes,
missing counts, and percentages to
`missingness_profiles/DEMO_missingness_by_reporter_occupation.csv`. Temporary
labels and missingness masks leave DEMO unchanged. The results describe
associations between reporter occupation and completeness; they do not establish
why a field is missing or whether the missingness mechanism is random.

### 6. Assess duplicates and report versions — 3.4.2

`data_utils.assess_report_versions()` evaluates report identity before any
rows are removed. It counts repeated `primaryid` groups, distinct repeated
identifiers, extra occurrences, and conflicts between complete rows. It also
checks the relationship between `caseid`, `caseversion`, and `primaryid` so
identical report copies can be distinguished from revisions of the same
case. The notebook displays an example duplicate group when one exists and
summarizes initial versus follow-up report status. All four quarterly DELETE
lists are read to assess matches against `caseid`, allowing every version of
a listed case to be identified. Results are written to
`cleaning_audit/assessment.csv`. This is an assessment stage only: normalized
DEMO retains its original rows, and exclusion of FDA-deleted cases, identical
copies, and older versions occurs later during cleaning.

### 7. Assess invalid fields and date uncertainty — 3.4.3

`prepare_date_metadata()` builds separate earliest and latest possible dates
and precision classifications without changing normalized source strings.
`validate_values.assess_invalid_values()` then checks all normalized rows
against release-aware code domains, numeric requirements, and date rules.
Valid partial dates remain usable as uncertainty ranges; overlapping ranges
make ordering indeterminate instead of proving a chronology error. Definite
invalid fields are distinguished from review-only findings, including ages
above 120 years, dates before 1900, and dates after the fixed 2025-06-30
cutoff. Future expiration dates are allowed. Legacy scientific-notation NDA
identifiers and possibly shortened dates are retained for source review.
The notebook writes `date_assessment.csv`, `invalid_value_rules.csv`,
`invalid_value_assessment.csv`, and `invalid_value_findings.csv` under
`cleaning_audit/`. Rule counts and positional findings preserve the evidence
needed for later cleaning; this assessment does not clear fields or remove
records.

### 8. Assess drug-name standardization — 3.4.4

The drug-name stage measures how free-text naming affects the number of
distinct reported drugs. `count_unique_names()` compares reported `drugname`
values with `prod_ai` ingredient strings and counts individual ingredients
by splitting combination products on backslashes. Forward slashes are
preserved because they may belong to ingredient or strain names.
`build_standardization_audit()` measures cumulative reductions from uppercasing,
whitespace cleanup, punctuation trimming, and optional salt-suffix removal.
Salt stripping is reported as an optional comparison because it can merge
distinct formulations. The notebook saves the audit to
`cleaning_audit/drug_standardization.csv` and the comparison chart to
`Images/drug_name_standardization.png`. This is an assessment of candidate
transformations on normalized DRUG data. It does not overwrite drug names,
resolve brand names to a definitive ingredient vocabulary, or replace the
original DRUG table used by subsequent cleaning and integration.

### 9. Assess join coverage — 3.4.5

`integrate_tables.assess_join_coverage()` measures how completely the normalized
tables link before cleaning. Report-level relationships use `primaryid`;
THER and INDI additionally link to DRUG through the report identifier and
their respective drug-sequence columns. Coverage divides matched distinct
complete parent keys by all distinct complete parent keys, so repeated DEMO
copies do not inflate the denominator. The assessment records missing keys,
orphan keys, conflicting case identifiers, and repeated DRUG keys, including
examples for inspection. Repeated drug sequences are documented rather than
discarded because they can carry different doses or lot numbers. Initial
results are saved to `cleaning_audit/join_coverage.csv` with the
`all_normalized` stage label. Integration later adds surviving-report coverage
to the same file, allowing pre-cleaning relationships to be distinguished
from those used in the final analysis views.

### 10. Clean reports and invalid fields — 3.5 Before merges

`clean_report_versions()` first removes extra identical DEMO copies, excludes
every version of FDA-deleted cases, and retains the highest numeric
`caseversion` for each remaining case. Conflicting report keys, missing
identifiers, or invalid versions stop cleaning for inspection. Detail tables
are filtered to surviving `primaryid` values without collapsing their valid
multiple records. The notebook then rebuilds date metadata and reassesses
these surviving frames before calling `clean_invalid_values()`, ensuring
positional findings refer to the correct rows. Only definite invalid non-key
fields become `pd.NA`; review-only observations, valid partial dates, and
protected identifiers remain. An invalid latest-version field never causes
an older report to be substituted. Outputs are `cleaned_tables`,
`allowed_primaryids`, and `cleaning_audit/cleaning_log.csv`. Assessment files
distinguish all normalized rows from surviving reports, while the combined
log records row removals separately from cleared cells and preserves each
decision's reason and source.

### 11. Parse dates for analysis

`normalize_unknowns.normalize_dates()` creates `analysis_tables` from the
report-cleaned and field-cleaned frames. Only the configured DEMO, DRUG,
and THER date columns are converted. Complete `YYYYMMDD` values, including
integer-like strings with a trailing `.0`, become timezone-naive
`datetime64[us]` values. Valid year-only and year-month observations become
`NaT` in this analysis copy because no month or day is imputed. Their
original strings remain available in `cleaned_tables` and normalized caches.
Rows, other columns, indices, and report membership are preserved. The
notebook writes conversion totals to `cleaning_audit/date_parsing.csv`, while
the earlier date assessments retain calendar and precision findings before
field clearing. Consequently, a missing analysis date may represent an
absent value, a cleared invalid value, or retained partial information.
Subsequent joins use `analysis_tables`; precision-sensitive inspection should
also consult the cleaned source strings and findings.

### 12. Integrate analysis views — 3.3 Data Integration

`integrate_tables()` aggregates detail records before cardinality-validated
left joins. `DEMO_OUTC` keeps one row per report with outcome counts, sorted
distinct-code tuples, and nullable indicators, supporting demographic and
outcome exploration. `DRUG_THER_INDI` preserves every source DRUG row while
adding therapy counts and indication counts and tuples using
`(primaryid, drug_seq)`; it supports drug-record and indication inspection.
Repeated drug keys receive a run-local `drug_row_id`. `REPORT_ANALYSIS`
adds report-level drug, reaction, therapy, indication, and source summaries,
supporting report-level EDA and later feature preparation. Its counts come
directly from source tables to avoid repeating attached counts under repeated
DRUG keys. REAC and RPSR pass through unchanged. Missing outcome codes do
not imply non-serious reports. Join dimensions and surviving coverage are
saved in `cleaning_audit/integration_joins.csv` and `join_coverage.csv`.
Outcome-derived and reaction-derived columns require target-leakage checks
before planned classification or reaction-count regression.

### 13. Check conservation after merges — 3.5 After merges

The first post-integration checks assert that DEMO_OUTC and REPORT_ANALYSIS
have unique `primaryid` values and exactly the same number of rows as the
cleaned DEMO analysis table. They also confirm that DRUG_THER_INDI retains
every source DRUG row and has unique `drug_row_id` values. Finally, the
notebook verifies that every recorded join preserved its left-side row
count. These assertions address the main risks of integrating one-to-many
tables: accidental row multiplication and loss of unmatched reports. No
additional cleaning, deduplication, or record removal happens in this
section. Missing detail records remain represented by the earlier coverage
audit and the integrated count and collection fields. Passing these checks
establishes the intended row counts and key uniqueness, but does not replace
the broader reconciliation of values, columns, and aggregates performed in
the next stage.

### 14. Derive explicit dose quantities — analysis view only

`derive_doses()` parses distinct `dose_vbm` descriptions after integration and
returns an enriched DRUG_THER_INDI view, grouped coverage, and review findings.
Only a complete positive decimal amount and an explicit supported unit are
accepted, optionally followed by a recognized frequency after a comma.
Descriptions of strengths, concentrations, ranges, or multiple doses remain
unresolved. Explicit schedules imply a per-administration interpretation;
otherwise dose basis stays unspecified. Unknown-frequency text does not
establish a basis, and frequency is never multiplied into a reported amount.

The normalized and cleaned DRUG tables retain all 20 original columns and
values. DRUG_THER_INDI expands from 25 to 30 columns by appending five nullable
strings: `dose_amt_from_vbm`, `dose_unit_from_vbm`, `dose_basis_from_vbm`,
`dose_parse_status`, and `dose_parse_rule`. Original dose fields are never
filled or replaced. `DF` is a count of dosage forms, separate from mass or
volume; it does not establish tablet/capsule type or strength. Equivalent
units can agree numerically, while source time basis may still be unknown.
Partial structured pairs and disagreements receive review findings, with
both original and extracted quantities retained. Statuses distinguish absent
or unsupported text, missing/partial structured pairs, agreement, and review.

The notebook writes `dose_derivation_summary.csv`,
`dose_derivation_findings.csv`, and `dose_derivation_rules.csv` under
`cleaning_audit/`. Coverage distinguishes physical quantities from dosage-form
counts and does not claim a decrease in source-field missingness.
`validate_dose_derivation()` confirms row/index preservation, identical
pre-existing columns and values, and coherent derivation fields. Its checks
are included in final validation. Derivation can be rerun without duplicating
columns; run-local `drug_row_id` identifies repeated drug keys. Export and
re-import preserve the added fields as nullable strings.

### 15. Reconcile integrated views — Final Validation

`validate_integration()` independently compares the integrated views with
their cleaned source `analysis_tables`. It checks that original DEMO and
DRUG column headers survive, added columns belong to the defined derived
schema, and merge-suffix collisions have not appeared. Report and drug row
counts, report identifier sets, and the `drug_row_id` bijection are verified.
REAC and RPSR must remain unchanged. Report-level source-row counts must
sum to their corresponding source-table totals, and distinct-value summaries
are recomputed from the source records for comparison. Preserved-column null
counts are checked, and the supplied join audit must show unchanged
left-side row counts throughout. Results are written to
`cleaning_audit/integration_validation.csv`; `assert_integration_valid()` raises
if any check fails. This stage produces reviewable evidence of reconciliation
without modifying the source tables or integrated views and must pass before
the final export cell is run.

### 16. Export validated tables — implemented final stage

`export_tables()` writes the five integrated views to `exports/views/` and
the seven cleaned source tables to `exports/cleaned/`. Separate directories
prevent shared names such as REAC and RPSR from colliding. In-memory tuple
collections become semicolon-separated strings, parsed datetime columns use
ISO dates, and missing values become empty CSV fields. Cleaned source tables
retain their original partial-date strings. Each CSV is written through a
temporary file and compressed into its own `.csv.zip` archive using Python's
standard-library `zipfile` module. The function returns a mapping of artifact
labels to output paths without modifying its inputs. ISO dates retain four-digit
years, including early dates such as `0001-01-01`, so they survive view re-import.
The exported directory
is git-ignored; share its archives separately when reusing processed data.
The saved notebook records execution of this final cell. Exports are local,
git-ignored artifacts; rerun the export or obtain the archives when working
from a fresh checkout.

If atomic replacement is denied, the error identifies the destination and
completed temporary file. Close consumers holding the destination open and
check write access before retrying. Existing destinations are retained when
replacement fails. An interrupted export may leave outputs from different
runs; use them only after the entire export completes and CSV/ZIP readback
passes. The enriched DRUG_THER_INDI view has 30 columns; cleaned DRUG retains
its 20 original columns. Never remove a destination to work around a lock.

=======
The run writes the per-table missingness profiles under `missingness_profiles/`,
the assessment and cleaning audits under `cleaning_audit/`, and the processed
tables under `exports/`: the seven cleaned source tables in `exports/cleaned/`
and the five integrated views in `exports/views/`, including `DRUG_THER_INDI`
(with derived dose fields) and the report-level `REPORT_ANALYSIS` analysis
table. Final integration validation must pass before the export stage runs. To
reuse these outputs without rerunning the pipeline, see
[Reload processed data](#reload-processed-data).
>>>>>>> Stashed changes

## Reload processed data

Open [import_demo.ipynb](import_demo.ipynb) with the **ECEN360** kernel to reuse
exports without rerunning the preparation pipeline:

```powershell
python -m jupyterlab import_demo.ipynb
```

The notebook explains `unzip_exports.extract_zips()`,
`import_cleaned.load_cleaned_tables()`, and `import_views.load_view_tables()`.
It covers extraction, custom export paths, loading selected tables, preserved
identifiers and partial dates, reconstructed tuples and datetimes, and explicit
numeric and Boolean conversions. Its examples load only cleaned DEMO and the
REPORT_ANALYSIS view to limit memory use; all-table loading is also documented.
Complete the export stage first or supply existing exported archives. The
import workflow needs the exports, not the raw quarterly extracts. Start from
the repository root so the local modules and relative paths resolve correctly.

## Verification

With the conda environment activated, run the existing synthetic-data tests:

```powershell
python -m unittest discover -s tests -t .
```

All test modules live in the `tests/` package. Run discovery from the
repository root; `-t .` keeps the project modules importable. To run an
individual module, use its package name, for example
`python -m unittest tests.test_import_views`. The tests use temporary or
fabricated data and do not require the raw quarterly extracts. End-to-end
verification requires preparing the raw data and running either
`python run_pipeline.py` or `setup.ipynb` in execution order through validation
and export.
