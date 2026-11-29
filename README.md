# FDA AEMS Data Quality and Integration

## Researcher 3 analysis and report

The [Researcher 3 workflow](researcher3/README.md) covers statistical outlier
detection, outcome by drug role, reaction counts by demographics, and the
polypharmacy research question. It consumes the validated exports produced by
the preparation workflow below. See the [report source](ECEN360_FPA_AEMS_Report/report.tex),
[compiled PDF](ECEN360_FPA_AEMS_Report/report.pdf), and
[comparison with the earlier analysis](researcher3/Comparison.md).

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

`requirements.txt` includes NumPy, pandas, Matplotlib, missingno, IPython,
scikit-learn, and threadpoolctl. It also includes ipykernel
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


## Run the pipeline driver

[`run_pipeline.py`](run_pipeline.py) is the non-interactive driver for the
notebook workflow.

After setting up the environment and extracting the raw data as described
above, run from the repository root. On the first run, or when normalization
rules change, rebuild the normalized caches:

```powershell
conda activate ECEN360
python run_pipeline.py --normalize
```

For subsequent runs, reuse the normalized caches:

```powershell
python run_pipeline.py
```

The default command requires all seven normalized CSVs and a compatible
`normalization_manifest.json` in `Datasets/normalized/`. If the caches or
metadata are missing or outdated, rerun with `--normalize`. Both modes require
the quarterly DELETE files for report assessment and cleaning; `--normalize`
also requires the raw ASCII tables.

The driver follows the notebook's stages through validation and export,
printing progress under report-section banners. It regenerates CSV profiles
in `missingness_profiles/`, audits in `cleaning_audit/`, and cleaned-table and
integrated-view exports in `exports/cleaned/` and `exports/views/`. It omits
the notebook's plots and interactive displays; run `setup.ipynb` to generate
the figures.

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

## Reproduce the DEMO_OUTC clustering comparison

Activate the ECEN360 environment and run `python cluster_demo_outc.py` from
the repository root. The script reads the cleaned DEMO_OUTC view, tunes on
2025 Q1 reports, and compares the locked models on 2025 Q2 reports. It writes
the validation grid, held-out scores, stability checks, and cluster profiles
to `exports/clustering/` and updates the Clustering profile figure in the
report. Use `--view`, `--output-dir`, and `--figure-dir` for alternate paths.

## Verification

### Build and query the SQLite database

After exporting both groups of CSVs, run these commands from the repository root.

```powershell
python build_database.py
python build_database.py --verify-only
python -m sqlite3 exports/aems.sqlite "SELECT COUNT(*) FROM DEMO;"
```

The build reads the loose CSVs in `exports/cleaned/` and `exports/views/`.
If you have only the ZIP archives, first run
`python -c "from unzip_exports import extract_zips; extract_zips()"`.
Use `--exports-dir` and `--output` to select other locations. Each successful
build replaces the local database after checking all 12 exports cell by cell.
The default database is git-ignored. CSV columns are stored as text except
for the integer `drug_row_id`. Empty fields become SQL `NULL`.
Section 3.7 of the [report](ECEN360_FPA_AEMS_Report/report.tex) describes the
table relationships and includes queries and their results.

### Run the tests

With the conda environment activated, run the existing synthetic-data tests:

```powershell
python -m unittest discover -s tests -t .
```

All test modules live in the `tests/` package. Run discovery from the
repository root; `-t .` keeps the project modules importable. To run an
individual module, use its package name, for example
`python -m unittest tests.test_import_views`. The tests use temporary or
fabricated data and do not require the raw quarterly extracts. End-to-end
verification requires preparing the raw data and running `setup.ipynb` in
execution order through validation and export.
