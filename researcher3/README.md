# Researcher 3: Sina Saberi

Completed midterm assignments (14 TM): statistical outlier detection (5),
outcome by drug role (2), reaction count by demographics (2), and the
polypharmacy research question (5).

- [Integrated report source](../ECEN360_FPA_AEMS_Report/report.tex)
- [Compiled report](../ECEN360_FPA_AEMS_Report/report.pdf)
- [Findings and figures](Findings.md)
- [Comparison with the earlier analysis](Comparison.md)

## Run from the repository root

First follow the [project README](../README.md) to set up `ECEN360`, extract all
four quarters into the documented `Datasets/` directories, and execute
`setup.ipynb` through validation and export. Use `normalize_now=True` to rebuild
the normalized caches on the first run. Subsequent runs can reuse compatible
caches with `False`. The notebook includes the tested heatmap fix
`reporter_missing_pct.to_numpy(dtype=float)`; it changes plotting input type,
not data preparation or statistical rules.

Then run:

```powershell
conda activate ECEN360
python -m pip install -r requirements.txt -r researcher3/requirements.txt
python researcher3/researcher3_analysis.py --repo . --output researcher3/results
python researcher3/audit_extremes.py --repo . --output researcher3/results
```

`researcher3_analysis.py` loads `REPORT_ANALYSIS` and cleaned `DRUG` using the
repository's import helpers. Report counts, age, reaction counts and the outcome
target come from those official exports. Extra role-presence and DN-exclusion
features are derived from cleaned DRUG. The script regenerates all tables,
five PNG figures, model estimates, row-level flags and a local derived cache.

To update the report figures after rerunning:

```powershell
Copy-Item researcher3/results/*.png ECEN360_FPA_AEMS_Report/figs/researcher3/
```

Compile `ECEN360_FPA_AEMS_Report/report.tex` using the team's LaTeX/Overleaf
workflow. The committed PDF was compiled with Tectonic 0.17.0; the supplied
style and existing team figures were preserved. Other team placeholders remain.
If results change, revise the four report sections before regenerating the PDF.

Raw archives already belong to the repository. Do not add extracted data,
normalized caches, full exports, derived caches or row-level outlier flags.
Only compact summary results are committed here. `environment.yml` records the
tested environment; `results/provenance.json` and input/export hashes identify
the analyzed data.

## Verification

```powershell
python -m unittest discover -s tests -t .
python -m unittest discover -s researcher3 -p test_researcher3.py
```

The verified run passed 142 upstream tests, five analysis tests and all 66
integration checks. All 17 setup code cells ran in order through all 12 exports.
The initial run rebuilt all seven normalization caches, then encountered the
heatmap type error; the completed restart used the documented cache-reuse mode
and the plotting fix. The unmodified `import_demo.ipynb` also executed successfully.

The full comparison found no differences in 23 analysis fields across 1,468,250
reports, all 13 numerical result tables, or the row-level outlier flags.
Individual OUTC indicators now preserve missingness instead of storing False
for unavailable outcomes; the primary target and numerical conclusions are
unchanged. See `comparison/` and `workflow_verification.json`.

The outcome is recorded death or hospitalization among labeled submitted reports,
not clinical risk or all serious outcomes. Drug counts are distinct sequence
entries, not verified concurrent medicines. Associations do not establish
causation. Codex assistance is disclosed in the report; no student review is
claimed by the automated checks.
