"""Headless data-preparation pipeline mirroring setup.ipynb, grouped by report section.

Run from the repository root so the flat module imports resolve exactly as in
the notebook: ``python run_pipeline.py``. This driver reproduces the data
pipeline stages and writes the same audit, profile, normalized-cache, and
export artifacts. It does not render the notebook's figures or table displays;
setup.ipynb remains the source for Images/ plots and inline review.

The ``--normalize`` flag restacks the raw quarters and rewrites the normalized
caches; the default (``--no-normalize``) loads the cached normalized CSVs, matching
the checked-in ``normalize_now = False`` notebook behavior.

Each banner names the report section the stage supports:
  Data Source           -> stack_datasets
  3.4.1 Missing Values  -> normalize_unknowns, normalized_datasets, profile_missingness
  3.4.2 Report Versions -> data_utils.assess_report_versions
  3.4.3 Invalid Values  -> normalize_unknowns.prepare_date_metadata, validate_values
  3.4.4 Drug Names      -> drug_standardization
  3.4.6 Join Coverage   -> integrate_tables.assess_join_coverage
  3.5 Data Cleaning     -> data_utils.clean_report_versions, validate_values.clean_invalid_values
  Date Parsing          -> normalize_unknowns.normalize_dates
  3.3 Data Integration  -> integrate_tables.integrate_tables, derive_doses, validate_integration
  Export                -> export_tables.export_tables
"""

import argparse
from pathlib import Path

import pandas as pd

import stack_datasets
from stack_datasets import TABLE_TYPES
from normalize_unknowns import (
    normalize,
    prepare_date_metadata,
    normalize_dates,
)
from normalized_datasets import load_normalized_tables, save_normalized_tables
from profile_missingness import profile_missingness, write_profiles_to_csv
from data_utils import assess_report_versions, clean_report_versions
from validate_values import (
    SNAPSHOT_DATE,
    assess_invalid_values,
    clean_invalid_values,
    validation_rule_catalog,
)
from drug_standardization import build_standardization_audit, write_audit_to_csv
from integrate_tables import assess_join_coverage, integrate_tables
from derive_doses import derive_doses, dose_rule_catalog, validate_dose_derivation
from validate_integration import assert_integration_valid, validate_integration
from export_tables import export_tables

AUDIT_DIR = Path("cleaning_audit")

REPORT_DECISIONS = {
    "identical_duplicates": (
        "Keep one identical DEMO copy",
        "Identical duplicate copies contain no additional report information.",
    ),
    "fda_deletions": (
        "Exclude every version of FDA-deleted cases",
        "The four FDA DELETE lists identify withdrawn cases.",
    ),
    "latest_caseversion": (
        "Retain the highest available numeric caseversion",
        "The latest version carries the most current available case information.",
    ),
    "allowed_primaryids": (
        "Retain detail rows belonging to surviving reports",
        "Keep report membership consistent while preserving legitimate detail multiplicity.",
    ),
}


def _stack_or_load(normalize_now: bool) -> dict[str, pd.DataFrame]:
    """Stack and normalize the raw quarters, or load cached normalized tables."""
    if normalize_now:
        uncleaned = stack_datasets.main()
        tables = {table: normalize(df) for table, df in uncleaned.items()}
        save_normalized_tables(tables)
        return tables
    return load_normalized_tables(TABLE_TYPES)


def _report_cleaning_log(report_cleaning_log: pd.DataFrame) -> pd.DataFrame:
    """Annotate the report-cleaning steps with decisions, reasons, and sources."""
    log = report_cleaning_log.copy()
    log["Rule"] = "report." + log["Step"]
    log["Decision"] = log["Step"].map(lambda step: REPORT_DECISIONS[step][0])
    log["Reason"] = log["Step"].map(lambda step: REPORT_DECISIONS[step][1])
    log["Source"] = "Bundled FDA ASC_NTS/Readme and quarterly DELETE lists"
    log["Cells Cleared"] = 0
    log["Rows Flagged"] = log["Removed"].where(log["Metric"].eq("Rows"), 0)
    return log


def main(normalize_now: bool = False) -> dict[str, Path]:
    """Run every data-preparation stage in notebook order and return export paths."""
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    # === Data Source: stack raw quarters (or load normalized caches) ===
    print("[*] Preparing normalized tables...")
    unknowns_normalized = _stack_or_load(normalize_now)

    # === 3.4.1 Missing Values: profile normalized missingness ===
    print("[*] Profiling missingness...")
    missingness_profiles = profile_missingness(unknowns_normalized)
    write_profiles_to_csv(missingness_profiles)

    # === 3.4.2 Duplicates and Report Versions: assess without removing rows ===
    print("[*] Assessing report versions...")
    report_version_assessment = assess_report_versions(unknowns_normalized["DEMO"])
    report_version_assessment.to_csv(AUDIT_DIR / "assessment.csv", index=False)

    # === 3.4.3 Invalid Values: pre-cleaning assessment of all normalized rows ===
    print("[*] Assessing invalid values (all normalized rows)...")
    snapshot_date = SNAPSHOT_DATE
    assessment_date_metadata, date_assessment = prepare_date_metadata(unknowns_normalized)
    invalid_value_assessment, invalid_value_findings = assess_invalid_values(
        unknowns_normalized, assessment_date_metadata, snapshot_date=snapshot_date
    )
    validation_rule_catalog(snapshot_date).to_csv(
        AUDIT_DIR / "invalid_value_rules.csv", index=False
    )
    date_assessment.to_csv(AUDIT_DIR / "date_assessment.csv", index=False)

    # === 3.4.4 Drug Name Standardization: cardinality audit on temporary copies ===
    print("[*] Auditing drug-name standardization...")
    write_audit_to_csv(build_standardization_audit(unknowns_normalized["DRUG"]))

    # === 3.4.6 Join Coverage: coverage across all normalized reports ===
    print("[*] Measuring join coverage (all normalized)...")
    join_coverage_normalized = assess_join_coverage(unknowns_normalized, "all_normalized")

    # === 3.5 Data Cleaning: resolve report versions, then clear invalid fields ===
    print("[*] Cleaning report versions and invalid fields...")
    id_cleaned_tables, _allowed_primaryids, report_cleaning_log = clean_report_versions(
        unknowns_normalized
    )
    surviving_date_metadata, surviving_date_audit = prepare_date_metadata(id_cleaned_tables)
    surviving_value_assessment, surviving_value_findings = assess_invalid_values(
        id_cleaned_tables, surviving_date_metadata, snapshot_date=snapshot_date
    )
    cleaned_tables, value_cleaning_log = clean_invalid_values(
        id_cleaned_tables, surviving_value_findings
    )

    cleaning_log = pd.concat(
        [_report_cleaning_log(report_cleaning_log), value_cleaning_log],
        ignore_index=True,
    )
    cleaning_log.to_csv(AUDIT_DIR / "cleaning_log.csv", index=False)
    pd.concat([
        invalid_value_assessment.assign(Stage="all_normalized"),
        surviving_value_assessment.assign(Stage="surviving_reports_before_value_cleaning"),
    ], ignore_index=True).to_csv(AUDIT_DIR / "invalid_value_assessment.csv", index=False)
    pd.concat([
        invalid_value_findings.assign(Stage="all_normalized"),
        surviving_value_findings.assign(Stage="surviving_reports_before_value_cleaning"),
    ], ignore_index=True).to_csv(AUDIT_DIR / "invalid_value_findings.csv", index=False)
    surviving_date_audit.to_csv(AUDIT_DIR / "date_assessment_surviving.csv", index=False)

    # === Date Parsing: build analysis tables with complete dates as datetime ===
    print("[*] Parsing complete dates into analysis tables...")
    analysis_tables = {}
    date_parse_audits = []
    for table, df in cleaned_tables.items():
        analysis_tables[table], table_date_audit = normalize_dates(df, table)
        if not table_date_audit.empty:
            date_parse_audits.append(table_date_audit)
    pd.concat(date_parse_audits, ignore_index=True).to_csv(
        AUDIT_DIR / "date_parsing.csv", index=False
    )

    # === 3.3 Data Integration: build the derived views ===
    print("[*] Integrating tables...")
    integrated_tables, integration_joins, join_coverage_surviving = integrate_tables(
        analysis_tables
    )
    integration_joins.to_csv(AUDIT_DIR / "integration_joins.csv", index=False)
    pd.concat([join_coverage_normalized, join_coverage_surviving], ignore_index=True).to_csv(
        AUDIT_DIR / "join_coverage.csv", index=False
    )

    # === 3.3 Data Integration: derive structured doses on the drug view ===
    print("[*] Deriving structured doses...")
    before_dose_derivation = integrated_tables["DRUG_THER_INDI"]
    drug_view, dose_derivation_summary, dose_derivation_findings = derive_doses(
        before_dose_derivation
    )
    dose_derivation_validation = validate_dose_derivation(before_dose_derivation, drug_view)
    assert_integration_valid(dose_derivation_validation)
    integrated_tables["DRUG_THER_INDI"] = drug_view
    dose_derivation_summary.to_csv(AUDIT_DIR / "dose_derivation_summary.csv", index=False)
    dose_derivation_findings.to_csv(AUDIT_DIR / "dose_derivation_findings.csv", index=False)
    dose_rule_catalog().to_csv(AUDIT_DIR / "dose_derivation_rules.csv", index=False)

    # === 3.3 Data Integration: final validation (base checks plus dose derivation) ===
    print("[*] Validating integration...")
    integration_validation = pd.concat([
        validate_integration(analysis_tables, integrated_tables, integration_joins),
        dose_derivation_validation,
    ], ignore_index=True)
    integration_validation.to_csv(AUDIT_DIR / "integration_validation.csv", index=False)
    assert_integration_valid(integration_validation)
    print(f"    Final validation: {len(integration_validation)} checks, all passed.")

    # === Export: write cleaned and integrated CSVs ===
    print("[*] Exporting cleaned and integrated tables...")
    exported = export_tables(integrated_tables, cleaned_tables, output_dir=Path("exports"))
    for label, path in exported.items():
        print(f"    {label}: {path}")
    print("[*] Pipeline complete.")
    return exported


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--normalize", dest="normalize_now", action="store_true",
        help="Restack raw quarters and rewrite the normalized caches.",
    )
    group.add_argument(
        "--no-normalize", dest="normalize_now", action="store_false",
        help="Load cached normalized CSVs (default).",
    )
    parser.set_defaults(normalize_now=False)
    return parser.parse_args()


if __name__ == "__main__":
    main(_parse_args().normalize_now)
