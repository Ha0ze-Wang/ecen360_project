"""Summarize ingredient reporting frequency, report coverage, and drug roles."""

from numbers import Integral
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure


ROLE_LABELS = {
    "PS": "Primary suspect", "SS": "Secondary suspect",
    "C": "Concomitant", "I": "Interacting", "DN": "Drug Not Administered",
}
RESULT_NAMES = (
    "summary", "ingredient_frequency", "report_coverage",
    "coverage_checkpoints", "drug_roles",
)


def _positive_integer(value: int, name: str) -> None:
    """Require positive integer plot sizes and coverage checkpoints."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _validate_inputs(drug: pd.DataFrame, reports: pd.DataFrame) -> None:
    """Require complete string keys and a unique enclosing report population."""
    for name, frame, columns in (
        ("drug_view", drug, ["primaryid", "drug_seq", "role_cod", "drugname", "prod_ai"]),
        ("reports", reports, ["primaryid"]),
    ):
        missing = sorted(set(columns) - set(frame.columns))
        if missing:
            raise ValueError(f"{name}: missing required columns {missing}")
        keys = ["primaryid", "drug_seq"] if name == "drug_view" else ["primaryid"]
        for key in keys:
            valid = frame[key].map(lambda value: isinstance(value, str) and bool(value.strip()))
            if not valid.astype(bool).all():
                raise ValueError(f"{name}: {key} must contain nonmissing, nonblank string identifiers")
    if reports["primaryid"].duplicated().any():
        raise ValueError("reports: primaryid must be unique")
    if not drug["primaryid"].isin(reports["primaryid"]).all():
        raise ValueError("drug_view: primaryid contains reports outside the supplied population")


def _percent(counts: pd.Series, denominator: int) -> pd.Series:
    """Return percentages with missing values for an empty denominator."""
    values = counts.astype("Float64")
    return values * 100 / denominator if denominator else pd.Series(pd.NA, index=counts.index, dtype="Float64")


def _ingredient_reports(drug: pd.DataFrame) -> pd.DataFrame:
    """Build distinct report/ingredient pairs without losing report membership."""
    pairs = drug[["primaryid", "prod_ai"]].dropna(subset=["prod_ai"]).drop_duplicates().copy()
    pairs["ingredient"] = pairs["prod_ai"].astype("string").str.upper().str.split("\\", regex=False)
    pairs = pairs[["primaryid", "ingredient"]].explode("ingredient", ignore_index=True)
    pairs["ingredient"] = pairs["ingredient"].astype("string").str.strip()
    return pairs.loc[pairs["ingredient"].notna() & pairs["ingredient"].ne("")].drop_duplicates()


def analyze_drug_distribution(
    drug_view: pd.DataFrame,
    reports: pd.DataFrame,
    checkpoints: tuple[int, ...] = (10, 20, 50),
) -> dict[str, pd.DataFrame]:
    """Answer section 4.1.2 using cleaned drugs and one row per retained report.

    Required drug columns are primaryid, drug_seq, drugname, prod_ai, role_cod;
    reports requires unique primaryid strings. Combinations split on backslashes
    only, with uppercase and surrounding whitespace normalization. No synonyms,
    salts, or missing ingredients are inferred. All roles enter the ingredient
    ranking. Report percentages include the entire supplied report population.
    Role percentages instead use distinct report/sequence/role assignments.
    Inputs remain unchanged; returned tables contain only aggregate results.
    """
    _validate_inputs(drug_view, reports)
    checkpoints = tuple(checkpoints)
    for checkpoint in checkpoints:
        _positive_integer(checkpoint, "checkpoint")
    total_reports = len(reports)
    pairs = _ingredient_reports(drug_view)
    frequency = pairs.groupby("ingredient").size().rename("report_count").reset_index()
    frequency = frequency.sort_values(
        ["report_count", "ingredient"], ascending=[False, True], ignore_index=True,
    )
    frequency.insert(0, "rank", pd.RangeIndex(1, len(frequency) + 1))
    frequency["report_pct"] = _percent(frequency["report_count"], total_reports)

    ranks = pairs["ingredient"].map(frequency.set_index("ingredient")["rank"])
    best_rank = ranks.groupby(pairs["primaryid"]).min()
    entering = best_rank.value_counts().reindex(range(len(frequency) + 1), fill_value=0)
    coverage = pd.DataFrame({
        "top_n": range(len(frequency) + 1),
        "reports_covered": entering.cumsum().to_numpy(dtype="int64"),
    })
    coverage["report_pct"] = _percent(coverage["reports_covered"], total_reports)
    actual = [min(int(checkpoint), len(frequency)) for checkpoint in checkpoints]
    checkpoint_table = coverage.iloc[actual].reset_index(drop=True).rename(columns={"top_n": "actual_top_n"})
    checkpoint_table.insert(0, "requested_top_n", list(checkpoints))

    assignments = drug_view[["primaryid", "drug_seq", "role_cod"]].copy()
    assignments["role_cod"] = assignments["role_cod"].astype("string").str.strip().fillna("")
    assignments = assignments.drop_duplicates()
    role_counts = assignments["role_cod"].value_counts()
    codes = list(ROLE_LABELS) + sorted(set(role_counts.index) - set(ROLE_LABELS) - {""}) + [""]
    roles = pd.DataFrame({
        "role_cod": pd.Series(codes, dtype="string").replace("", pd.NA),
        "role": [ROLE_LABELS.get(code, f"Unrecognized ({code})") if code else "Missing" for code in codes],
        "assignment_count": role_counts.reindex(codes, fill_value=0).to_numpy(dtype="int64"),
    })
    roles["assignment_pct"] = _percent(roles["assignment_count"], len(assignments))
    summary = pd.DataFrame([{
        "total_reports": total_reports,
        "drug_rows": len(drug_view),
        "unique_drugname": drug_view["drugname"].nunique(),
        "unique_prod_ai": drug_view["prod_ai"].nunique(),
        "unique_active_ingredients": len(frequency),
        "prod_ai_missing_rows": int(drug_view["prod_ai"].isna().sum()),
        "reports_with_usable_ingredient": pairs["primaryid"].nunique(),
        "reports_without_usable_ingredient": total_reports - pairs["primaryid"].nunique(),
        "role_assignments": len(assignments),
    }])
    return dict(zip(RESULT_NAMES, [summary, frequency, coverage, checkpoint_table, roles]))


def plot_drug_distribution(
    results: dict[str, pd.DataFrame], top_n: int = 20,
) -> dict[str, Figure]:
    """Return three labeled figures without displaying or saving them.

    The caller owns the returned figures and should close them after use.
    """
    import matplotlib.pyplot as plt

    _positive_integer(top_n, "top_n")
    frequency = results["ingredient_frequency"].head(top_n)
    figures = {}
    fig, ax = plt.subplots(figsize=(10, max(4, len(frequency) * 0.35)))
    ax.barh(frequency["ingredient"].tolist(), frequency["report_count"].tolist(), color="#500000")
    ax.invert_yaxis()
    ax.set(xlabel="Distinct reports mentioning ingredient", ylabel="Active ingredient",
           title=f"Top {len(frequency)} reported active ingredients")
    if frequency.empty:
        ax.text(0.5, 0.5, "No usable active ingredients", transform=ax.transAxes, ha="center")
    figures["top_ingredients"] = fig

    fig, ax = plt.subplots(figsize=(9, 5))
    coverage = results["report_coverage"]
    ax.plot(coverage["top_n"], coverage["report_pct"].to_numpy(dtype=float, na_value=float("nan")), color="#500000")
    for index, (_, row) in enumerate(results["coverage_checkpoints"].drop_duplicates("actual_top_n").iterrows()):
        if pd.notna(row["report_pct"]):
            ax.scatter(row["actual_top_n"], row["report_pct"], color="#500000")
            ax.annotate(f"{int(row['actual_top_n'])}: {row['report_pct']:.1f}%",
                        (row["actual_top_n"], row["report_pct"]), xytext=(5, -14 if index % 2 == 0 else 14), textcoords="offset points")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlim(0, max(1, int(coverage["top_n"].max())))
    ax.set(xlabel="Number of highest-ranked ingredients (log scale above 1)", ylabel="Retained reports covered (%)",
           title="Cumulative coverage of distinct reports", ylim=(0, 105))
    if len(coverage) == 1:
        ax.text(0.5, 0.5, "No usable active ingredients", transform=ax.transAxes, ha="center")
    figures["report_coverage"] = fig

    fig, ax = plt.subplots(figsize=(9, 5))
    roles = results["drug_roles"]
    bars = ax.bar(roles["role"], roles["assignment_count"], color="#500000")
    ax.bar_label(bars, labels=[f"{int(count):,}\n{pct:.1f}%" if pd.notna(pct) else f"{int(count):,}\nN/A"
                              for count, pct in zip(roles["assignment_count"], roles["assignment_pct"])], padding=3)
    ax.set(xlabel="Reported drug role", ylabel="Distinct report/drug-sequence/role assignments",
           title="Distribution of reported drug roles")
    ax.tick_params(axis="x", labelrotation=25)
    ax.margins(y=0.2)
    figures["drug_roles"] = fig
    for fig in figures.values():
        fig.tight_layout()
    return figures


def save_drug_distribution(
    results: dict[str, pd.DataFrame],
    output_dir: str | Path = "exports/eda/drug_distribution",
    images_dir: str | Path = "Images",
    top_n: int = 20,
    *,
    include_report_tables: bool = True,
) -> dict[str, Path]:
    """Save analysis CSVs, plots, and optional CSV/LaTeX report tables.

    Creates destination directories and closes every internally created figure.
    By default returns 16 paths; include_report_tables=False returns the
    original five analysis CSVs and three PNGs only.
    """
    import matplotlib.pyplot as plt

    _positive_integer(top_n, "top_n")
    output_dir, images_dir = Path(output_dir), Path(images_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    for name in RESULT_NAMES:
        path = output_dir / f"{name}.csv"
        results[name].to_csv(path, index=False, encoding="utf-8", na_rep="")
        artifacts[f"{name}.csv"] = path
    figures = plot_drug_distribution(results, top_n=top_n)
    try:
        for name, fig in figures.items():
            path = images_dir / f"drug_distribution_{name}.png"
            fig.savefig(path, dpi=150, bbox_inches="tight")
            artifacts[f"{name}.png"] = path
    finally:
        for fig in figures.values():
            plt.close(fig)
    if include_report_tables:
        from drug_distribution_report import build_report_tables, save_report_tables

        tables = build_report_tables(results, top_n=top_n)
        paths = save_report_tables(tables, output_dir / "report_tables")
        artifacts.update({f"report_tables/{name}": path for name, path in paths.items()})
    return artifacts
