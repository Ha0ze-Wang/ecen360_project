"""Build and export presentation tables for the drug-distribution questions."""

from numbers import Integral
from pathlib import Path

import pandas as pd


_SUMMARY_LABELS = {
    "total_reports": "Retained reports",
    "drug_rows": "Drug records",
    "unique_drugname": "Distinct reported drug names",
    "unique_prod_ai": "Distinct complete ingredient strings",
    "unique_active_ingredients": "Distinct individual ingredients",
    "prod_ai_missing_rows": "Drug records missing ingredient strings",
    "reports_with_usable_ingredient": "Reports with usable ingredients",
    "reports_without_usable_ingredient": "Reports without usable ingredients",
    "role_assignments": "Distinct drug-role assignments",
}
_TABLE_SPECS = {
    "drug_diversity": (
        "Drug and ingredient diversity in the retained reports",
        r"p{0.65\linewidth}r",
        "Ingredient names are uppercased and trimmed after splitting combinations on backslashes. "
        "Complete ingredient strings retain their reported ordering; synonyms and salt forms remain distinct.",
    ),
    "top_ingredients": (
        "Most frequently reported individual ingredients",
        r"rp{0.42\linewidth}rr",
        "Each ingredient counts once per report. Percentages use all retained reports, including "
        "reports without usable ingredients. All roles, including Drug Not Administered (DN), "
        "are included. Mentions do not establish administration or causation.",
    ),
    "report_concentration": (
        "Coverage of reports by the highest-ranked ingredients",
        "rrrr",
        "Coverage counts the union of reports mentioning at least one selected ingredient; "
        "each report counts once. Percentages use all retained reports. Requested top-N "
        "values are capped at the number of available ingredients.",
    ),
    "drug_roles": (
        "Distribution of reported drug roles",
        r"lp{0.36\linewidth}rr",
        "Counts are distinct report/drug-sequence/role assignments before splitting ingredients. "
        "Percentages use all such assignments, including missing and unexpected roles. "
        "DN means Drug Not Administered; a reported role does not establish causation.",
    ),
}
_LATEX_ESCAPES = {
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
    "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
    "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "<": r"\textless{}",
    ">": r"\textgreater{}",
}


def build_report_tables(
    results: dict[str, pd.DataFrame], top_n: int = 20,
) -> dict[str, pd.DataFrame]:
    """Select four question-aligned tables, preserving numeric values and inputs."""
    if isinstance(top_n, bool) or not isinstance(top_n, Integral) or top_n < 1:
        raise ValueError("top_n must be a positive integer")
    summary = results["summary"].iloc[0]
    diversity = pd.DataFrame({
        "Measure": list(_SUMMARY_LABELS.values()),
        "Count": [summary[column] for column in _SUMMARY_LABELS],
    })
    frequency = results["ingredient_frequency"].head(top_n).rename(columns={
        "rank": "Rank", "ingredient": "Ingredient", "report_count": "Reports", "report_pct": "Reports (%)",
    }).copy()
    concentration = results["coverage_checkpoints"].rename(columns={
        "requested_top_n": "Requested top N", "actual_top_n": "Actual top N",
        "reports_covered": "Reports covered", "report_pct": "Reports (%)",
    }).copy()
    roles = results["drug_roles"].rename(columns={
        "role_cod": "Code", "role": "Role", "assignment_count": "Assignments",
        "assignment_pct": "Assignments (%)",
    }).copy()
    return dict(zip(_TABLE_SPECS, [diversity, frequency, concentration, roles]))


def _escape_latex(value: object) -> str:
    """Escape each original character once, keeping generated commands intact."""
    return "".join(_LATEX_ESCAPES.get(char, char) for char in str(value)).replace("\n", " ").replace("\r", " ")


def _format_cell(value: object, column: str) -> str:
    """Format missing values, integer counts, and percentages for LaTeX."""
    if pd.isna(value):
        return "--"
    if column.endswith("(%)"):
        return _escape_latex("<0.01%" if 0 < value < 0.01 else f"{value:.2f}%")
    if column not in {"Measure", "Ingredient", "Code", "Role"}:
        return f"{int(value):,}"
    return _escape_latex(value)


def _render_table(name: str, table: pd.DataFrame) -> str:
    """Render one complete booktabs table fragment with denominator notes."""
    caption, alignment, notes = _TABLE_SPECS[name]
    if name == "top_ingredients":
        caption += f" (top {len(table)})"
    lines = [
        r"\begin{table}[htbp]", r"\centering", r"\small",
        r"\caption{" + _escape_latex(caption) + "}",
        r"\label{tab:drug-distribution:" + name.replace("_", "-") + "}",
        r"\begin{tabular}{" + alignment + "}", r"\toprule",
        " & ".join(_escape_latex(column) for column in table.columns) + r" \\", r"\midrule",
    ]
    for row in table.itertuples(index=False, name=None):
        lines.append(" & ".join(_format_cell(value, column) for value, column in zip(row, table.columns)) + r" \\")
    if table.empty:
        lines.append(r"\multicolumn{" + str(len(table.columns)) + r"}{c}{No observations available} \\")
    lines.extend([
        r"\bottomrule", r"\end{tabular}", r"\par\smallskip",
        r"\begin{minipage}{0.95\linewidth}\footnotesize " + _escape_latex(notes) + " "
        + _escape_latex("Percentages are rounded; -- denotes unavailable values.") + r"\end{minipage}",
        r"\end{table}", "",
    ])
    return "\n".join(lines)


def save_report_tables(
    tables: dict[str, pd.DataFrame],
    output_dir: str | Path = "exports/eda/drug_distribution/report_tables",
) -> dict[str, Path]:
    """Save four numeric CSVs and escaped LaTeX fragments without dependencies.

    Each fragment can be included with LaTeX input and requires booktabs, already
    provided by ecen360report.sty. Matching filenames are overwritten on reruns.
    """
    missing = sorted(set(_TABLE_SPECS) - set(tables))
    if missing:
        raise ValueError(f"Missing report tables: {missing}")
    rendered = {name: _render_table(name, tables[name]) for name in _TABLE_SPECS}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    for name in _TABLE_SPECS:
        csv_path, tex_path = output_dir / f"{name}.csv", output_dir / f"{name}.tex"
        tables[name].to_csv(csv_path, index=False, encoding="utf-8", na_rep="")
        tex_path.write_text(rendered[name], encoding="utf-8")
        artifacts[f"{name}.csv"] = csv_path
        artifacts[f"{name}.tex"] = tex_path
    return artifacts
