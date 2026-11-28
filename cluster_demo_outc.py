"""Tune and compare report-level clustering models on the DEMO_OUTC export."""

import argparse
from itertools import product
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.neural_network import MLPRegressor
from threadpoolctl import threadpool_limits

from import_views import VIEW_DIR
from integrate_tables import OUTCOME_CODES
from validate_values import AGE_REVIEW_LIMIT_YEARS, _AGE_FACTORS

matplotlib.use("Agg")
import matplotlib.pyplot as plt


FIRST_VALIDATION = "2025-01-01"
FIRST_TEST = "2025-04-01"
END_TEST = "2025-07-01"
SEED = 42
FIT_LIMIT = 100_000
SCORE_LIMIT = 5_000
COUNTS = tuple(range(2, 9))
FEATURES = ("age_years", "sex", "occp_cod", "reporter_country")
EXCLUDED_MISSING = ("event_dt", "age_grp", "wt", "wt_cod", "auth_num", "lit_ref", "to_mfr")
OUTCOMES = tuple(f"outc_{code}" for code in OUTCOME_CODES)
REQUIRED = ("primaryid", "caseid", "fda_dt", "n_outcomes", *FEATURES[1:], *OUTCOMES)
MISSING = "(Missing)"
OTHER = "(Other)"


def load_reports(path):
    """Read the analysis columns while preserving literal country and ID values."""
    columns = set((*REQUIRED, *EXCLUDED_MISSING, "age", "age_cod", "age_years"))
    frame = pd.read_csv(
        path, usecols=lambda column: column in columns, dtype="string",
        keep_default_na=False, na_values=[""], encoding="utf-8",
    )
    required = set(REQUIRED)
    if "age_years" not in frame:
        required.update(("age", "age_cod"))
    if missing := required.difference(frame):
        raise ValueError(f"Missing DEMO_OUTC columns: {', '.join(sorted(missing))}")
    if any(frame[key].isna().any() or not frame[key].is_unique for key in ("primaryid", "caseid")):
        raise ValueError("DEMO_OUTC must have one report and one case per row")
    if "age_years" in frame:
        age = pd.to_numeric(frame["age_years"], errors="raise")
    else:
        age = pd.to_numeric(frame["age"], errors="coerce") * frame["age_cod"].str.upper().map(_AGE_FACTORS)
    frame["age_years"] = age.where(np.isfinite(age) & age.ge(0))
    return frame.sort_values("caseid", kind="stable", ignore_index=True)


def split_reports(frame):
    """Partition cleaned reports by FDA receive date and count unused rows."""
    dates = pd.to_datetime(frame["fda_dt"], format="%Y-%m-%d", errors="coerce")
    splits = {
        "train": frame.loc[dates.lt(FIRST_VALIDATION)],
        "validation": frame.loc[dates.ge(FIRST_VALIDATION) & dates.lt(FIRST_TEST)],
        "test": frame.loc[dates.ge(FIRST_TEST) & dates.lt(END_TEST)],
    }
    if any(split.empty for split in splits.values()):
        raise ValueError("All three FDA-date splits must contain reports")
    audit = {
        "missing_or_invalid_date": int(dates.isna().sum()),
        "after_test_window": int(dates.ge(END_TEST).sum()),
        "splits": {
            name: {
                "reports": len(rows),
                "first_date": dates.loc[rows.index].min().date().isoformat(),
                "last_date": dates.loc[rows.index].max().date().isoformat(),
            }
            for name, rows in splits.items()
        },
    }
    return splits, audit


class ReportFeatures:
    """Fit bounded per-field encodings on the supplied fitting reports."""

    def __init__(self, fit, fields):
        self.fields = tuple(fields)
        self.median_age = None
        self.levels = {}
        for field in self.fields:
            if field == "age_years":
                ages = fit[field].clip(0, AGE_REVIEW_LIMIT_YEARS)
                if ages.notna().sum() == 0:
                    raise ValueError("The fitting age column has no usable values")
                self.median_age = float(ages.median())
                continue
            counts = fit[field].value_counts().sort_index().sort_values(ascending=False, kind="stable")
            observed = counts.index[:10] if field == "reporter_country" else counts.index
            self.levels[field] = [*observed, MISSING, OTHER]

    def transform(self, rows):
        """Apply the saved encoding and return scaled float32 inputs."""
        blocks = []
        for field in self.fields:
            if field == "age_years":
                age = rows[field].clip(0, AGE_REVIEW_LIMIT_YEARS).fillna(self.median_age)
                blocks.append(age.to_numpy(dtype=np.float32)[:, None] / AGE_REVIEW_LIMIT_YEARS)
                continue
            levels = self.levels[field]
            values = rows[field].fillna(MISSING)
            codes = pd.Categorical(values.where(values.isin(levels), OTHER), categories=levels).codes
            block = np.zeros((len(rows), len(levels)), dtype=np.float32)
            block[np.arange(len(rows)), codes] = 1 / np.sqrt(2)
            blocks.append(block)
        return np.concatenate(blocks, axis=1)


def sample_indices(size, limit):
    """Select a fixed sample shared by all candidate models."""
    if size <= limit:
        return np.arange(size)
    return np.sort(np.random.default_rng(SEED).choice(size, size=limit, replace=False))


def fit_kmeans(features, k, seed):
    """Fit the common clustering algorithm in either representation."""
    return MiniBatchKMeans(
        n_clusters=k, n_init=10, batch_size=4096, random_state=seed, compute_labels=False,
    ).fit(features)


def autoencoder_checkpoints(inputs, width, bottleneck, noise, alpha, epochs, seed):
    """Train one reconstruction network and yield the requested epoch checkpoints."""
    network = MLPRegressor(
        hidden_layer_sizes=(width, bottleneck, width), activation="tanh",
        solver="adam", alpha=alpha, batch_size=min(512, len(inputs)), learning_rate_init=0.001,
        random_state=np.random.RandomState(seed),
    )
    rng = np.random.default_rng(seed)
    for epoch in range(1, max(epochs) + 1):
        corrupted = inputs
        if noise:
            corrupted = inputs + noise * rng.standard_normal(inputs.shape, dtype=np.float32)
        network.partial_fit(corrupted, inputs)
        if epoch in epochs:
            yield epoch, network


class Bottleneck:
    """Transform encoder activations using location and scale from fitting rows."""

    def __init__(self, network, inputs):
        self.weights = tuple(weights.copy() for weights in network.coefs_[:2])
        self.biases = tuple(bias.copy() for bias in network.intercepts_[:2])
        encoded = self._encode(inputs)
        self.center = encoded.mean(axis=0)
        self.scale = np.maximum(encoded.std(axis=0), 0.05)

    def _encode(self, inputs):
        first = np.tanh(inputs @ self.weights[0] + self.biases[0])
        return np.tanh(first @ self.weights[1] + self.biases[1])

    def transform(self, inputs):
        """Return standardized bottleneck coordinates."""
        return (self._encode(inputs) - self.center) / self.scale


def score_partition(labels, indices, distances, k):
    """Score cluster assignments in the common input geometry."""
    counts = np.bincount(labels, minlength=k)
    sample_counts = np.bincount(labels[indices], minlength=k)
    smallest = float(counts.min() / len(labels))
    valid = len(indices) > k and sample_counts.min() >= 2
    score = float(silhouette_score(distances, labels[indices], metric="precomputed")) if valid else None
    return score, smallest


def input_distances(inputs, indices):
    """Compute Euclidean evaluation distances once per split."""
    distances = euclidean_distances(inputs[indices])
    np.fill_diagonal(distances, 0)
    return distances


def candidate_rank(row):
    """Order eligible candidates by score and then model size."""
    if not row["eligible"]:
        return (float("inf"),)
    return (
        -row["silhouette"], row["k"], row.get("bottleneck", 0), row.get("width", 0),
        row.get("epochs", 0), row.get("noise", 0), row.get("alpha", 0),
    )


def tune(fit, validation, indices, distances):
    """Rank both clustering methods using only training and validation inputs."""
    results = []

    def evaluate(name, fit_space, validation_space, config):
        for k in COUNTS:
            if k > len(fit_space):
                continue
            labels = fit_kmeans(fit_space, k, SEED).predict(validation_space)
            score, smallest = score_partition(labels, indices, distances, k)
            results.append({
                "model": name, "k": k, **config, "silhouette": score,
                "min_cluster_share": smallest, "eligible": score is not None and smallest >= 0.01,
            })

    evaluate("k-means", fit, validation, {})
    for width, bottleneck, noise, alpha in product((32, 64), (3, 6), (0.0, 0.05), (0.0001, 0.001)):
        if bottleneck >= fit.shape[1]:
            continue
        print(f"Validation autoencoder width={width}, bottleneck={bottleneck}, noise={noise}, L2={alpha}", flush=True)
        for epochs, network in autoencoder_checkpoints(fit, width, bottleneck, noise, alpha, (10, 30), SEED):
            encoder = Bottleneck(network, fit)
            evaluate("autoencoder", encoder.transform(fit), encoder.transform(validation), {
                "width": width, "bottleneck": bottleneck, "noise": noise, "alpha": alpha, "epochs": epochs,
            })
    winners = {}
    for name in ("k-means", "autoencoder"):
        eligible = [row for row in results if row["model"] == name and row["eligible"]]
        if not eligible:
            raise ValueError(f"No eligible validation partition for {name}")
        winners[name] = min(eligible, key=candidate_rank)
    return results, winners


def model_space(config, fit, evaluation, seed):
    """Build fitting and evaluation arrays for one frozen configuration."""
    if config["model"] == "k-means":
        return fit, evaluation
    _, network = next(autoencoder_checkpoints(
        fit, config["width"], config["bottleneck"], config["noise"],
        config["alpha"], (config["epochs"],), seed,
    ))
    encoder = Bottleneck(network, fit)
    return encoder.transform(fit), encoder.transform(evaluation)


def check_stability(config, fit, validation_sample):
    """Compare the selected assignment with nearby seeds and cluster counts."""
    k = config["k"]
    fit_space, validation_space = model_space(config, fit, validation_sample, SEED)
    anchor = fit_kmeans(fit_space, k, SEED).predict(validation_space)
    checks = []
    for seed in (43, 44):
        alt_fit, alt_val = model_space(config, fit, validation_sample, seed)
        labels = fit_kmeans(alt_fit, k, seed).predict(alt_val)
        checks.append({"seed": seed, "k": k, "adjusted_rand": float(adjusted_rand_score(anchor, labels))})
    for adjacent in (k - 1, k + 1):
        if adjacent in COUNTS and adjacent <= len(fit_space):
            labels = fit_kmeans(fit_space, adjacent, SEED).predict(validation_space)
            checks.append({"seed": SEED, "k": adjacent, "adjusted_rand": float(adjusted_rand_score(anchor, labels))})
    return checks


def outcome_profile(test):
    """Recover documented outcomes for cluster summaries after evaluation."""
    counts = pd.to_numeric(test["n_outcomes"], errors="raise")
    if counts.isna().any() or (~counts.between(0, len(OUTCOME_CODES))).any() or counts.mod(1).ne(0).any():
        raise ValueError("DEMO_OUTC contains missing or invalid distinct outcome counts")
    documented = counts.gt(0)
    flags = test.loc[:, list(OUTCOMES)].apply(lambda col: col.str.lower().map({"true": True, "false": False}))
    if flags.loc[documented].isna().any().any():
        raise ValueError("Documented outcome rows must have complete outcome flags")
    flags = flags.astype("boolean").where(documented, pd.NA, axis=0)
    if not flags.sum(axis=1).eq(counts).all():
        raise ValueError("DEMO_OUTC outcome counts disagree with their indicators")
    flags["DE_or_HO"] = flags["outc_DE"] | flags["outc_HO"]
    return flags, documented


def cluster_profiles(test, labels, flags, documented):
    """Summarize original-scale features and outcome documentation by cluster."""
    rows = []
    distributions = []
    frame = test.assign(cluster=labels)
    groups = sorted(frame.groupby("cluster"), key=lambda group: (-len(group[1]), group[0]))
    for cluster, cohort in groups:
        cluster_name = f"C{len(rows) + 1}"
        age = cohort["age_years"].dropna()
        n_documented = int(documented.loc[cohort.index].sum())
        row = {
            "cluster": cluster_name, "reports": len(cohort), "share": len(cohort) / len(test),
            "median_age": float(age.median()) if len(age) else None,
            "age_missing_rate": 1 - len(age) / len(cohort),
            "documented_outcomes": n_documented, "documentation_rate": n_documented / len(cohort),
        }
        names = []
        for field in FEATURES[1:]:
            counts = cohort[field].fillna(MISSING).value_counts().sort_index().sort_values(ascending=False, kind="stable")
            names.append(counts.index[0])
            row[f"top_{field}"] = counts.index[0]
            row[f"top_{field}_share"] = float(counts.iloc[0] / len(cohort))
            distributions.extend({
                "cluster": cluster_name, "field": field, "value": value, "reports": int(count),
            } for value, count in counts.items())
        row["name"] = f"{names[2]} / {names[1]} / {names[0]}"
        for outcome in (*OUTCOMES, "DE_or_HO"):
            count = int(flags.loc[cohort.index, outcome].sum())
            row[f"{outcome}_reports"] = count
            row[f"{outcome}_rate_documented"] = count / n_documented if n_documented else None
        rows.append(row)
    return rows, distributions


def plot_profiles(profiles, path):
    """Plot observed characteristics and outcome coverage for each partition."""
    columns = (
        ("share", "Share of reports"),
        ("age_missing_rate", "Age missing"),
        ("documentation_rate", "Any outcome\nrecorded"),
        ("DE_or_HO_rate_documented", "DE or HO among\ndocumented"),
    )
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 5.8), layout="constrained")
    for axis, (model, rows) in zip(axes, profiles.items(), strict=True):
        values = np.array([[np.nan if row[key] is None else row[key] for key, _ in columns] for row in rows])
        axis.imshow(values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        axis.set_title("Mini-batch k-means" if model == "k-means" else "Autoencoder + mini-batch k-means", loc="left")
        axis.set_xticks(range(len(columns)), [label for _, label in columns])
        axis.set_yticks(range(len(rows)), [f"{row['cluster']}  {row['name']}" for row in rows])
        axis.tick_params(length=0, labelsize=9)
        for i, row in enumerate(values):
            for j, value in enumerate(row):
                label = f"{value:.1%}" if np.isfinite(value) else "NA"
                axis.text(j, i, label, ha="center", va="center", color="white" if value > 0.58 else "#202020")
    with path.open("wb") as output:
        fig.savefig(output, format="png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_experiment(source, output, figure_dir):
    """Tune on Q1, refit on pre-Q2 reports, and score the fixed models on Q2."""
    splits, audit = split_reports(load_reports(source))
    train, validation, test = (splits[name] for name in ("train", "validation", "test"))
    del splits
    missingness = train.loc[:, [c for c in (*FEATURES, *EXCLUDED_MISSING) if c in train]].isna().mean()
    fields = [field for field in FEATURES if missingness[field] < 0.5]
    if not fields:
        raise ValueError("No candidate features passed the training missingness threshold")
    train_features = ReportFeatures(train, fields)
    fit = train_features.transform(train.iloc[sample_indices(len(train), FIT_LIMIT)])
    validation_inputs = train_features.transform(validation)
    validation_indices = sample_indices(len(validation), SCORE_LIMIT)
    distances = input_distances(validation_inputs, validation_indices)
    grid, selected = tune(fit, validation_inputs, validation_indices, distances)
    del distances
    test_models = {
        name: {"validation": config, "stability": check_stability(config, fit, validation_inputs[validation_indices])}
        for name, config in selected.items()
    }
    scores_by_k = {name: {} for name in selected}
    for row in sorted(grid, key=candidate_rank):
        if row["eligible"]:
            scores_by_k[row["model"]].setdefault(row["k"], row["silhouette"])
    shared_counts = sorted(scores_by_k["k-means"].keys() & scores_by_k["autoencoder"].keys())
    audit["matched_k_validation"] = [
        {"k": k, **{name: scores[k] for name, scores in scores_by_k.items()}} for k in shared_counts
    ]
    print("Configurations locked. Refitting on reports received before 2025 Q2.", flush=True)
    refit = pd.concat([train, validation]).sort_index()
    final_features = ReportFeatures(refit, fields)
    refit_inputs = final_features.transform(refit.iloc[sample_indices(len(refit), FIT_LIMIT)])
    test_inputs = final_features.transform(test)
    test_indices = sample_indices(len(test), SCORE_LIMIT)
    test_distances = input_distances(test_inputs, test_indices)
    assignments = {}
    for name, config in selected.items():
        fit_space, test_space = model_space(config, refit_inputs, test_inputs, SEED)
        assignments[name] = fit_kmeans(fit_space, config["k"], SEED).predict(test_space)
        score, smallest = score_partition(assignments[name], test_indices, test_distances, config["k"])
        test_models[name].update(test_silhouette=score, test_min_cluster_share=smallest)
    baseline = test_models["k-means"]["test_silhouette"]
    autoencoder = test_models["autoencoder"]["test_silhouette"]
    delta = None if baseline is None or autoencoder is None else autoencoder - baseline
    winner = None if delta is None else ("autoencoder" if delta > 0 else "k-means")
    print(f"Held-out silhouette: k-means={baseline}, autoencoder={autoencoder}, difference={delta}", flush=True)

    flags, documented = outcome_profile(test)
    profiles = {}
    distribution_rows = []
    for name, labels in assignments.items():
        rows, distributions = cluster_profiles(test, labels, flags, documented)
        profiles[name] = rows
        distribution_rows.extend(dict(model=name, **row) for row in distributions)
    audit.update(
        seed=SEED, source=str(source), input_features=fields, encoded_features=fit.shape[1],
        refit_encoded_features=refit_inputs.shape[1], missingness=missingness.to_dict(),
        training_age_median=train_features.median_age, refit_age_median=final_features.median_age,
        training_categories=train_features.levels, refit_categories=final_features.levels,
        training_fit_rows=len(fit), refit_fit_rows=len(refit_inputs),
        validation_scoring_rows=len(validation_indices), test_scoring_rows=len(test_indices),
        test_documented_outcomes=int(documented.sum()), models=test_models,
        test_silhouette_difference=delta, preferred_model=winner,
    )
    output.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(grid).to_csv(output / "validation_grid.csv", index=False)
    pd.DataFrame(dict(model=name, **row) for name, rows in profiles.items() for row in rows).to_csv(
        output / "cluster_profiles.csv", index=False,
    )
    pd.DataFrame(distribution_rows).to_csv(output / "cluster_categories.csv", index=False)
    (output / "summary.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    plot_profiles(profiles, figure_dir / "clustering_profiles.png")
    return audit


def main():
    """Run the clustering experiment from the repository root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", type=Path, default=VIEW_DIR / "DEMO_OUTC.csv")
    parser.add_argument("--output-dir", type=Path, default=Path("exports/clustering"))
    parser.add_argument("--figure-dir", type=Path, default=Path("ECEN360_FPA_AEMS_Report"))
    args = parser.parse_args()
    if not args.view.is_file() and args.view.with_suffix(".csv.zip").is_file():
        args.view = args.view.with_suffix(".csv.zip")
    with threadpool_limits(limits=1):
        run_experiment(args.view, args.output_dir, args.figure_dir)


if __name__ == "__main__":
    main()
