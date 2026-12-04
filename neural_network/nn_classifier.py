"""Neural-network (MLP) classifier for recorded Death or Hospitalization (target_DE_HO).

Reuses the KNN pipeline's cohort loader, chronological split, leakage-free
FeaturePreprocessor, metrics, permutation-importance sources and error analysis
so every number is directly comparable with Model 1 (KNN):
- Train: fda_dt < 2025-01-01; Validation: 2025Q1 (tuning / early stopping only);
  Refit: fda_dt < 2025-04-01; Test: 2025Q2 (scored once).
- Preprocessing statistics are fit on training rows only (all 63 columns standardized).

Run from the repository root:  python -m neural_network.nn_classifier
"""

from __future__ import annotations

import argparse
import itertools
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.calibration import calibration_curve
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve
from torch import nn

from Vu.models.knn.knn_classifier import (
    MAROON,
    SLATE,
    TEAL,
    SOURCE_PREDICTORS,
    FeaturePreprocessor,
    analyze_errors,
    chronological_split,
    compute_classification_metrics,
    evaluate_baseline,
    get_feature_catalog,
    load_classification_data,
    plot_error_analysis,
    plot_feature_importance,
)

TEST_START = "2025-04-01"
DEFAULT_GRID = {
    "hidden": [(128, 64), (256, 128, 64), (512, 256, 128)],
    "dropout": [0.1, 0.3],
    "lr": [1e-3, 3e-4],
}


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MLP(nn.Module):
    """Fully connected net: [Linear -> BatchNorm -> ReLU -> Dropout] x depth -> Linear(1)."""

    def __init__(self, n_in: int, hidden: tuple[int, ...], dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        width = n_in
        for h in hidden:
            layers += [nn.Linear(width, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            width = h
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


@torch.no_grad()
def predict_proba(model: nn.Module, X: np.ndarray, device: torch.device, batch: int = 65536) -> np.ndarray:
    model.eval()
    out = []
    for s in range(0, len(X), batch):
        xb = torch.from_numpy(X[s : s + batch]).to(device)
        out.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def train_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    cfg: dict[str, Any],
    device: torch.device,
    seed: int,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    max_epochs: int = 40,
    patience: int = 5,
    batch_size: int = 2048,
    weight_decay: float = 1e-4,
) -> tuple[nn.Module, list[dict[str, float]], int]:
    """Train with AdamW + cosine-free constant LR. With validation data, early-stop on ROC-AUC
    and restore the best epoch; without it, train exactly ``max_epochs`` epochs."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = MLP(X_tr.shape[1], tuple(cfg["hidden"]), cfg["dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    Xt = torch.from_numpy(X_tr).to(device)
    yt = torch.from_numpy(y_tr.astype(np.float32)).to(device)

    history: list[dict[str, float]] = []
    best_auc, best_epoch, best_state, bad = -1.0, 0, None, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.from_numpy(rng.permutation(len(Xt))).to(device)
        total = 0.0
        for s in range(0, len(perm), batch_size):
            idx = perm[s : s + batch_size]
            if len(idx) < 2:
                continue
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        row = {"epoch": epoch, "train_loss": total / len(Xt)}
        if X_val is not None:
            auc = float(roc_auc_score(y_val, predict_proba(model, X_val, device)))
            row["val_roc_auc"] = auc
            if auc > best_auc:
                best_auc, best_epoch, bad = auc, epoch, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
        history.append(row)
        if X_val is not None and bad >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history, (best_epoch if X_val is not None else max_epochs)


def tune_mlp(
    X_tr: np.ndarray, y_tr: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
    device: torch.device, grid: dict[str, list] = DEFAULT_GRID, seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Grid search on the chronological 2025Q1 validation set (ROC-AUC)."""
    rows = []
    for hidden, dropout, lr in itertools.product(grid["hidden"], grid["dropout"], grid["lr"]):
        cfg = {"hidden": tuple(hidden), "dropout": dropout, "lr": lr}
        t0 = time.time()
        model, hist, best_epoch = train_mlp(X_tr, y_tr, cfg, device, seed, X_val, y_val)
        p = predict_proba(model, X_val, device)
        m = compute_classification_metrics(y_val, p, (p >= 0.5).astype(np.int8))
        rows.append({
            "hidden": "-".join(map(str, hidden)), "dropout": dropout, "lr": lr,
            "best_epoch": best_epoch, "epochs_run": len(hist),
            "train_loss": hist[best_epoch - 1]["train_loss"],
            **{f"val_{k}": v for k, v in m.items()}, "seconds": round(time.time() - t0, 1),
        })
        print(f"      {rows[-1]['hidden']:>12} drop={dropout} lr={lr:g} -> "
              f"val ROC-AUC={m['ROC-AUC']:.4f} (epoch {best_epoch}, {rows[-1]['seconds']}s)")
    df = pd.DataFrame(rows).sort_values("val_ROC-AUC", ascending=False).reset_index(drop=True)
    top = df.iloc[0]
    best = {"hidden": tuple(int(h) for h in top["hidden"].split("-")), "dropout": float(top["dropout"]),
            "lr": float(top["lr"]), "best_epoch": int(top["best_epoch"]),
            "val_metrics": {k[4:]: float(top[k]) for k in df.columns if k.startswith("val_")}}
    return df, best


def ensemble_proba(models: list[nn.Module], X: np.ndarray, device: torch.device) -> np.ndarray:
    return np.mean([predict_proba(m, X, device) for m in models], axis=0)


def permutation_importance(
    models, prep, test_df, device, sample_size=25000, n_repeats=3, seed=42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pos = np.sort(rng.choice(len(test_df), size=min(sample_size, len(test_df)), replace=False))
    sub = test_df.iloc[pos].copy()
    y = sub["target_DE_HO"].to_numpy(dtype=np.int8)
    base = float(roc_auc_score(y, ensemble_proba(models, prep.transform(sub), device)))
    rows = []
    for col in SOURCE_PREDICTORS:
        drops = []
        for _ in range(n_repeats):
            perm = sub.copy()
            vals = perm[col].to_numpy().copy()
            rng.shuffle(vals)
            perm[col] = vals
            drops.append(base - float(roc_auc_score(y, ensemble_proba(models, prep.transform(perm), device))))
        rows.append({"Feature": col, "Base ROC-AUC": round(base, 5),
                     "Mean AUC Drop": float(np.mean(drops)), "Std AUC Drop": float(np.std(drops))})
    return pd.DataFrame(rows).sort_values("Mean AUC Drop", ascending=False).reset_index(drop=True)


def plot_training_curves(history: list[dict[str, float]], tuning_df: pd.DataFrame, path: Path) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=180)
    h = pd.DataFrame(history)
    ax = axes[0]
    ax.plot(h["epoch"], h["train_loss"], color=MAROON, lw=2, label="Train BCE loss")
    ax2 = ax.twinx()
    ax2.plot(h["epoch"], h["val_roc_auc"], color=TEAL, lw=2, label="Val ROC-AUC (2025Q1)")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Train loss"); ax2.set_ylabel("Validation ROC-AUC")
    ax.set_title("Best configuration: learning curve")
    ax.legend(loc="upper center", fontsize=8); ax2.legend(loc="lower right", fontsize=8)
    ax = axes[1]
    t = tuning_df.sort_values("val_ROC-AUC")
    lab = [f"{r.hidden} d={r.dropout} lr={r.lr:g}" for r in t.itertuples()]
    ax.barh(lab, t["val_ROC-AUC"], color=SLATE)
    ax.set_xlim(t["val_ROC-AUC"].min() - 0.005, t["val_ROC-AUC"].max() + 0.003)
    ax.set_xlabel("Validation ROC-AUC"); ax.set_title("Hyperparameter grid (2025Q1)")
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); return fig


def plot_eval(y, p, cm, metrics, path: Path) -> plt.Figure:
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), dpi=180)
    pct = cm / cm.sum(axis=1, keepdims=True) * 100
    a = axes[0, 0]; a.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    a.set_xticks([0, 1]); a.set_yticks([0, 1])
    a.set_xticklabels(["Pred: Other (0)", "Pred: DE/HO (1)"]); a.set_yticklabels(["Actual: Other (0)", "Actual: DE/HO (1)"])
    for i in range(2):
        for j in range(2):
            a.text(j, i, f"{cm[i, j]:,}\n({pct[i, j]:.1f}%)", ha="center", va="center",
                   color="white" if pct[i, j] > 55 else "black", fontweight="bold")
    a.set_title("Confusion matrix (threshold 0.50)")
    fpr, tpr, _ = roc_curve(y, p); a = axes[0, 1]
    a.plot(fpr, tpr, color=MAROON, lw=2.2, label=f"MLP (AUC = {metrics['ROC-AUC']:.4f})"); a.plot([0, 1], [0, 1], "--", color="gray")
    a.set_xlabel("False positive rate"); a.set_ylabel("True positive rate"); a.set_title("ROC curve"); a.legend()
    pr, rc, _ = precision_recall_curve(y, p); a = axes[1, 0]
    a.plot(rc, pr, color=TEAL, lw=2.2, label=f"MLP (PR-AUC = {metrics['PR-AUC']:.4f})"); a.axhline(y.mean(), ls="--", color="gray")
    a.set_xlabel("Recall"); a.set_ylabel("Precision"); a.set_title("Precision-recall curve"); a.legend()
    pt, pp = calibration_curve(y, p, n_bins=10, strategy="quantile"); a = axes[1, 1]
    a.plot(pp, pt, marker="o", color=SLATE, lw=2, label=f"MLP (Brier = {metrics['Brier']:.4f})"); a.plot([0, 1], [0, 1], "--", color="gray")
    a.set_xlabel("Mean predicted probability"); a.set_ylabel("Observed DE/HO rate"); a.set_title("Calibration"); a.legend()
    fig.suptitle(f"Neural Network Held-Out Test Performance (2025Q2, N = {len(y):,})", fontweight="bold")
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); return fig


def run_nn_pipeline(
    data_path="exports/views/REPORT_ANALYSIS.csv",
    figs_dir="neural_network/figs", tables_dir="neural_network/tables",
    n_seeds: int = 3, grid: dict[str, list] = DEFAULT_GRID,
) -> dict[str, Any]:
    figs, tabs = Path(figs_dir), Path(tables_dir)
    figs.mkdir(parents=True, exist_ok=True); tabs.mkdir(parents=True, exist_ok=True)
    device = pick_device()
    print(f"[0/7] Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    print("[1/7] Loading labeled cohort...")
    df, audit = load_classification_data(data_path)
    print(f"      Modeled={audit['modeled_reports']:,} (DE/HO={audit['positive_rate_pct']:.2f}%)")

    print("[2/7] Chronological split...")
    train_df, val_df, test_df, split = chronological_split(df, test_start=TEST_START)
    train_val_df = df[df["fda_dt"] < pd.Timestamp(TEST_START)].copy()
    split.to_csv(tabs / "nn_split_summary.csv", index=False)
    get_feature_catalog().to_csv(tabs / "nn_feature_catalog.csv", index=False)
    y_tr, y_val, y_te = (d["target_DE_HO"].to_numpy(dtype=np.int8) for d in (train_df, val_df, test_df))

    print("[3/7] Majority-class baseline...")
    base_val, base_test = evaluate_baseline(y_tr, y_val, y_te)

    print("[4/7] Tuning on 2025Q1 validation (preprocessing fit on train only)...")
    prep = FeaturePreprocessor(scale_binary=True).fit(train_df)
    X_tr, X_val = prep.transform(train_df), prep.transform(val_df)
    print(f"      Input width = {X_tr.shape[1]} encoded columns")
    tuning_df, best = tune_mlp(X_tr, y_tr, X_val, y_val, device, grid)
    tuning_df.to_csv(tabs / "nn_tuning_results.csv", index=False)
    print(f"      Best: hidden={best['hidden']} dropout={best['dropout']} lr={best['lr']:g} "
          f"epoch={best['best_epoch']} val ROC-AUC={best['val_metrics']['ROC-AUC']:.4f}")
    _, best_hist, _ = train_mlp(X_tr, y_tr, best, device, 42, X_val, y_val)
    plot_training_curves(best_hist, tuning_df, figs / "nn_training_curve.png"); plt.close("all")

    print(f"[5/7] Refit on <=2025Q1 ({n_seeds} seeds x {best['best_epoch']} epochs); score 2025Q2 once...")
    prep_f = FeaturePreprocessor(scale_binary=True).fit(train_val_df)
    X_tv, X_te = prep_f.transform(train_val_df), prep_f.transform(test_df)
    y_tv = train_val_df["target_DE_HO"].to_numpy(dtype=np.int8)
    models = [train_mlp(X_tv, y_tv, best, device, 42 + s, max_epochs=best["best_epoch"])[0] for s in range(n_seeds)]
    p_te = ensemble_proba(models, X_te, device)
    pred = (p_te >= 0.5).astype(np.int8)
    test_m = compute_classification_metrics(y_te, p_te, pred)
    cm = confusion_matrix(y_te, pred, labels=[0, 1])
    pd.DataFrame(cm, index=["Actual 0", "Actual 1"], columns=["Pred 0", "Pred 1"]).to_csv(tabs / "nn_confusion_matrix.csv")
    rng = np.random.default_rng(42)
    samp = rng.choice(len(X_tv), size=min(50000, len(X_tv)), replace=False)
    p_tr = ensemble_proba(models, X_tv[samp], device)
    train_m = compute_classification_metrics(y_tv[samp], p_tr, (p_tr >= 0.5).astype(np.int8))
    print("      TEST: " + ", ".join(f"{k}={v:.4f}" for k, v in test_m.items()))

    name = f"MLP {'-'.join(map(str, best['hidden']))} (d={best['dropout']}, {n_seeds}-seed)"
    comp = pd.DataFrame([
        {"Model": "Baseline (Majority Class)", "Split": "Validation (2025Q1)", **base_val},
        {"Model": "Baseline (Majority Class)", "Split": "Test (2025Q2)", **base_test},
        {"Model": name, "Split": "Train Sample (50k, in-sample)", **train_m},
        {"Model": name, "Split": "Validation (2025Q1)", **best["val_metrics"]},
        {"Model": name, "Split": "Test (2025Q2)", **test_m},
    ]).round(5)
    comp.to_csv(tabs / "nn_model_comparison.csv", index=False)
    plot_eval(y_te, p_te, cm, test_m, figs / "nn_evaluation_curves.png"); plt.close("all")

    print("[6/7] Permutation feature importance...")
    imp = permutation_importance(models, prep_f, test_df, device)
    imp.to_csv(tabs / "nn_feature_importance.csv", index=False)
    plot_feature_importance(imp, figs / "nn_feature_importance.png"); plt.close("all")

    print("[7/7] Error analysis...")
    sub_df, outc_df = analyze_errors(test_df, y_te, p_te, pred)
    sub_df.to_csv(tabs / "nn_error_by_subgroup.csv", index=False)
    outc_df.to_csv(tabs / "nn_error_outcome_breakdown.csv", index=False)
    fig = plot_error_analysis(sub_df, figs / "nn_error_analysis.png")
    fig.suptitle("Neural Network Error Analysis on Held-Out 2025Q2 Test Set (FP vs. FN Rates)",
                 fontsize=13.5, fontweight="bold", y=1.01)
    fig.savefig(figs / "nn_error_analysis.png", bbox_inches="tight"); plt.close("all")
    print("Done.")
    return {"best": best, "test_metrics": test_m, "comparison": comp}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="exports/views/REPORT_ANALYSIS.csv")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--quick", action="store_true", help="tiny grid for a smoke test")
    a = ap.parse_args()
    g = {"hidden": [(64, 32)], "dropout": [0.1], "lr": [1e-3]} if a.quick else DEFAULT_GRID
    run_nn_pipeline(a.data, n_seeds=a.seeds, grid=g)
