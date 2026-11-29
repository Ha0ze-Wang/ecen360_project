"""Linear Regression Pipeline for Predicting Adverse Reaction Counts (n_reactions).

Implements Section 9 (Regression) of ECEN360_FPA_AEMS_Report/report.tex:
- Target: n_reactions (distinct nonmissing MedDRA PT terms per surviving report).
- Chronological fda_dt split (Train <= 2024Q4, Val = 2025Q1, Test = 2025Q2).
- Leakage-free feature engineering excluding all REAC-derived fields and IDs,
  while incorporating demographics, drug profile, report metadata, day-of-week,
  follow-up status, and non-circular OUTC features.
- Baseline (training mean) vs. Linear Regression (OLS + Ridge / target-transform
  validation sweep on 2025Q1).
- Held-out 2025Q2 test evaluation: RMSE, MAE, R2, MedAE, RMSLE, residual and
  calibration diagnostics.
- Standardized coefficients + permutation RMSE importance.
- Subgroup error breakdown and largest-residual case audit.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.preprocessing import StandardScaler


MAROON = "#500000"
SLATE = "#2E4057"
TEAL = "#048A81"
AMBER = "#F4A261"
GRAY = "#7F8C8D"

WEIGHT_FACTORS = {"KG": 1.0, "LBS": 0.45359237, "GMS": 0.001}
AGE_CLIP_BOUNDS = (0.0, 120.0)
COUNT_COLS = ("n_drugs", "n_suspect_drugs", "n_drug_rows", "n_route_codes", "n_outcomes")
OUTCOME_COLUMNS = (
    "outc_DE",
    "outc_HO",
    "outc_LT",
    "outc_DS",
    "outc_CA",
    "outc_RI",
    "outc_OT",
)


def load_regression_data(
    data_path: str | Path = "exports/views/REPORT_ANALYSIS.csv",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load REPORT_ANALYSIS view and parse non-circular regression predictors."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Export file not found at {path.resolve()}")

    usecols = [
        "primaryid",
        "fda_dt",
        "n_reactions",
        "age_years",
        "age_grp",
        "sex",
        "wt",
        "wt_cod",
        "n_drugs",
        "n_suspect_drugs",
        "n_drug_rows",
        "n_route_codes",
        "route_codes",
        "occp_cod",
        "reporter_country",
        "rpsr_codes",
        "i_f_code",
        "n_outcomes",
        *OUTCOME_COLUMNS,
    ]
    df = pd.read_csv(
        path,
        usecols=usecols,
        dtype="string",
        keep_default_na=False,
        na_values=[""],
        low_memory=False,
    )
    total_retained = len(df)
    df["fda_dt"] = pd.to_datetime(df["fda_dt"], format="%Y-%m-%d", errors="coerce")
    missing_fda_dt = int(df["fda_dt"].isna().sum())
    if missing_fda_dt > 0:
        df = df[df["fda_dt"].notna()].copy()

    for col in ("n_reactions", "age_years", "wt", *COUNT_COLS):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    missing_target = int(df["n_reactions"].isna().sum())
    if missing_target > 0:
        df = df[df["n_reactions"].notna()].copy()
    df["n_reactions"] = df["n_reactions"].astype(np.float64)

    df["wt_kg"] = df["wt"] * df["wt_cod"].str.upper().map(WEIGHT_FACTORS)

    y = df["n_reactions"]
    audit = {
        "total_retained_reports": total_retained,
        "excluded_missing_fda_dt": missing_fda_dt,
        "excluded_missing_target": missing_target,
        "modeled_reports": len(df),
        "target_mean": round(float(y.mean()), 4),
        "target_std": round(float(y.std()), 4),
        "target_median": round(float(y.median()), 2),
        "target_iqr": f"{y.quantile(0.25):.1f} - {y.quantile(0.75):.1f}",
        "target_p95": round(float(y.quantile(0.95)), 1),
        "target_p99": round(float(y.quantile(0.99)), 1),
        "target_max": int(y.max()),
        "target_skewness": round(float(y.skew()), 4),
        "zero_reaction_reports": int((y == 0).sum()),
    }
    return df, audit


def chronological_split(
    df: pd.DataFrame,
    val_start: str = "2025-01-01",
    test_start: str = "2025-04-01",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split reports chronologically by fda_dt into Train / Val / Test."""
    val_dt = pd.Timestamp(val_start)
    test_dt = pd.Timestamp(test_start)

    train_df = df[df["fda_dt"] < val_dt].copy()
    val_df = df[(df["fda_dt"] >= val_dt) & (df["fda_dt"] < test_dt)].copy()
    test_df = df[df["fda_dt"] >= test_dt].copy()

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError("One or more chronological splits are empty.")
    if train_df["fda_dt"].max() >= val_df["fda_dt"].min():
        raise ValueError("Train and validation dates overlap.")
    if val_df["fda_dt"].max() >= test_df["fda_dt"].min():
        raise ValueError("Validation and test dates overlap.")

    train_val_df = df[df["fda_dt"] < test_dt].copy()
    total_n = len(df)
    summary_rows = []
    for name, frame in (
        ("Train (<=2024Q4)", train_df),
        ("Validation (2025Q1)", val_df),
        ("Train+Val (<=2025Q1)", train_val_df),
        ("Test (2025Q2)", test_df),
        ("All Reports", df),
    ):
        y = frame["n_reactions"]
        summary_rows.append({
            "Split": name,
            "Min fda_dt": frame["fda_dt"].min().strftime("%Y-%m-%d"),
            "Max fda_dt": frame["fda_dt"].max().strftime("%Y-%m-%d"),
            "Reports": len(frame),
            "Share (%)": round(len(frame) / total_n * 100.0, 2),
            "Mean n_reactions": round(float(y.mean()), 4),
            "SD n_reactions": round(float(y.std()), 4),
            "Median": round(float(y.median()), 1),
            "IQR": f"{y.quantile(0.25):.1f} - {y.quantile(0.75):.1f}",
            "Max": int(y.max()),
        })
    return train_df, val_df, test_df, pd.DataFrame(summary_rows)


@dataclass
class RegressionFeaturePreprocessor:
    """Leakage-free feature transformer fit strictly on training data.

    Builds a full-rank float64 feature matrix excluding all REAC-derived columns.
    Supports toggling log1p count scaling and extended metadata/outcome features
    for systematic validation comparison.
    """

    top_n_countries: int = 15
    top_n_routes: int = 15
    use_log_counts: bool = True
    include_extended_features: bool = True

    age_median_: float = 60.0
    wt_lower_: float = 1.0
    wt_upper_: float = 250.0
    wt_median_: float = 70.0
    top_countries_: list[str] = field(default_factory=list)
    top_routes_: list[str] = field(default_factory=list)
    rpsr_tokens_: list[str] = field(default_factory=list)
    active_columns_: list[str] = field(default_factory=list)
    scaler_: StandardScaler = field(default_factory=StandardScaler)

    @staticmethod
    def _count_tokens(series: pd.Series) -> Counter:
        counts: Counter = Counter()
        for value in series.dropna():
            if isinstance(value, tuple):
                counts.update(value)
            else:
                counts.update(tok for tok in str(value).split(";") if tok)
        return counts

    @staticmethod
    def _token_sets(series: pd.Series) -> list[set[str]]:
        out: list[set[str]] = []
        for value in series.fillna(""):
            if not value:
                out.append(set())
            elif isinstance(value, tuple):
                out.append(set(value))
            else:
                out.append({tok for tok in str(value).split(";") if tok})
        return out

    def fit(self, df: pd.DataFrame) -> RegressionFeaturePreprocessor:
        age_clipped = df["age_years"].clip(*AGE_CLIP_BOUNDS)
        self.age_median_ = float(age_clipped.median())

        wt_valid = df["wt_kg"].dropna()
        self.wt_lower_ = float(wt_valid.quantile(0.001))
        self.wt_upper_ = float(wt_valid.quantile(0.999))
        wt_clipped = df["wt_kg"].clip(self.wt_lower_, self.wt_upper_)
        self.wt_median_ = float(wt_clipped.median())

        self.top_countries_ = (
            df["reporter_country"].dropna().value_counts().head(self.top_n_countries).index.tolist()
        )
        route_counts = self._count_tokens(df["route_codes"])
        self.top_routes_ = [tok for tok, _ in route_counts.most_common(self.top_n_routes)]
        rpsr_counts = self._count_tokens(df["rpsr_codes"])
        self.rpsr_tokens_ = [tok for tok, cnt in rpsr_counts.most_common() if cnt >= 25]

        raw_df = self._build_raw_frame(df)
        variances = raw_df.var(axis=0)
        self.active_columns_ = [col for col in raw_df.columns if float(variances[col]) > 1e-12]
        self.scaler_ = StandardScaler().fit(raw_df[self.active_columns_].to_numpy(dtype=np.float64))
        return self

    def _build_raw_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        cols: dict[str, np.ndarray] = {}

        age = df["age_years"].clip(*AGE_CLIP_BOUNDS)
        cols["age_missing"] = age.isna().to_numpy(dtype=np.float64)
        cols["age_years"] = age.fillna(self.age_median_).to_numpy(dtype=np.float64)

        wt = df["wt_kg"].clip(self.wt_lower_, self.wt_upper_)
        cols["wt_missing"] = wt.isna().to_numpy(dtype=np.float64)
        cols["wt_kg"] = wt.fillna(self.wt_median_).to_numpy(dtype=np.float64)

        core_counts = ("n_drugs", "n_suspect_drugs", "n_drug_rows", "n_route_codes")
        for col in core_counts:
            vals = df[col].fillna(0).clip(lower=0).to_numpy(dtype=np.float64)
            cols[f"{col}_log1p" if self.use_log_counts else col] = (
                np.log1p(vals) if self.use_log_counts else vals
            )

        # Full-rank reference omissions: sex=F, age_grp=Missing, occp_cod=CN
        sex = df["sex"].fillna("Missing")
        for val in ("M", "Missing"):
            cols[f"sex_{val}"] = (sex == val).to_numpy(dtype=np.float64)

        age_grp = df["age_grp"].fillna("Missing")
        for val in ("N", "I", "C", "T", "A", "E"):
            cols[f"age_grp_{val}"] = (age_grp == val).to_numpy(dtype=np.float64)

        occp = df["occp_cod"].fillna("Missing")
        for val in ("MD", "HP", "PH", "LW", "Missing"):
            cols[f"occp_{val}"] = (occp == val).to_numpy(dtype=np.float64)

        # Country reference omitted: top country (US)
        country = df["reporter_country"].fillna("Missing")
        for code in self.top_countries_[1:]:
            cols[f"country_{code}"] = (country == code).to_numpy(dtype=np.float64)
        cols["country_Other"] = (
            (~country.isin(self.top_countries_)) & (country != "Missing")
        ).to_numpy(dtype=np.float64)
        cols["country_Missing"] = (country == "Missing").to_numpy(dtype=np.float64)

        route_sets = self._token_sets(df["route_codes"])
        top_route_set = set(self.top_routes_)
        for tok in self.top_routes_:
            cols[f"route_{tok}"] = np.array([tok in s for s in route_sets], dtype=np.float64)
        cols["route_Other"] = np.array([bool(s - top_route_set) for s in route_sets], dtype=np.float64)

        rpsr_sets = self._token_sets(df["rpsr_codes"])
        for tok in self.rpsr_tokens_:
            cols[f"rpsr_{tok}"] = np.array([tok in s for s in rpsr_sets], dtype=np.float64)

        if self.include_extended_features:
            cols["is_followup_F"] = (df["i_f_code"].fillna("I") == "F").to_numpy(dtype=np.float64)
            n_outc = df["n_outcomes"].fillna(0).clip(lower=0).to_numpy(dtype=np.float64)
            cols["n_outcomes_log1p" if self.use_log_counts else "n_outcomes"] = (
                np.log1p(n_outc) if self.use_log_counts else n_outc
            )
            cols["has_outcome"] = (n_outc > 0).astype(np.float64)
            for oc in OUTCOME_COLUMNS:
                cols[oc] = (df[oc].fillna("False") == "True").to_numpy(dtype=np.float64)
            dow = df["fda_dt"].dt.dayofweek
            for d in range(1, 7):  # Reference: Monday (0)
                cols[f"fda_dow_{d}"] = (dow == d).to_numpy(dtype=np.float64)

        return pd.DataFrame(cols, index=df.index)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        raw_df = self._build_raw_frame(df)
        return self.scaler_.transform(raw_df[self.active_columns_].to_numpy(dtype=np.float64))


def get_feature_catalog() -> pd.DataFrame:
    """Return Section 9.3 feature table confirming non-circularity with REAC."""
    rows = [
        ("age_years", "Demographics", "Float (clipped [0, 120] + missing flag)",
         "Patient age from DEMO; independent of REAC count."),
        ("age_grp", "Demographics", "Categorical (one-hot vs Missing)",
         "FDA age group from DEMO; baseline demographic."),
        ("sex", "Demographics", "Categorical (one-hot vs F)",
         "Patient sex from DEMO; baseline demographic."),
        ("wt_kg (wt + wt_cod)", "Demographics", "Float (KG-standardized + missing flag)",
         "Patient weight converted to kg; baseline demographic."),
        ("n_drugs", "Drug Features", "Int (log1p + scaled)",
         "Distinct drug_seq count from DRUG; measures regimen size, not REAC."),
        ("n_suspect_drugs", "Drug Features", "Int (log1p + scaled)",
         "Distinct PS/SS sequences from DRUG; drug attribution, not REAC."),
        ("n_drug_rows", "Drug Features", "Int (log1p + scaled)",
         "Source DRUG rows per report; drug detail volume, not REAC."),
        ("n_route_codes", "Drug Features", "Int (log1p + scaled)",
         "Distinct administration routes from DRUG; delivery complexity, not REAC."),
        ("route_codes", "Drug Features", "Tuple -> multi-hot (top 15 exact tokens + Other)",
         "Administration pathways from DRUG; delivery route, not REAC."),
        ("occp_cod", "Report Metadata", "Categorical (one-hot vs CN)",
         "Submitter occupation from DEMO; reporter profile, not REAC."),
        ("reporter_country", "Report Metadata", "Categorical (top 15 one-hot vs US + Other)",
         "Reporter country from DEMO; geographic origin, not REAC."),
        ("rpsr_codes", "Report Metadata", "Tuple -> multi-hot (HP, CSM, FGN)",
         "Report source codes from RPSR; administrative channel, not REAC."),
        ("i_f_code", "Report Metadata", "Binary (Follow-up F vs Initial I)",
         "Follow-up reports accumulate additional case detail over time; from DEMO."),
        ("fda_dt (day of week)", "Report Metadata", "Categorical (Tue-Sun vs Mon)",
         "Batch-processing weekday effect from DEMO; calendar month omitted across 1-yr split."),
        ("has_outcome, n_outcomes, outc_*", "Outcome Features", "Binary + log1p count (OUTC)",
         "Derived from OUTC table (clinical severity & documentation), strictly separate from REAC."),
    ]
    return pd.DataFrame(
        rows,
        columns=["Feature", "Category", "Data Type & Encoding", "Non-Circularity Confirmation"],
    )


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute primary (RMSE) and secondary regression metrics."""
    y_pred_nonneg = np.clip(y_pred, 0.0, None)
    rmsle = float(
        np.sqrt(np.mean((np.log1p(y_true) - np.log1p(y_pred_nonneg)) ** 2))
    )
    return {
        "RMSE": float(root_mean_squared_error(y_true, y_pred_nonneg)),
        "MAE": float(mean_absolute_error(y_true, y_pred_nonneg)),
        "R2": float(r2_score(y_true, y_pred_nonneg)),
        "MedAE": float(median_absolute_error(y_true, y_pred_nonneg)),
        "RMSLE": rmsle,
    }


def evaluate_baseline(
    y_train: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
    y_train_val: np.ndarray,
) -> tuple[dict[str, float], dict[str, float], float, float]:
    """Evaluate training-mean baseline on chronological validation and test splits."""
    dummy_val = DummyRegressor(strategy="mean").fit(np.zeros((len(y_train), 1)), y_train)
    val_pred = dummy_val.predict(np.zeros((len(y_val), 1)))
    val_metrics = compute_regression_metrics(y_val, val_pred)

    dummy_test = DummyRegressor(strategy="mean").fit(np.zeros((len(y_train_val), 1)), y_train_val)
    test_pred = dummy_test.predict(np.zeros((len(y_test), 1)))
    test_metrics = compute_regression_metrics(y_test, test_pred)

    return val_metrics, test_metrics, float(y_train.mean()), float(y_train_val.mean())


def _predict_count_space(
    model: Any,
    X: np.ndarray,
    target_transform: str,
    smear: float = 1.0,
) -> np.ndarray:
    """Predict in non-negative reaction-count space, inverting log1p if used."""
    raw_pred = model.predict(X)
    if target_transform == "log1p":
        return np.clip(np.exp(np.clip(raw_pred, -20.0, 12.0)) * smear - 1.0, 0.0, None)
    return np.clip(raw_pred, 0.0, None)


def _fit_and_predict_variant(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_eval: np.ndarray,
    target_transform: str,
    alpha: float,
) -> tuple[Any, np.ndarray, float]:
    """Fit OLS or Ridge on raw or log1p(y) and return predictions in count space."""
    y_fit = np.log1p(y_tr) if target_transform == "log1p" else y_tr
    if alpha == 0.0:
        model: Any = LinearRegression().fit(X_tr, y_fit)
    else:
        model = Ridge(alpha=alpha).fit(X_tr, y_fit)

    smear = 1.0
    if target_transform == "log1p":
        resid = np.clip(y_fit - model.predict(X_tr), -20.0, 20.0)
        smear = float(np.mean(np.exp(resid)))
    preds = _predict_count_space(model, X_eval, target_transform, smear)
    return model, preds, smear


def tune_linear_regression_chronological(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compare feature sets, count transforms, target transforms, and L2 alpha on 2025Q1."""
    y_tr = train_df["n_reactions"].to_numpy(dtype=np.float64)
    y_va = val_df["n_reactions"].to_numpy(dtype=np.float64)

    records = []
    # 1. Core vs Extended + log_counts vs raw_counts + raw vs log1p target
    feature_configs = [
        ("Core (Sec 2.3)", False, True),
        ("Extended (Sec 9.3)", True, False),
        ("Extended (Sec 9.3)", True, True),
    ]
    for feat_label, ext_flag, log_cnt in feature_configs:
        prep = RegressionFeaturePreprocessor(
            use_log_counts=log_cnt, include_extended_features=ext_flag
        ).fit(train_df)
        X_tr = prep.transform(train_df)
        X_va = prep.transform(val_df)

        target_options = ["raw", "log1p"] if log_cnt else ["raw"]
        alpha_options = [0.0, 10.0, 100.0, 1000.0] if (ext_flag and log_cnt) else [0.0]
        for tgt in target_options:
            for alpha in alpha_options:
                if tgt == "log1p" and alpha > 0.0:
                    continue
                _, preds, _ = _fit_and_predict_variant(X_tr, y_tr, X_va, tgt, alpha)
                metrics = compute_regression_metrics(y_va, preds)
                records.append({
                    "Feature Set": feat_label,
                    "include_extended": ext_flag,
                    "Count Transform": "log1p" if log_cnt else "raw",
                    "use_log_counts": log_cnt,
                    "Target Transform": tgt,
                    "Alpha": alpha,
                    "Algorithm": "OLS (LinearRegression)" if alpha == 0.0 else f"Ridge (alpha={alpha:g})",
                    **{f"Val {k}": round(v, 5) for k, v in metrics.items()},
                })

    tuning_df = pd.DataFrame(records).sort_values("Val RMSE", ascending=True).reset_index(drop=True)
    best_row = tuning_df.iloc[0]
    best_cfg = {
        "feature_set": str(best_row["Feature Set"]),
        "include_extended": bool(best_row["include_extended"]),
        "use_log_counts": bool(best_row["use_log_counts"]),
        "target_transform": str(best_row["Target Transform"]),
        "alpha": float(best_row["Alpha"]),
        "algorithm": str(best_row["Algorithm"]),
        "val_rmse": float(best_row["Val RMSE"]),
        "val_mae": float(best_row["Val MAE"]),
        "val_r2": float(best_row["Val R2"]),
        "val_medae": float(best_row["Val MedAE"]),
        "val_rmsle": float(best_row["Val RMSLE"]),
    }
    return tuning_df, best_cfg


def evaluate_final_linear_regression(
    train_val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    best_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Fit selected Linear Regression on Train+Val (<=2025Q1) and evaluate on 2025Q2."""
    prep = RegressionFeaturePreprocessor(
        use_log_counts=best_cfg["use_log_counts"],
        include_extended_features=best_cfg["include_extended"],
    ).fit(train_val_df)
    X_tv = prep.transform(train_val_df)
    y_tv = train_val_df["n_reactions"].to_numpy(dtype=np.float64)

    X_test = prep.transform(test_df)
    y_test = test_df["n_reactions"].to_numpy(dtype=np.float64)

    model, y_tv_pred, smear = _fit_and_predict_variant(
        X_tv, y_tv, X_tv, best_cfg["target_transform"], best_cfg["alpha"]
    )
    _, y_test_pred, _ = _fit_and_predict_variant(
        X_tv, y_tv, X_test, best_cfg["target_transform"], best_cfg["alpha"]
    )

    train_metrics = compute_regression_metrics(y_tv, y_tv_pred)
    test_metrics = compute_regression_metrics(y_test, y_test_pred)

    return {
        "preprocessor": prep,
        "model": model,
        "smear": smear,
        "X_test": X_test,
        "y_test": y_test,
        "y_test_pred": y_test_pred,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "n_features": len(prep.active_columns_),
    }


def compute_feature_importance(
    model: Any,
    preprocessor: RegressionFeaturePreprocessor,
    X_test: np.ndarray,
    y_test: np.ndarray,
    target_transform: str,
    smear: float = 1.0,
    sample_size: int = 50000,
    n_repeats: int = 3,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute standardized regression coefficients and grouped permutation RMSE drop."""
    coef_df = pd.DataFrame({
        "Encoded Feature": preprocessor.active_columns_,
        "Std Coefficient": model.coef_,
        "Abs Std Coefficient": np.abs(model.coef_),
    }).sort_values("Abs Std Coefficient", ascending=False).reset_index(drop=True)

    # Group encoded columns back to source predictors for clean permutation importance
    groups: dict[str, list[int]] = {}
    for idx, col in enumerate(preprocessor.active_columns_):
        if col.startswith(("age_years", "age_missing")):
            grp = "age_years"
        elif col.startswith("age_grp_"):
            grp = "age_grp"
        elif col.startswith("sex_"):
            grp = "sex"
        elif col.startswith(("wt_kg", "wt_missing")):
            grp = "wt_kg"
        elif col.startswith("n_drugs"):
            grp = "n_drugs"
        elif col.startswith("n_suspect_drugs"):
            grp = "n_suspect_drugs"
        elif col.startswith("n_drug_rows"):
            grp = "n_drug_rows"
        elif col.startswith("n_route_codes"):
            grp = "n_route_codes"
        elif col.startswith("route_"):
            grp = "route_codes"
        elif col.startswith("occp_"):
            grp = "occp_cod"
        elif col.startswith("country_"):
            grp = "reporter_country"
        elif col.startswith("rpsr_"):
            grp = "rpsr_codes"
        elif col == "is_followup_F":
            grp = "i_f_code"
        elif col.startswith(("n_outcomes", "has_outcome", "outc_")):
            grp = "outcome_features (OUTC)"
        elif col.startswith("fda_dow_"):
            grp = "fda_dt (day of week)"
        else:
            grp = col
        groups.setdefault(grp, []).append(idx)

    rng = np.random.default_rng(seed)
    pos = np.sort(rng.choice(len(X_test), size=min(sample_size, len(X_test)), replace=False))
    X_sub = X_test[pos].copy()
    y_sub = y_test[pos]

    base_pred = _predict_count_space(model, X_sub, target_transform, smear)
    base_rmse = float(root_mean_squared_error(y_sub, base_pred))

    perm_rows = []
    for grp_name, col_indices in groups.items():
        increases = []
        for _ in range(n_repeats):
            X_perm = X_sub.copy()
            perm_idx = rng.permutation(len(X_sub))
            X_perm[:, col_indices] = X_perm[perm_idx][:, col_indices]
            p_perm = _predict_count_space(model, X_perm, target_transform, smear)
            increases.append(float(root_mean_squared_error(y_sub, p_perm)) - base_rmse)
        perm_rows.append({
            "Source Feature Group": grp_name,
            "Encoded Columns": len(col_indices),
            "Base RMSE": round(base_rmse, 5),
            "Mean RMSE Increase": float(np.mean(increases)),
            "Std RMSE Increase": float(np.std(increases)),
        })

    perm_df = pd.DataFrame(perm_rows).sort_values("Mean RMSE Increase", ascending=False).reset_index(drop=True)
    return coef_df, perm_df


def analyze_regression_errors(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Slice RMSE, MAE, and residual bias across subgroups and inspect largest errors."""
    df = test_df.copy()
    df["y_true"] = y_true
    df["y_pred"] = y_pred
    df["residual"] = df["y_true"] - df["y_pred"]
    df["abs_error"] = np.abs(df["residual"])
    df["sq_error"] = df["residual"] ** 2

    df["occp_group"] = df["occp_cod"].fillna("Missing")
    top8 = ["US", "CA", "GB", "JP", "FR", "CN", "DE", "IT"]
    df["country_group"] = np.where(
        df["reporter_country"].isna(),
        "Missing",
        np.where(df["reporter_country"].isin(top8), df["reporter_country"], "Other"),
    )
    df["drug_band"] = pd.cut(
        df["n_drugs"],
        bins=[0, 1, 4, 9, 100000],
        labels=["1", "2-4", "5-9", "10+"],
    ).astype("string").fillna("Missing")
    df["reaction_band"] = pd.cut(
        df["y_true"],
        bins=[-0.1, 1.5, 4.5, 9.5, 10000],
        labels=["0-1", "2-4", "5-9", "10+"],
    ).astype("string")
    df["if_group"] = df["i_f_code"].fillna("Missing")

    orders = {
        "occp_group": ["CN", "HP", "MD", "PH", "LW", "Missing"],
        "country_group": ["US", "CA", "GB", "JP", "FR", "CN", "DE", "IT", "Other", "Missing"],
        "drug_band": ["1", "2-4", "5-9", "10+", "Missing"],
        "reaction_band": ["0-1", "2-4", "5-9", "10+"],
        "if_group": ["I", "F", "Missing"],
    }

    rows = []
    for dim_name, col in (
        ("Reporter Occupation", "occp_group"),
        ("Reporter Country", "country_group"),
        ("Drug Count Band", "drug_band"),
        ("Actual Reaction Band", "reaction_band"),
        ("Report Type (I/F)", "if_group"),
    ):
        cats = [v for v in orders[col] if v in set(df[col].astype(str))]
        ordered_col = pd.Categorical(df[col].astype(str), categories=cats, ordered=True)
        for val, grp in df.groupby(ordered_col, sort=True, observed=True):
            rows.append({
                "Dimension": dim_name,
                "Subgroup": str(val),
                "Reports": len(grp),
                "Mean Actual": round(float(grp["y_true"].mean()), 3),
                "Mean Predicted": round(float(grp["y_pred"].mean()), 3),
                "Mean Bias (Actual-Pred)": round(float(grp["residual"].mean()), 3),
                "MAE": round(float(grp["abs_error"].mean()), 3),
                "RMSE": round(float(np.sqrt(grp["sq_error"].mean())), 3),
            })

    subgroup_df = pd.DataFrame(rows)

    top_cols = [
        "primaryid",
        "fda_dt",
        "reporter_country",
        "occp_cod",
        "i_f_code",
        "n_drugs",
        "n_drug_rows",
        "n_outcomes",
        "y_true",
        "y_pred",
        "residual",
        "abs_error",
    ]
    top_errors = df.nlargest(25, "abs_error")[top_cols].copy()
    top_errors["fda_dt"] = top_errors["fda_dt"].dt.strftime("%Y-%m-%d")
    top_errors["y_pred"] = top_errors["y_pred"].round(2)
    top_errors["residual"] = top_errors["residual"].round(2)
    top_errors["abs_error"] = top_errors["abs_error"].round(2)
    return subgroup_df, top_errors


# ==============================================================================
# Plotting Functions
# ==============================================================================


def plot_tuning_and_distribution(
    y_all: np.ndarray,
    tuning_df: pd.DataFrame,
    output_path: Path,
) -> plt.Figure:
    """Plot skewed n_reactions distribution alongside validation RMSE & MAE."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=180)

    # Panel A: Target distribution (capped visually at 25+ for readability)
    capped = np.minimum(y_all, 25)
    bins = np.arange(-0.5, 26.5, 1.0)
    axes[0].hist(capped, bins=bins, color=MAROON, alpha=0.88, edgecolor="white")
    axes[0].axvline(float(np.mean(y_all)), color=AMBER, ls="--", lw=2, label=f"Mean = {np.mean(y_all):.2f}")
    axes[0].axvline(float(np.median(y_all)), color=TEAL, ls="-.", lw=2, label=f"Median = {np.median(y_all):.1f}")
    axes[0].set_title("Distribution of Distinct Reactions per Report (25+ Capped)", fontweight="bold")
    axes[0].set_xlabel("Distinct Reactions (n_reactions)")
    axes[0].set_ylabel("Report Count")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    # Panel B: Chronological validation RMSE & MAE across model variants
    labels = [
        f"{r['Feature Set'].split()[0]} | {r['Count Transform']} cnt | {r['Target Transform']} tgt | "
        + ("OLS" if r["Alpha"] == 0.0 else f"Ridge({int(r['Alpha'])})")
        for _, r in tuning_df.iterrows()
    ]
    y_pos = np.arange(len(tuning_df))
    h = 0.36
    axes[1].barh(y_pos - h / 2, tuning_df["Val RMSE"], height=h, color=MAROON, label="Val RMSE")
    axes[1].barh(y_pos + h / 2, tuning_df["Val MAE"], height=h, color=TEAL, label="Val MAE")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(labels, fontsize=8.5)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0.0, float(tuning_df["Val RMSE"].max()) * 1.15)
    axes[1].set_xlabel("Validation Error (Reaction Count Units)")
    axes[1].set_title("Chronological Validation Error (2025Q1, N = 363,614)", fontweight="bold")
    axes[1].grid(axis="x", alpha=0.3)
    axes[1].legend(loc="lower right", fontsize=8.5)

    fig.suptitle("Target Skewness and Linear Regression Validation Selection", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    return fig


def plot_evaluation_diagnostics(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    metrics: dict[str, float],
    output_path: Path,
) -> plt.Figure:
    """Create 2x2 diagnostic panel: Actual vs Pred hexbin, Residuals, Residual Hist, Calibration."""
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 10), dpi=180)

    # 1. Actual vs Predicted (clipped at 50 for readable view, full stats in legend)
    ax0 = axes[0, 0]
    mask50 = (y_test <= 50) & (y_pred <= 50)
    hb = ax0.hexbin(
        y_pred[mask50], y_test[mask50], gridsize=45, bins="log", cmap="YlOrRd", mincnt=1
    )
    ax0.plot([0, 50], [0, 50], color=SLATE, ls="--", lw=1.8, label="Perfect Prediction (y = x)")
    fig.colorbar(hb, ax=ax0, label="log10(Reports)")
    ax0.set_title(f"Actual vs. Predicted (Test R2 = {metrics['R2']:.4f})", fontweight="bold")
    ax0.set_xlabel("Predicted n_reactions")
    ax0.set_ylabel("Actual n_reactions")
    ax0.legend(loc="upper left")
    ax0.grid(alpha=0.25)

    # 2. Residuals vs Predicted
    ax1 = axes[0, 1]
    residuals = y_test - y_pred
    hb2 = ax1.hexbin(
        y_pred[mask50], np.clip(residuals[mask50], -30, 40), gridsize=45, bins="log", cmap="Blues", mincnt=1
    )
    ax1.axhline(0.0, color=MAROON, ls="--", lw=1.8, label="Zero Residual")
    fig.colorbar(hb2, ax=ax1, label="log10(Reports)")
    ax1.set_title("Residuals (Actual - Predicted) vs. Predicted", fontweight="bold")
    ax1.set_xlabel("Predicted n_reactions")
    ax1.set_ylabel("Residual (clipped to [-30, 40])")
    ax1.legend(loc="upper right")
    ax1.grid(alpha=0.25)

    # 3. Residual distribution
    ax2 = axes[1, 0]
    ax2.hist(np.clip(residuals, -15, 25), bins=41, color=TEAL, alpha=0.85, edgecolor="white")
    ax2.axvline(0.0, color=MAROON, ls="--", lw=1.8, label="Zero Error")
    ax2.axvline(float(np.mean(residuals)), color=AMBER, ls="-.", lw=1.8, label=f"Mean = {np.mean(residuals):.3f}")
    ax2.set_title(f"Residual Distribution (RMSE = {metrics['RMSE']:.3f}, MAE = {metrics['MAE']:.3f})", fontweight="bold")
    ax2.set_xlabel("Residual (Actual - Predicted, clipped [-15, 25])")
    ax2.set_ylabel("Report Count")
    ax2.legend()
    ax2.grid(alpha=0.3)

    # 4. Decile calibration plot (Predicted deciles vs mean actual)
    ax3 = axes[1, 1]
    deciles = pd.qcut(y_pred, q=10, labels=False, duplicates="drop")
    cal_df = pd.DataFrame({"decile": deciles, "y_true": y_test, "y_pred": y_pred}).groupby("decile").mean()
    ax3.plot(cal_df["y_pred"], cal_df["y_true"], marker="o", color=MAROON, lw=2.2, label="Observed Mean by Pred Decile")
    lim = max(float(cal_df["y_pred"].max()), float(cal_df["y_true"].max())) * 1.05
    ax3.plot([0, lim], [0, lim], color=GRAY, ls="--", lw=1.4, label="Ideal Calibration (y = x)")
    ax3.set_title("Decile Calibration: Mean Predicted vs. Mean Actual", fontweight="bold")
    ax3.set_xlabel("Mean Predicted n_reactions")
    ax3.set_ylabel("Mean Actual n_reactions")
    ax3.legend(loc="upper left")
    ax3.grid(alpha=0.3)

    fig.suptitle(
        "Linear Regression Held-Out Test Diagnostics (2025Q2, N = 392,899)",
        fontsize=14, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    return fig


def plot_feature_importance(
    coef_df: pd.DataFrame,
    perm_df: pd.DataFrame,
    output_path: Path,
    target_transform: str = "log1p",
) -> plt.Figure:
    """Plot top 15 standardized coefficients and grouped permutation RMSE increase."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=180)

    # Left: Top 15 standardized coefficients (preserving sign)
    top_c = coef_df.head(15).iloc[::-1]
    colors_c = [MAROON if v >= 0 else TEAL for v in top_c["Std Coefficient"]]
    axes[0].barh(top_c["Encoded Feature"], top_c["Std Coefficient"], color=colors_c, alpha=0.9)
    axes[0].axvline(0.0, color="black", lw=0.9)
    c_min, c_max = float(top_c["Std Coefficient"].min()), float(top_c["Std Coefficient"].max())
    axes[0].set_xlim(min(-0.35, c_min * 1.25), c_max * 1.22)
    for idx, (_, row) in enumerate(top_c.iterrows()):
        v = row["Std Coefficient"]
        offset = 0.012 if v >= 0 else -0.012
        ha = "left" if v >= 0 else "right"
        axes[0].text(v + offset, idx, f"{v:+.3f}", va="center", ha=ha, fontsize=8)
    tgt_label = "log(1+y) Scale" if target_transform == "log1p" else "Count Scale"
    axes[0].set_title(f"Top 15 Standardized OLS Coefficients ({tgt_label})", fontweight="bold")
    axes[0].set_xlabel(f"Standardized Effect per 1 SD ({tgt_label})")
    axes[0].grid(axis="x", alpha=0.3)

    # Right: Grouped permutation RMSE increase
    ordered_p = perm_df.sort_values("Mean RMSE Increase", ascending=True)
    p_colors = [MAROON if v > 0.05 else (TEAL if v > 0 else GRAY) for v in ordered_p["Mean RMSE Increase"]]
    axes[1].barh(
        ordered_p["Source Feature Group"],
        ordered_p["Mean RMSE Increase"],
        xerr=ordered_p["Std RMSE Increase"],
        color=p_colors,
        alpha=0.9,
        capsize=3,
    )
    axes[1].axvline(0.0, color="black", lw=0.8)
    min_ext = min(0.0, float((ordered_p["Mean RMSE Increase"] - ordered_p["Std RMSE Increase"]).min()))
    max_ext = float((ordered_p["Mean RMSE Increase"] + ordered_p["Std RMSE Increase"]).max())
    span = max_ext - min_ext
    axes[1].set_xlim(min_ext - (span * 0.14 if min_ext < 0 else 0.0), max_ext + span * 0.18)
    for idx, (_, row) in enumerate(ordered_p.iterrows()):
        val = row["Mean RMSE Increase"]
        err = row["Std RMSE Increase"]
        if val >= 0:
            axes[1].text(val + err + span * 0.015, idx, f"{val:.4f}", va="center", ha="left", fontsize=8)
        else:
            axes[1].text(val - err - span * 0.015, idx, f"{val:.4f}", va="center", ha="right", fontsize=8)
    axes[1].set_title("Permutation Importance (Test Sample, N = 50,000)", fontweight="bold")
    axes[1].set_xlabel("Mean Increase in RMSE When Permuted")
    axes[1].grid(axis="x", alpha=0.3)

    fig.suptitle("Linear Regression Feature Importance (Coefficients vs. Permutation RMSE)", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    return fig


def plot_error_analysis(subgroup_df: pd.DataFrame, output_path: Path) -> plt.Figure:
    """Plot RMSE and MAE across drug bands, actual reaction bands, occupation, and country."""
    dims = ["Drug Count Band", "Actual Reaction Band", "Reporter Occupation", "Reporter Country"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), dpi=180)
    for ax, dim in zip(axes.flat, dims):
        sub = subgroup_df[subgroup_df["Dimension"] == dim].copy()
        x = np.arange(len(sub))
        w = 0.36
        ax.bar(x - w / 2, sub["RMSE"], width=w, color=MAROON, label="RMSE")
        ax.bar(x + w / 2, sub["MAE"], width=w, color=TEAL, label="MAE")
        ax.set_xticks(x)
        ax.set_xticklabels(sub["Subgroup"], rotation=25, ha="right")
        ax.set_ylabel("Error (Reaction Count Units)")
        ax.set_title(f"Error Breakdown by {dim}", fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8.5)

    fig.suptitle("Linear Regression Error Analysis on Held-Out 2025Q2 Test Set", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    return fig


# ==============================================================================
# Main Pipeline
# ==============================================================================


def run_regression_pipeline(
    data_path: str | Path = "exports/views/REPORT_ANALYSIS.csv",
    figs_dir: str | Path = "Vu/figs",
    tables_dir: str | Path = "Vu/tables/linear_regression",
) -> dict[str, Any]:
    """Execute the full Section 9 Linear Regression pipeline and save artifacts."""
    figs_path = Path(figs_dir)
    tables_path = Path(tables_dir)
    figs_path.mkdir(parents=True, exist_ok=True)
    tables_path.mkdir(parents=True, exist_ok=True)

    print(f"[1/7] Loading full regression cohort from {data_path}...")
    df, audit = load_regression_data(data_path)
    print(
        f"      Modeled={audit['modeled_reports']:,}, Mean={audit['target_mean']}, "
        f"SD={audit['target_std']}, Median={audit['target_median']}, Skew={audit['target_skewness']}"
    )

    print("[2/7] Creating chronological train / validation / test splits (by fda_dt)...")
    train_df, val_df, test_df, split_summary = chronological_split(df)
    train_val_df = df[df["fda_dt"] < pd.Timestamp("2025-04-01")].copy()
    split_summary.to_csv(tables_path / "lr_split_summary.csv", index=False)

    feature_catalog = get_feature_catalog()
    feature_catalog.to_csv(tables_path / "lr_feature_catalog.csv", index=False)

    print("[3/7] Evaluating training-mean baseline...")
    base_val, base_test, tr_mean, tv_mean = evaluate_baseline(
        train_df["n_reactions"].to_numpy(),
        val_df["n_reactions"].to_numpy(),
        test_df["n_reactions"].to_numpy(),
        train_val_df["n_reactions"].to_numpy(),
    )

    print("[4/7] Tuning Linear Regression variants on chronological 2025Q1 validation set...")
    tuning_df, best_cfg = tune_linear_regression_chronological(train_df, val_df)
    tuning_df.to_csv(tables_path / "lr_tuning_results.csv", index=False)
    print(
        f"      Best config: {best_cfg['algorithm']} | {best_cfg['feature_set']} | "
        f"counts={'log1p' if best_cfg['use_log_counts'] else 'raw'} | "
        f"target={best_cfg['target_transform']} (Val RMSE={best_cfg['val_rmse']:.4f}, R2={best_cfg['val_r2']:.4f})"
    )
    fig_tune = plot_tuning_and_distribution(
        df["n_reactions"].to_numpy(),
        tuning_df,
        figs_path / "lr_tuning_and_target_dist.png",
    )
    plt.close(fig_tune)

    print("[5/7] Fitting final Linear Regression on <=2025Q1 and evaluating on 2025Q2 test set...")
    final_res = evaluate_final_linear_regression(train_val_df, test_df, best_cfg)

    comparison_df = pd.DataFrame([
        {
            "Model": f"Baseline (Train Mean = {tr_mean:.2f})",
            "Split": "Validation (2025Q1)",
            **{k: round(v, 5) for k, v in base_val.items()},
        },
        {
            "Model": f"Baseline (Train+Val Mean = {tv_mean:.2f})",
            "Split": "Test (2025Q2)",
            **{k: round(v, 5) for k, v in base_test.items()},
        },
        {
            "Model": f"Model 1 - {best_cfg['algorithm']}",
            "Split": "Train+Val (<=2025Q1)",
            **{k: round(v, 5) for k, v in final_res["train_metrics"].items()},
        },
        {
            "Model": f"Model 1 - {best_cfg['algorithm']}",
            "Split": "Validation (2025Q1)",
            "RMSE": round(best_cfg["val_rmse"], 5),
            "MAE": round(best_cfg["val_mae"], 5),
            "R2": round(best_cfg["val_r2"], 5),
            "MedAE": round(best_cfg["val_medae"], 5),
            "RMSLE": round(best_cfg["val_rmsle"], 5),
        },
        {
            "Model": f"Model 1 - {best_cfg['algorithm']}",
            "Split": "Test (2025Q2)",
            **{k: round(v, 5) for k, v in final_res["test_metrics"].items()},
        },
    ])
    comparison_df.to_csv(tables_path / "lr_model_comparison.csv", index=False)

    fig_eval = plot_evaluation_diagnostics(
        final_res["y_test"],
        final_res["y_test_pred"],
        final_res["test_metrics"],
        figs_path / "lr_evaluation_diagnostics.png",
    )
    plt.close(fig_eval)

    print("[6/7] Computing standardized coefficients and grouped permutation importance...")
    coef_df, perm_df = compute_feature_importance(
        final_res["model"],
        final_res["preprocessor"],
        final_res["X_test"],
        final_res["y_test"],
        best_cfg["target_transform"],
        smear=final_res["smear"],
    )
    coef_df.to_csv(tables_path / "lr_coefficients.csv", index=False)
    perm_df.to_csv(tables_path / "lr_feature_importance.csv", index=False)
    fig_imp = plot_feature_importance(
        coef_df, perm_df, figs_path / "lr_feature_importance.png",
        target_transform=best_cfg["target_transform"],
    )
    plt.close(fig_imp)

    print("[7/7] Running subgroup and top-residual error analysis...")
    subgroup_df, top_errors_df = analyze_regression_errors(
        test_df, final_res["y_test"], final_res["y_test_pred"]
    )
    subgroup_df.to_csv(tables_path / "lr_error_by_subgroup.csv", index=False)
    top_errors_df.to_csv(tables_path / "lr_top_residuals.csv", index=False)
    fig_err = plot_error_analysis(subgroup_df, figs_path / "lr_error_analysis.png")
    plt.close(fig_err)

    print("\nLinear Regression pipeline complete!")
    print(
        f"Test RMSE: {final_res['test_metrics']['RMSE']:.4f} | "
        f"Test MAE: {final_res['test_metrics']['MAE']:.4f} | "
        f"Test R2: {final_res['test_metrics']['R2']:.4f} | "
        f"Active features: {final_res['n_features']}"
    )
    return {
        "audit": audit,
        "split_summary": split_summary,
        "feature_catalog": feature_catalog,
        "tuning_results": tuning_df,
        "best_config": best_cfg,
        "comparison": comparison_df,
        "coefficients": coef_df,
        "feature_importance": perm_df,
        "error_by_subgroup": subgroup_df,
        "top_residuals": top_errors_df,
        "n_features": final_res["n_features"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Section 9 Linear Regression Pipeline")
    parser.add_argument("--data", default="exports/views/REPORT_ANALYSIS.csv")
    parser.add_argument("--figs", default="Vu/figs")
    parser.add_argument("--tables", default="Vu/tables/linear_regression")
    args = parser.parse_args()
    run_regression_pipeline(data_path=args.data, figs_dir=args.figs, tables_dir=args.tables)
