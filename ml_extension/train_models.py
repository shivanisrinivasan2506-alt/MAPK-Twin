"""Train and evaluate per-drug ML regressors for GDSC2 LN_IC50.

Run after `python -m ml_extension.prepare_dataset`:
    python -m ml_extension.train_models --min-models 40

The ML model is separate from the Boolean digital twin. It learns from cell-line
mutation profiles and measured GDSC2 drug responses; it is not trained on TCGA
patients or on Boolean-model-generated labels.
"""
from __future__ import annotations

import argparse
import json
import re
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE = Path(__file__).resolve().parent
PROCESSED = BASE / "data" / "processed"
RESULTS = BASE / "results"
MODELS = BASE / "models"


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:70] or "drug"


def build_preprocessor(numeric_cols: list[str], categorical_cols: list[str], scale: bool) -> ColumnTransformer:
    numeric_steps = [("imputer", SimpleImputer(strategy="constant", fill_value=0))]
    if scale:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipe = Pipeline(numeric_steps)
    transformers = [("numeric", numeric_pipe, numeric_cols)]
    if categorical_cols:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])
        transformers.append(("categorical", cat_pipe, categorical_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    rho = spearmanr(y_true, y_pred).statistic if len(np.unique(y_pred)) > 1 and len(np.unique(y_true)) > 1 else np.nan
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else np.nan,
        "spearman_rho": float(rho) if pd.notna(rho) else np.nan,
    }


def train_one_drug(df: pd.DataFrame, drug: str, min_models: int, test_size: float, seed: int) -> tuple[dict | None, list[dict]]:
    subset = df[df["drug_name"].astype(str) == drug].copy()
    subset["ln_ic50"] = pd.to_numeric(subset["ln_ic50"], errors="coerce")
    subset = subset.dropna(subset=["ln_ic50", "model_id"]).drop_duplicates("model_id")
    n = len(subset)
    if n < min_models:
        print(f"[skip] {drug}: only {n} matched cell lines (minimum {min_models}).")
        return None, []

    numeric_cols = [c for c in subset.columns if c.startswith(("mut_", "variant_"))] + ["n_panel_mutated_genes"]
    numeric_cols = [c for c in numeric_cols if c in subset.columns]
    categorical_cols = [c for c in ["cancer_type", "tissue"] if c in subset.columns and subset[c].nunique(dropna=True) > 1]
    if not numeric_cols:
        print(f"[skip] {drug}: no mutation features found.")
        return None, []

    feature_cols = numeric_cols + categorical_cols
    X = subset[feature_cols].copy()
    y = subset["ln_ic50"].to_numpy(dtype=float)
    model_ids = subset["model_id"].astype(str).to_numpy()
    groups = subset["split_group"].fillna("").astype(str).to_numpy() if "split_group" in subset.columns else model_ids.copy()
    # Use donor/patient-level grouping when available to avoid related cell models
    # leaking across train/test. Otherwise each Sanger model ID is its own group.
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    groups_train = groups[train_idx]
    n_train_groups = len(np.unique(groups_train))
    if n_train_groups < 3:
        print(f"[skip] {drug}: only {n_train_groups} independent split groups in training partition.")
        return None, []
    cv = GroupKFold(n_splits=min(5, n_train_groups))

    baseline = Pipeline([
        ("prep", build_preprocessor(numeric_cols, categorical_cols, scale=False)),
        ("reg", DummyRegressor(strategy="median")),
    ])
    baseline_cv = -cross_val_score(baseline, X_train, y_train, groups=groups_train, cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1).mean()
    baseline.fit(X_train, y_train)
    baseline_test = evaluate(y_test, baseline.predict(X_test))

    ridge = Pipeline([
        ("prep", build_preprocessor(numeric_cols, categorical_cols, scale=True)),
        ("reg", Ridge()),
    ])
    ridge_search = GridSearchCV(
        ridge, {"reg__alpha": [0.1, 1.0, 10.0, 100.0]},
        scoring="neg_mean_absolute_error", cv=cv, n_jobs=-1, refit=True,
    )
    ridge_search.fit(X_train, y_train, groups=groups_train)

    rf = Pipeline([
        ("prep", build_preprocessor(numeric_cols, categorical_cols, scale=False)),
        ("reg", RandomForestRegressor(random_state=seed, n_jobs=1)),
    ])
    rf_search = GridSearchCV(
        rf,
        {
            "reg__n_estimators": [250],
            "reg__max_features": ["sqrt", 0.8],
            "reg__min_samples_leaf": [2, 4],
            "reg__max_depth": [None, 8],
        },
        scoring="neg_mean_absolute_error", cv=cv, n_jobs=-1, refit=True,
    )
    rf_search.fit(X_train, y_train, groups=groups_train)

    candidates = [
        ("Ridge", ridge_search.best_estimator_, -float(ridge_search.best_score_), ridge_search.best_params_),
        ("RandomForest", rf_search.best_estimator_, -float(rf_search.best_score_), rf_search.best_params_),
    ]
    best_name, best_estimator, best_cv_mae, best_params = min(candidates, key=lambda x: x[2])
    # Compare both trained models on the untouched test split as well.
    model_metrics = []
    for name, estimator, cv_mae, params in candidates:
        pred = estimator.predict(X_test)
        metrics = evaluate(y_test, pred)
        model_metrics.append({
            "drug_name": drug, "model": name, "n_models": n,
            "cv_mae": cv_mae, "test_mae": metrics["mae"], "test_rmse": metrics["rmse"],
            "test_r2": metrics["r2"], "test_spearman_rho": metrics["spearman_rho"],
            "best_params": json.dumps(params, sort_keys=True),
            "baseline_cv_mae": float(baseline_cv), "baseline_test_mae": baseline_test["mae"],
        })

    selected = next(item for item in candidates if item[0] == best_name)
    best_test_pred = selected[1].predict(X_test)
    best_test_metrics = evaluate(y_test, best_test_pred)

    # Save test-set predictions for transparent reporting.
    pred_df = pd.DataFrame({
        "model_id": model_ids[test_idx],
        "cell_line_name": subset.iloc[test_idx].get("cell_line_name", pd.Series([""] * len(test_idx))).astype(str).to_numpy(),
        "drug_name": drug,
        "observed_ln_ic50": y_test,
        "predicted_ln_ic50": best_test_pred,
        "absolute_error": np.abs(y_test - best_test_pred),
    })
    RESULTS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    drug_slug = slug(drug)
    pred_df.to_csv(RESULTS / f"{drug_slug}_test_predictions.csv", index=False)

    # Plot observed against held-out predictions (one plot per drug).
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(y_test, best_test_pred, alpha=0.75)
    low = float(min(np.min(y_test), np.min(best_test_pred)))
    high = float(max(np.max(y_test), np.max(best_test_pred)))
    ax.plot([low, high], [low, high], linestyle="--")
    ax.set_xlabel("Observed GDSC2 ln(IC50)")
    ax.set_ylabel("Predicted ln(IC50)")
    ax.set_title(f"{drug}: held-out test set ({best_name})")
    fig.tight_layout()
    fig.savefig(RESULTS / f"{drug_slug}_observed_vs_predicted.png", dpi=180)
    plt.close(fig)

    # Permutation importance is calculated only on the held-out split.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        perm = permutation_importance(
            selected[1], X_test, y_test, n_repeats=10,
            random_state=seed, scoring="neg_mean_absolute_error", n_jobs=-1,
        )
    importance = pd.DataFrame({
        "feature": feature_cols,
        "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std,
    }).sort_values("importance_mean", ascending=False)
    importance.to_csv(RESULTS / f"{drug_slug}_permutation_importance.csv", index=False)

    # Refit chosen hyperparameters on all matched rows for later application use.
    full_model = selected[1]
    full_model.fit(X, y)
    model_path = MODELS / f"{drug_slug}_{best_name.lower()}.joblib"
    joblib.dump({
        "pipeline": full_model,
        "feature_columns": feature_cols,
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "drug_name": drug,
        "target": "LN_IC50",
        "target_interpretation": "Lower LN_IC50 indicates greater in-vitro sensitivity in GDSC2.",
        "training_n": n,
        "model_type": best_name,
        "best_params": best_params,
        "warning": "Cell-line in-vitro model; not clinically validated and not a treatment recommendation.",
    }, model_path)

    summary = {
        "drug_name": drug,
        "n_models": n,
        "n_independent_groups": len(np.unique(groups)),
        "n_train": len(train_idx),
        "n_train_groups": n_train_groups,
        "n_test": len(test_idx),
        "selected_model": best_name,
        "selected_cv_mae": best_cv_mae,
        "baseline_cv_mae": float(baseline_cv),
        "test_mae": best_test_metrics["mae"],
        "test_rmse": best_test_metrics["rmse"],
        "test_r2": best_test_metrics["r2"],
        "test_spearman_rho": best_test_metrics["spearman_rho"],
        "baseline_test_mae": baseline_test["mae"],
        "beats_dummy_test_mae": best_test_metrics["mae"] < baseline_test["mae"],
        "model_file": str(model_path),
        "feature_columns": feature_cols,
        "best_params": best_params,
    }
    (RESULTS / f"{drug_slug}_model_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[done] {drug}: n={n}; selected={best_name}; test MAE={best_test_metrics['mae']:.3f}; "
        f"dummy MAE={baseline_test['mae']:.3f}; R2={best_test_metrics['r2']:.3f}"
    )
    return summary, model_metrics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=PROCESSED / "mapk_training_table.csv")
    parser.add_argument("--min-models", type=int, default=40, help="Minimum distinct cell lines per drug to train")
    parser.add_argument("--top-drugs", type=int, default=3, help="Train top N candidate drugs by matched model count; 0 = all")
    parser.add_argument("--drugs", default=None, help="Optional comma-separated exact drug names")
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Missing {args.input}. Run: python -m ml_extension.prepare_dataset")
    df = pd.read_csv(args.input)
    required = {"drug_name", "model_id", "ln_ic50"}
    if required - set(df.columns):
        raise KeyError(f"Training table missing required columns: {sorted(required - set(df.columns))}")
    counts = df.groupby("drug_name")["model_id"].nunique().sort_values(ascending=False)
    counts = counts[counts >= args.min_models]
    if args.drugs:
        requested = [x.strip() for x in args.drugs.split(",") if x.strip()]
        available = {str(x).lower(): str(x) for x in df["drug_name"].dropna().unique()}
        selected = []
        for name in requested:
            if name.lower() not in available:
                print(f"[skip] requested drug not found: {name}")
            else:
                selected.append(available[name.lower()])
    else:
        selected = counts.index.tolist() if args.top_drugs == 0 else counts.head(args.top_drugs).index.tolist()
    if not selected:
        print("No candidate drug has enough matched models. Review mapk_drug_availability.csv or lower --min-models with justification.")
        return 2

    summaries, metrics = [], []
    for drug in selected:
        summary, rows = train_one_drug(df, drug, args.min_models, args.test_size, args.seed)
        if summary:
            summaries.append(summary)
            metrics.extend(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    if summaries:
        pd.DataFrame(summaries).drop(columns=["feature_columns", "best_params"]).to_csv(RESULTS / "ml_summary_by_drug.csv", index=False)
        pd.DataFrame(metrics).to_csv(RESULTS / "model_comparison_by_drug.csv", index=False)
        print(f"\nResults saved in: {RESULTS}")
        print("Interpret the ML as in-vitro cell-line response estimation, not as patient-level clinical prediction.")
    else:
        print("No models trained. The matched cohort did not meet the minimum size for the selected drugs.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
