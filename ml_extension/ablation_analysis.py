"""Fast feature-ablation analysis for MAPK-Twin drug-response models.

Run from the project root:
    python -m ml_extension.ablation_analysis

Compares the same Random Forest setup on the same held-out cell lines using:
  1) context-only features (cancer_type + tissue)
  2) mutation-only features (mut_*, variant_*, n_panel_mutated_genes)
  3) combined features (mutations + context)

Also regenerates combined-model permutation importance for each drug, including
Trametinib, and writes a compact comparison plot.

Interpretation: GDSC2 in-vitro cell-line LN(IC50), not patient-level response.
"""
from __future__ import annotations

import json
import re
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE = Path(__file__).resolve().parent
PROCESSED = BASE / "data" / "processed"
RESULTS = BASE / "results"
DRUGS = ["Trametinib", "Dabrafenib", "Gefitinib"]
SEED = 42
TEST_SIZE = 0.20


def safe_slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    rho = np.nan
    if len(np.unique(y_true)) > 1 and len(np.unique(y_pred)) > 1:
        rho = float(spearmanr(y_true, y_pred).statistic)
    return {
        "test_mae": float(mean_absolute_error(y_true, y_pred)),
        "test_rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "test_r2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else np.nan,
        "test_spearman_rho": rho,
    }


def make_pipeline(numeric_cols: list[str], categorical_cols: list[str], rf_params: dict) -> Pipeline:
    transformers = []
    if numeric_cols:
        numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value=0))])
        transformers.append(("numeric", numeric_pipe, numeric_cols))
    if categorical_cols:
        categorical_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])
        transformers.append(("categorical", categorical_pipe, categorical_cols))
    prep = ColumnTransformer(transformers=transformers, remainder="drop")
    params = {k.replace("reg__", ""): v for k, v in rf_params.items() if k.startswith("reg__")}
    allowed = {"n_estimators", "max_features", "min_samples_leaf", "max_depth"}
    params = {k: v for k, v in params.items() if k in allowed}
    params.setdefault("n_estimators", 250)
    params.setdefault("random_state", SEED)
    params.setdefault("n_jobs", -1)
    return Pipeline([
        ("prep", prep),
        ("reg", RandomForestRegressor(**params)),
    ])


def load_rf_params() -> dict[str, dict]:
    path = RESULTS / "model_comparison_by_drug.csv"
    if not path.exists():
        return {}
    try:
        comparison = pd.read_csv(path, low_memory=False)
        comparison = comparison[comparison["model"].astype(str).str.lower().eq("randomforest")]
        result = {}
        for _, row in comparison.iterrows():
            raw = row.get("best_params", "{}")
            try:
                result[str(row["drug_name"])] = json.loads(raw) if isinstance(raw, str) else {}
            except (json.JSONDecodeError, TypeError):
                result[str(row["drug_name"])] = {}
        return result
    except Exception as exc:
        print(f"[warning] Could not read previous RF parameters ({exc}); using defaults.")
        return {}


def main() -> int:
    input_path = PROCESSED / "mapk_training_table.csv"
    if not input_path.exists():
        raise FileNotFoundError(f"Missing {input_path}. Run prepare_dataset first.")
    RESULTS.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(input_path, low_memory=False)
    required = {"drug_name", "model_id", "ln_ic50"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Training table missing required columns: {sorted(missing)}")

    mutation_cols = [c for c in df.columns if c.startswith(("mut_", "variant_"))]
    if "n_panel_mutated_genes" in df.columns:
        mutation_cols.append("n_panel_mutated_genes")
    mutation_cols = list(dict.fromkeys(mutation_cols))
    context_cols = [c for c in ["cancer_type", "tissue"] if c in df.columns and df[c].nunique(dropna=True) > 1]
    if not mutation_cols or not context_cols:
        raise ValueError(f"Expected mutation and context features. mutation={len(mutation_cols)}, context={context_cols}")

    rf_params_by_drug = load_rf_params()
    variants = {
        "context_only": context_cols,
        "mutation_only": mutation_cols,
        "combined": mutation_cols + context_cols,
    }
    rows = []

    for drug in DRUGS:
        sub = df[df["drug_name"].astype(str).str.casefold().eq(drug.casefold())].copy()
        sub["ln_ic50"] = pd.to_numeric(sub["ln_ic50"], errors="coerce")
        sub = sub.dropna(subset=["ln_ic50", "model_id"]).drop_duplicates("model_id").reset_index(drop=True)
        if len(sub) < 100:
            print(f"[skip] {drug}: only {len(sub)} usable cell lines")
            continue

        groups = sub["split_group"].fillna("").astype(str).to_numpy() if "split_group" in sub.columns else sub["model_id"].astype(str).to_numpy()
        # Match the original train_models.py split settings exactly.
        splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
        train_idx, test_idx = next(splitter.split(sub, sub["ln_ic50"].to_numpy(), groups=groups))
        y_train = sub.loc[train_idx, "ln_ic50"].to_numpy(dtype=float)
        y_test = sub.loc[test_idx, "ln_ic50"].to_numpy(dtype=float)
        group_counts = len(np.unique(groups))
        print(f"\n=== {drug}: n={len(sub)}, train={len(train_idx)}, test={len(test_idx)}, groups={group_counts} ===")

        # Use the same tuned RF hyperparameters across feature variants to keep
        # model architecture comparable; do not retune on the test set.
        rf_params = rf_params_by_drug.get(drug, {})
        for variant_name, feature_cols in variants.items():
            numeric_cols = [c for c in feature_cols if c in mutation_cols]
            categorical_cols = [c for c in feature_cols if c in context_cols]
            X_train = sub.loc[train_idx, feature_cols].copy()
            X_test = sub.loc[test_idx, feature_cols].copy()
            model = make_pipeline(numeric_cols, categorical_cols, rf_params)
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            score = metrics(y_test, pred)
            row = {
                "drug_name": drug,
                "feature_set": variant_name,
                "n_cell_lines": len(sub),
                "n_train": len(train_idx),
                "n_test": len(test_idx),
                "n_features_before_encoding": len(feature_cols),
                **score,
            }
            rows.append(row)
            print(f"{variant_name:14s} MAE={score['test_mae']:.3f} | RMSE={score['test_rmse']:.3f} | R2={score['test_r2']:.3f} | rho={score['test_spearman_rho']:.3f}")

            if variant_name == "combined":
                # Preserve previously generated importance files. Only create a
                # file when it is missing (e.g. if Trametinib's file was not saved).
                importance_path = RESULTS / f"{safe_slug(drug)}_permutation_importance.csv"
                if not importance_path.exists():
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        perm = permutation_importance(
                            model, X_test, y_test, n_repeats=10, random_state=SEED,
                            scoring="neg_mean_absolute_error", n_jobs=-1,
                        )
                    importance = pd.DataFrame({
                        "feature": feature_cols,
                        "importance_mean": perm.importances_mean,
                        "importance_std": perm.importances_std,
                    }).sort_values("importance_mean", ascending=False)
                    importance.to_csv(importance_path, index=False)

    if not rows:
        print("No ablation results were generated.")
        return 2

    results = pd.DataFrame(rows)
    out_csv = RESULTS / "feature_ablation_results.csv"
    results.to_csv(out_csv, index=False)

    # Wide summary makes it easy to see the change from context-only to combined.
    wide = results.pivot(index="drug_name", columns="feature_set", values="test_mae").reset_index()
    if {"context_only", "combined"}.issubset(wide.columns):
        wide["mae_improvement_combined_vs_context_pct"] = (
            (wide["context_only"] - wide["combined"]) / wide["context_only"] * 100
        )
    wide.to_csv(RESULTS / "feature_ablation_summary.csv", index=False)

    # Compact chart of MAE by feature set and drug.
    pivot = results.pivot(index="drug_name", columns="feature_set", values="test_mae")
    ax = pivot.plot(kind="bar", figsize=(9, 5))
    ax.set_ylabel("Held-out test MAE (LN_IC50; lower is better)")
    ax.set_xlabel("Drug")
    ax.set_title("Feature ablation: contribution of mutation features")
    ax.legend(title="Feature set")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(RESULTS / "feature_ablation_comparison.png", dpi=180)
    plt.close()

    print("\nSaved:")
    print(f" - {out_csv}")
    print(f" - {RESULTS / 'feature_ablation_summary.csv'}")
    print(f" - {RESULTS / 'feature_ablation_comparison.png'}")
    print(" - Updated permutation-importance CSVs for Trametinib, Dabrafenib and Gefitinib")
    print("Interpretation: these are GDSC2 in-vitro cell-line response estimates, not patient-level clinical predictions.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
