"""Cell-line ML drug-response inference for MAPK-Twin.

This component is intentionally separate from the TCGA patient Boolean model.
It uses Cell Model Passports mutation profiles and GDSC2-trained LN_IC50 models.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import pandas as pd

EXPECTED_SKLEARN_VERSION = "1.9.1"
DEFAULT_ML_ROOT = Path(__file__).resolve().parents[1] / "ml_extension"
FEATURES_PATH = DEFAULT_ML_ROOT / "data" / "processed" / "cell_line_mutation_features.csv"
TRAINING_TABLE_PATH = DEFAULT_ML_ROOT / "data" / "processed" / "mapk_training_table.csv"
MODEL_DIR = DEFAULT_ML_ROOT / "models"
RESULTS_DIR = DEFAULT_ML_ROOT / "results"
MANIFEST_PATH = DEFAULT_ML_ROOT / "model_manifest.json"

DRUG_MODEL_FILES = {
    "Gefitinib": "gefitinib_randomforest.joblib",
    "Dabrafenib": "dabrafenib_randomforest.joblib",
    "Trametinib": "trametinib_randomforest.joblib",
}

DRUG_DETAILS = {
    "Gefitinib": {
        "target": "EGFR kinase",
        "boolean_proxy": "EGFRi (conventional EGFR kinase-inhibitor abstraction)",
        "note": "The Boolean model's EGFRi is a simplified node intervention, not a pharmacology model of gefitinib.",
    },
    "Dabrafenib": {
        "target": "BRAF (particularly BRAF V600-mutant contexts)",
        "boolean_proxy": "No exact drug-specific equivalent; RAFi is only a generic RAF-node abstraction",
        "note": "Do not equate the Boolean model's generic RAFi intervention with dabrafenib's BRAF-selective pharmacology.",
    },
    "Trametinib": {
        "target": "MEK1/2",
        "boolean_proxy": "MEKi (MEK-node inhibition abstraction)",
        "note": "The Boolean model's MEKi is a simplified node intervention, not a pharmacology model of trametinib.",
    },
}


def read_model_manifest(path: Path = MANIFEST_PATH) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"ML model manifest is missing: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("sklearn_version") != EXPECTED_SKLEARN_VERSION:
        raise ValueError(
            f"Model manifest expects scikit-learn {EXPECTED_SKLEARN_VERSION}, "
            f"but records {data.get('sklearn_version')!r}."
        )
    return data


def load_cell_line_features(path: Path = FEATURES_PATH) -> pd.DataFrame:
    """Load mutation-profiled cell-line inputs; never uses TCGA patient rows."""
    if not path.exists():
        raise FileNotFoundError(f"Cell-line feature table is missing: {path}")
    frame = pd.read_csv(path, low_memory=False)
    required = {"model_id", "cell_line_name", "cancer_type", "tissue"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Cell-line feature table is missing metadata columns: {sorted(missing)}")
    frame["model_id"] = frame["model_id"].astype(str).str.strip()
    if frame["model_id"].eq("").any() or frame["model_id"].duplicated().any():
        raise ValueError("Cell-line feature table must have one unique non-empty model_id per row.")
    if frame[["cell_line_name", "cancer_type", "tissue"]].isna().any().any():
        raise ValueError("Cell-line name, cancer_type and tissue must be present for every ML input row.")
    return frame.sort_values(["cancer_type", "cell_line_name", "model_id"], kind="stable").reset_index(drop=True)


def validate_feature_table(frame: pd.DataFrame, model_manifest: dict[str, Any]) -> None:
    """Strictly verify the saved model's expected 47-column input contract."""
    feature_columns = list(model_manifest["feature_columns"])
    missing = [c for c in feature_columns if c not in frame.columns]
    if missing:
        raise ValueError(f"Cell-line feature table lacks model input columns: {missing}")
    numeric_columns = list(model_manifest["numeric_columns"])
    categorical_columns = list(model_manifest["categorical_columns"])
    if set(numeric_columns) | set(categorical_columns) != set(feature_columns):
        raise ValueError("Model manifest numeric/categorical columns do not match feature_columns.")
    for column in numeric_columns:
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.isna().any():
            raise ValueError(f"Numeric ML feature {column} has missing or non-numeric values.")
        if column.startswith(("mut_", "variant_")) and not set(values.unique()).issubset({0, 1}):
            raise ValueError(f"Binary ML feature {column} contains values other than 0/1.")
    for column in categorical_columns:
        if frame[column].isna().any() or frame[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"Categorical ML feature {column} has missing/empty values.")


def load_training_availability(path: Path = TRAINING_TABLE_PATH) -> dict[str, set[str]]:
    """Return cell-line IDs with a matched fitted GDSC2 record for each selected drug."""
    if not path.exists():
        raise FileNotFoundError(f"Matched GDSC2 training table is missing: {path}")
    frame = pd.read_csv(path, usecols=["model_id", "drug_name"], dtype=str)
    frame["model_id"] = frame["model_id"].astype(str).str.strip()
    frame["drug_name"] = frame["drug_name"].astype(str).str.strip()
    return {
        drug: set(frame.loc[frame["drug_name"].eq(drug), "model_id"].dropna())
        for drug in DRUG_MODEL_FILES
    }


def load_training_table_summary(path: Path = TRAINING_TABLE_PATH) -> dict[str, int]:
    """Summarise the full prepared table (all candidate drugs, not only the 3 deployed)."""
    if not path.exists():
        raise FileNotFoundError(f"Matched GDSC2 training table is missing: {path}")
    frame = pd.read_csv(path, usecols=["model_id", "drug_name"], dtype=str)
    return {
        "n_rows": int(len(frame)),
        "n_unique_cell_lines": int(frame["model_id"].nunique()),
        "n_unique_drugs": int(frame["drug_name"].nunique()),
    }


def load_model_bundles(model_dir: Path = MODEL_DIR) -> dict[str, dict[str, Any]]:
    """Load fitted model bundles only under their serialization sklearn version."""
    try:
        import sklearn
        from sklearn.exceptions import InconsistentVersionWarning
        import joblib
    except ImportError as exc:  # pragma: no cover - exercised in clean user install
        raise RuntimeError(
            "ML dependencies are missing. Install requirements.txt, including scikit-learn==1.9.1."
        ) from exc

    if sklearn.__version__ != EXPECTED_SKLEARN_VERSION:
        raise RuntimeError(
            "The saved ML models were serialized with scikit-learn "
            f"{EXPECTED_SKLEARN_VERSION}, but this environment has {sklearn.__version__}. "
            "Do not load the pickle under a different version. Run: "
            "python -m pip install --force-reinstall 'scikit-learn==1.9.1'"
        )

    bundles: dict[str, dict[str, Any]] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        for drug, filename in DRUG_MODEL_FILES.items():
            path = model_dir / filename
            if not path.exists():
                raise FileNotFoundError(f"Saved {drug} model is missing: {path}")
            bundle = joblib.load(path)
            if not isinstance(bundle, dict) or "pipeline" not in bundle:
                raise ValueError(f"{drug} model bundle has an unexpected format.")
            if bundle.get("drug_name") != drug or bundle.get("target") != "LN_IC50":
                raise ValueError(f"{drug} model bundle metadata does not match the expected target.")
            if not hasattr(bundle["pipeline"], "predict"):
                raise ValueError(f"{drug} bundle does not contain a callable prediction pipeline.")
            bundles[drug] = bundle

    feature_schemas = [list(b["feature_columns"]) for b in bundles.values()]
    if not feature_schemas or any(cols != feature_schemas[0] for cols in feature_schemas[1:]):
        raise ValueError("The three drug models do not share the same ordered feature schema.")
    manifest_path = model_dir.parent / "model_manifest.json"
    if manifest_path.exists():
        manifest = read_model_manifest(manifest_path)
        if feature_schemas[0] != list(manifest["feature_columns"]):
            raise ValueError("Loaded joblib feature schema does not match model_manifest.json.")
        for drug, bundle in bundles.items():
            declared_n = int(manifest["drugs"][drug]["training_n"])
            if int(bundle["training_n"]) != declared_n:
                raise ValueError(f"{drug} bundle training_n does not match model_manifest.json.")
    return bundles


def build_model_input(row: pd.Series, bundle: dict[str, Any]) -> pd.DataFrame:
    """Create exactly the saved 47-column input without silently filling unknowns."""
    columns = list(bundle["feature_columns"])
    missing = [c for c in columns if c not in row.index]
    if missing:
        raise ValueError(f"Selected cell-line profile is missing model features: {missing}")
    values: dict[str, Any] = {}
    for column in bundle["numeric_columns"]:
        raw_value = row[column]
        if pd.isna(raw_value):
            raise ValueError(f"ML numeric feature {column} is missing; it will not be imputed as wild type.")
        try:
            value = float(raw_value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"ML numeric feature {column} is not numeric.") from exc
        if column.startswith(("mut_", "variant_")) and value not in (0.0, 1.0):
            raise ValueError(f"Binary ML feature {column} must be 0 or 1, not {value}.")
        values[column] = value
    for column in bundle["categorical_columns"]:
        value = str(row[column]).strip()
        if not value or value.lower() in {"nan", "none"}:
            raise ValueError(f"ML categorical feature {column} is missing.")
        values[column] = value
    return pd.DataFrame([[values[c] for c in columns]], columns=columns)


def predict_all_drugs(row: pd.Series, bundles: dict[str, dict[str, Any]]) -> dict[str, float]:
    predictions: dict[str, float] = {}
    for drug in DRUG_MODEL_FILES:
        if drug not in bundles:
            raise ValueError(f"No loaded model for {drug}.")
        bundle = bundles[drug]
        model_input = build_model_input(row, bundle)
        value = float(bundle["pipeline"].predict(model_input)[0])
        predictions[drug] = value
    return predictions


def cell_line_display(row: pd.Series) -> str:
    return f"{row['cell_line_name']} · {row['model_id']} · {row['cancer_type']}"


def default_lung_cell_line(frame: pd.DataFrame, availability: dict[str, set[str]]) -> str:
    """Prefer an NSCLC profile with no fitted response row for the 3 displayed drugs.

    This makes the default example a genuine model application to a profile not used
    in the selected drug fits. If no such NSCLC profile exists, fall back to a
    profile represented in all three drug datasets, with the UI warning it is in-sample.
    """
    selected_drug_union = set().union(*(availability[d] for d in DRUG_MODEL_FILES))
    nsclc = frame[frame["cancer_type"].astype(str).str.contains("Non-Small Cell Lung", case=False, na=False)]
    unseen = nsclc[~nsclc["model_id"].isin(selected_drug_union)]
    if not unseen.empty:
        return str(unseen.iloc[0]["model_id"])
    common = set.intersection(*(availability[d] for d in DRUG_MODEL_FILES))
    candidates = nsclc[nsclc["model_id"].isin(common)]
    if not candidates.empty:
        return str(candidates.iloc[0]["model_id"])
    return str(frame.iloc[0]["model_id"])
