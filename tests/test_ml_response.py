from pathlib import Path

import pandas as pd
import pytest

from mapk_twin import ml_response

ROOT = Path(__file__).resolve().parents[1]
ML_ROOT = ROOT / "ml_extension"


def test_cell_line_feature_table_has_unique_ids_and_model_schema():
    manifest = ml_response.read_model_manifest(ML_ROOT / "model_manifest.json")
    frame = ml_response.load_cell_line_features(
        ML_ROOT / "data" / "processed" / "cell_line_mutation_features.csv"
    )
    ml_response.validate_feature_table(frame, manifest)
    assert len(frame) == 1026
    assert frame["model_id"].nunique() == 1026
    assert len(manifest["feature_columns"]) == 47
    assert set(manifest["categorical_columns"]) == {"cancer_type", "tissue"}


def test_training_availability_matches_handoff_counts():
    available = ml_response.load_training_availability(
        ML_ROOT / "data" / "processed" / "mapk_training_table.csv"
    )
    assert len(available["Dabrafenib"]) == 949
    assert len(available["Gefitinib"]) == 953
    assert len(available["Trametinib"]) == 961
    assert len(set().union(*available.values())) == 962
    summary = ml_response.load_training_table_summary(
        ML_ROOT / "data" / "processed" / "mapk_training_table.csv"
    )
    assert summary == {"n_rows": 24195, "n_unique_cell_lines": 964, "n_unique_drugs": 26}


def test_saved_model_manifest_has_three_expected_drugs_and_exact_sklearn_version():
    manifest = ml_response.read_model_manifest(ML_ROOT / "model_manifest.json")
    assert manifest["sklearn_version"] == "1.9.1"
    assert set(manifest["drugs"]) == {"Gefitinib", "Dabrafenib", "Trametinib"}
    assert all(manifest["drugs"][d]["target"] == "LN_IC50" for d in manifest["drugs"])


def test_build_model_input_preserves_exact_order_and_rejects_missing_values():
    manifest = ml_response.read_model_manifest(ML_ROOT / "model_manifest.json")
    frame = ml_response.load_cell_line_features(
        ML_ROOT / "data" / "processed" / "cell_line_mutation_features.csv"
    )
    row = frame.iloc[0].copy()
    fake_bundle = {
        "feature_columns": manifest["feature_columns"],
        "numeric_columns": manifest["numeric_columns"],
        "categorical_columns": manifest["categorical_columns"],
    }
    x = ml_response.build_model_input(row, fake_bundle)
    assert list(x.columns) == manifest["feature_columns"]
    assert x.shape == (1, 47)
    bad = row.copy()
    bad[manifest["numeric_columns"][0]] = None
    with pytest.raises(ValueError, match="missing"):
        ml_response.build_model_input(bad, fake_bundle)


def test_default_cell_line_is_nsclc_with_three_drug_response_rows():
    frame = ml_response.load_cell_line_features(
        ML_ROOT / "data" / "processed" / "cell_line_mutation_features.csv"
    )
    available = ml_response.load_training_availability(
        ML_ROOT / "data" / "processed" / "mapk_training_table.csv"
    )
    selected = ml_response.default_lung_cell_line(frame, available)
    row = frame.loc[frame["model_id"].eq(selected)].iloc[0]
    assert "Non-Small Cell Lung" in row["cancer_type"]
    assert all(selected not in available[d] for d in ml_response.DRUG_MODEL_FILES)
