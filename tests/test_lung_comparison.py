from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mapk_twin import lung_comparison as lc

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "ml_extension/data/processed/cell_line_mutation_features.csv"
RESULTS = ROOT / "ml_extension/results"


def _features():
    return pd.DataFrame([
        {"model_id": "SIDM_A", "cell_line_name": "A", "cancer_type": "Non-Small Cell Lung Carcinoma", "tissue": "Lung"},
        {"model_id": "SIDM_B", "cell_line_name": "B", "cancer_type": "Non-Small Cell Lung Carcinoma", "tissue": "Lung"},
        {"model_id": "SIDM_C", "cell_line_name": "C", "cancer_type": "Small Cell Lung Carcinoma", "tissue": "Lung"},
        {"model_id": "SIDM_D", "cell_line_name": "D", "cancer_type": "Breast Carcinoma", "tissue": "Breast"},
    ])


def test_broad_nsclc_is_not_promoted_to_confirmed_luad_without_explicit_histology():
    features = _features()
    histology = lc.load_histology_metadata(features, Path("/nonexistent/histology.csv"))
    combined = lc.add_histology_to_features(features, histology)
    assert combined.loc[combined.model_id.eq("SIDM_A"), "histology_class"].iloc[0] == "NSCLC_HISTOLOGY_UNRESOLVED"
    counts = lc.category_counts(combined)
    assert lc.CATEGORY_LUAD not in set(counts.category)


def test_explicit_lung_adenocarcinoma_metadata_enables_luad_filter(tmp_path):
    features = _features()
    annotation = pd.DataFrame([
        {"model_id": "SIDM_A", "histology_raw": "Lung adenocarcinoma", "histology_field": "sample.attributes.histopathology",
         "histology_class": "LUAD_CONFIRMED", "histology_source": "Cell Model Passports API", "histology_confidence": "explicit_cmp_histology_label", "histology_api_status": "OK"},
    ])
    path = tmp_path / "histology.csv"
    annotation.to_csv(path, index=False)
    loaded = lc.load_histology_metadata(features, path)
    combined = lc.add_histology_to_features(features, loaded)
    assert lc.CATEGORY_LUAD in set(lc.category_counts(combined).category)
    assert lc.filter_cell_lines(combined, lc.CATEGORY_LUAD).model_id.tolist() == ["SIDM_A"]


def test_non_lung_model_cannot_be_marked_confirmed_luad(tmp_path):
    features = _features()
    annotation = pd.DataFrame([
        {"model_id": "SIDM_D", "histology_raw": "Adenocarcinoma", "histology_field": "sample.attributes.histopathology",
         "histology_class": "LUAD_CONFIRMED", "histology_source": "CMP API", "histology_confidence": "explicit", "histology_api_status": "OK"},
    ])
    path = tmp_path / "histology.csv"
    annotation.to_csv(path, index=False)
    loaded = lc.load_histology_metadata(features, path)
    combined = lc.add_histology_to_features(features, loaded)
    row = combined.loc[combined.model_id.eq("SIDM_D")].iloc[0]
    assert row.histology_class == "HISTOLOGY_CONFLICT_REQUIRES_REVIEW"
    assert lc.CATEGORY_LUAD not in set(lc.category_counts(combined).category)


def test_category_counts_and_filtering_are_exact_and_use_unique_model_ids():
    features = _features()
    combined = lc.add_histology_to_features(features, lc.default_histology_metadata(features))
    counts = lc.category_counts(combined).set_index("category").n_cell_lines.to_dict()
    assert counts[lc.CATEGORY_ALL] == 4
    assert counts[lc.CATEGORY_LUNG] == 3
    assert counts[lc.CATEGORY_NSCLC] == 2
    assert len(lc.filter_cell_lines(combined, lc.CATEGORY_NSCLC)) == 2
    with pytest.raises(ValueError, match="Unknown cell-line category"):
        lc.filter_cell_lines(combined, "Lung adenocarcinoma")


def test_prediction_join_uses_sanger_model_id_not_cell_line_name():
    features = _features()
    combined = lc.add_histology_to_features(features, lc.default_histology_metadata(features))
    heldout = pd.DataFrame([{
        "model_id": "SIDM_A", "cell_line_name": "WRONG NAME", "drug_name": "Gefitinib",
        "observed_ln_ic50": 1.0, "predicted_ln_ic50": 1.5, "absolute_error": 0.5,
    }])
    joined, unmatched = lc.join_heldout_to_metadata(heldout, combined)
    assert unmatched == []
    assert joined.iloc[0].cell_line_name == "A"
    assert joined.iloc[0].model_id == "SIDM_A"


def test_duplicate_model_ids_in_heldout_predictions_are_rejected(tmp_path):
    frame = pd.DataFrame([
        {"model_id": "SIDM_A", "cell_line_name": "A", "drug_name": "Gefitinib", "observed_ln_ic50": 1, "predicted_ln_ic50": 1.1, "absolute_error": 0.1},
        {"model_id": "SIDM_A", "cell_line_name": "A", "drug_name": "Gefitinib", "observed_ln_ic50": 1.2, "predicted_ln_ic50": 1.1, "absolute_error": 0.1},
    ])
    frame.to_csv(tmp_path / "gefitinib_test_predictions.csv", index=False)
    for drug in ["dabrafenib", "trametinib"]:
        frame.iloc[:1].assign(drug_name=drug.title()).to_csv(tmp_path / f"{drug}_test_predictions.csv", index=False)
    with pytest.raises(ValueError, match="unique Sanger model_id"):
        lc.load_heldout_predictions(tmp_path)


def test_subgroup_metrics_include_negative_r2_and_small_sample_warning():
    group = pd.DataFrame({
        "model_id": ["A", "B", "C"],
        "drug_name": ["Gefitinib"] * 3,
        "observed_ln_ic50": [0.0, 1.0, 2.0],
        "predicted_ln_ic50": [2.0, 0.0, 1.0],
    })
    summary = lc.summarize_heldout_by_drug(group).set_index("Drug")
    gef = summary.loc["Gefitinib"]
    assert gef["n_heldout_cell_lines"] == 3
    assert gef["MAE"] == pytest.approx(4 / 3)
    assert gef["R2"] < 0  # negative R² is retained, not clipped or hidden
    assert gef["sample_size_flag"] == "SMALL_SUBGROUP_INTERPRET_EXPLORATORILY"
    assert summary.loc["Dabrafenib", "n_heldout_cell_lines"] == 0
    assert np.isnan(summary.loc["Dabrafenib", "R2"])


def test_actual_bundled_nsclc_and_heldout_counts_are_model_id_joined():
    features = pd.read_csv(FEATURES, dtype={"model_id": str})
    histology = lc.load_histology_metadata(features, ROOT / "ml_extension/data/processed/cell_line_histology_metadata.csv")
    combined = lc.add_histology_to_features(features, histology)
    assert len(lc.filter_cell_lines(combined, lc.CATEGORY_NSCLC)) == 91
    assert lc.CATEGORY_LUAD not in set(lc.category_counts(combined).category)

    heldout = lc.load_heldout_predictions(RESULTS)
    joined, unmatched = lc.join_heldout_to_metadata(heldout, combined)
    assert unmatched == []
    nsclc = lc.filter_heldout_comparisons(joined, lc.CATEGORY_NSCLC)
    observed_counts = nsclc.groupby("drug_name").model_id.nunique().to_dict()
    assert observed_counts == {"Dabrafenib": 20, "Gefitinib": 14, "Trametinib": 11}


def test_holdout_scatter_axes_are_same_range_and_include_reference_line():
    import plotly.graph_objects as go
    features = pd.DataFrame({
        "drug_name": ["Gefitinib"], "model_id": ["SIDM_A"], "cell_line_name": ["A"],
        "observed_ln_ic50": [1.0], "predicted_ln_ic50": [1.5], "absolute_error": [0.5],
    })
    fig = lc.make_observed_predicted_figure(features, "Gefitinib", (-1.0, 3.0))
    assert len(fig.data) == 2
    assert list(fig.data[1].x) == [-1.0, 3.0]
    assert fig.layout.xaxis.range == (-1.0, 3.0)
    assert fig.layout.yaxis.range == (-1.0, 3.0)


def test_default_lung_comparison_category_is_nsclc():
    counts = pd.DataFrame({"category": [lc.CATEGORY_ALL, lc.CATEGORY_LUNG, lc.CATEGORY_NSCLC], "n_cell_lines": [1026, 200, 91]})
    assert lc.default_comparison_category(counts) == lc.CATEGORY_NSCLC
