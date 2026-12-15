"""Verify ML asset compatibility and run one cell-line prediction smoke test.

Run from the project root after installing requirements.txt:
    python -m ml_extension.verify_integration
"""
from __future__ import annotations

from pathlib import Path

from mapk_twin import ml_response


def main() -> int:
    manifest = ml_response.read_model_manifest()
    features = ml_response.load_cell_line_features()
    ml_response.validate_feature_table(features, manifest)
    availability = ml_response.load_training_availability()
    summary = ml_response.load_training_table_summary()
    bundles = ml_response.load_model_bundles()

    model_id = ml_response.default_lung_cell_line(features, availability)
    selected = features.loc[features["model_id"].eq(model_id)].iloc[0]
    predictions = ml_response.predict_all_drugs(selected, bundles)

    print(f"scikit-learn runtime: {ml_response.EXPECTED_SKLEARN_VERSION} (required)")
    print(f"Cell-line feature profiles: {len(features):,}")
    print(f"Model feature columns: {len(manifest['feature_columns'])}")
    print(f"Full training table: {summary['n_rows']:,} rows, {summary['n_unique_cell_lines']:,} cell lines, {summary['n_unique_drugs']} drugs")
    print(f"Smoke-test cell line: {selected['cell_line_name']} ({model_id}) — {selected['cancer_type']}")
    for drug in ml_response.DRUG_MODEL_FILES:
        fitted = model_id in availability[drug]
        status = "IN fitted data (in-sample)" if fitted else "NO response row in this drug's fitted data"
        print(f"{drug}: predicted LN_IC50={predictions[drug]:.4f}; {status}")
    print("ML asset/schema/prediction smoke test: PASS")
    print("These are preclinical cell-line estimates, not TCGA patient or clinical predictions.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
