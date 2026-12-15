"""Regenerate lung-subgroup held-out comparison tables without retraining models."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from mapk_twin import lung_comparison as lc
from mapk_twin import ml_response


def main() -> int:
    features = ml_response.load_cell_line_features()
    histology_path = ml_response.DEFAULT_ML_ROOT / "data" / "processed" / lc.HISTOLOGY_FILENAME
    histology = lc.load_histology_metadata(features, histology_path)
    combined = lc.add_histology_to_features(features, histology)
    heldout = lc.load_heldout_predictions()
    joined, unmatched = lc.join_heldout_to_metadata(heldout, combined)

    result_dir = ml_response.RESULTS_DIR
    result_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    outputs = []
    available_categories = set(lc.category_counts(combined)["category"].astype(str))
    categories_to_write = [lc.CATEGORY_ALL, lc.CATEGORY_LUNG, lc.CATEGORY_NSCLC]
    if lc.CATEGORY_LUAD in available_categories:
        categories_to_write.append(lc.CATEGORY_LUAD)
    for category in categories_to_write:
        try:
            filtered = lc.filter_heldout_comparisons(joined, category)
        except ValueError:
            continue
        summary = lc.summarize_heldout_by_drug(filtered)
        summary.insert(0, "category", category)
        rows.append(summary)
        if category == lc.CATEGORY_NSCLC:
            outputs.append(filtered)
    pd.concat(rows, ignore_index=True).to_csv(result_dir / "lung_group_heldout_metrics.csv", index=False)
    if outputs:
        outputs[0].to_csv(result_dir / "nsclc_heldout_predictions_joined.csv", index=False)
    counts = lc.category_counts(combined)
    counts.to_csv(result_dir / "cell_line_cancer_group_counts.csv", index=False)
    report = {
        "feature_table": str(ml_response.FEATURES_PATH),
        "histology_metadata_file_present": histology_path.exists(),
        "n_feature_rows": int(len(features)),
        "unmatched_heldout_model_ids": unmatched,
        "category_counts": counts.to_dict(orient="records"),
        "notes": [
            "Sanger model_id is the join key; cell-line names are not used for joins.",
            "Held-out prediction CSVs are original test-split outputs, not predictions from the final refitted model.",
            "Subgroup metrics are descriptive; the validation split was at cell-line level rather than independent patient/parent level.",
            "Confirmed LUAD is included only when explicit Cell Model Passports histology metadata classifies a Lung/NSCLC model as adenocarcinoma.",
        ],
    }
    (result_dir / "lung_group_comparison_provenance.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(counts.to_string(index=False))
    print("\nHeld-out subgroup metrics:")
    print(pd.concat(rows, ignore_index=True).to_string(index=False))
    print(f"\nWrote results to {result_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
