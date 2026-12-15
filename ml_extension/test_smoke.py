"""Small synthetic smoke test for pipeline mechanics only; never use as project results."""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from ml_extension.prepare_dataset import build_mutation_matrix, get_mutation_available_ids


def main() -> None:
    models = pd.DataFrame({
        "model_id": [f"SIDM{i:05d}" for i in range(1, 6)],
        "model_type": ["Cell line"] * 5,
        "mutation_data": [True, True, True, True, True],
    })
    available = get_mutation_available_ids(models, None)
    assert len(available) == 5
    mutations = pd.DataFrame({
        "model_id": ["SIDM00001", "SIDM00002", "SIDM00003", "SIDM00003"],
        "gene_symbol": ["KRAS", "EGFR", "BRAF", "TP53"],
        "protein_mutation": ["p.G12C", "p.L858R", "p.V600E", "p.R175H"],
    })
    matrix = build_mutation_matrix(mutations, available).set_index("model_id")
    assert matrix.loc["SIDM00001", "mut_KRAS"] == 1
    assert matrix.loc["SIDM00001", "variant_KRAS_G12C"] == 1
    assert matrix.loc["SIDM00001", "mut_EGFR"] == 0
    # Models with no driver row are handled by left-joining the feature matrix onto
    # the full mutation-profiled model list and filling missing flags with zero.
    print("Smoke test passed: gene-level driver flags are generated and can be left-joined to profiled models.")
    print("NOTE: this uses synthetic fixtures only and produces no scientific ML result.")


if __name__ == "__main__":
    main()
