# Real TCGA LUAD integration (NF1 conservative + sensitivity scenarios)

## Included app data

The `data/` directory contains two application-ready cohorts, each with 566 TCGA LUAD patient profiles:

- `tcga_luad_cohort.csv`: conservative primary scenario (default).
- `tcga_luad_cohort_sensitivity_nf1_potential_on.csv`: sensitivity scenario that provisionally treats potential NF1 splice/start-loss variants as `NF1_loss=ON`.

The sidebar lets you switch between the scenarios. Potential-only NF1 carriers show `NF1_loss=UNKNOWN` in the primary scenario; their mutation status remains `NF1_Status=MUTATED`.

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app defaults to the bundled real TCGA primary cohort. Use the sidebar scenario selector to switch to the sensitivity cohort. You can override paths with `MAPK_TWIN_COHORT` and `MAPK_TWIN_SENSITIVITY_COHORT`.

## NF1 policy

- 28 `LOSS_OF_FUNCTION_SUPPORTED` records remain mapped to NF1 loss in the primary model.
- 12 `LOSS_OF_FUNCTION_POTENTIAL` splice records are retained as observed mutations but not mapped in the conservative annotation.
- There are 11 potential-only NF1 carriers and 1 patient with both a potential and separately supported NF1 variant. The 11 potential-only carriers have `NF1_loss=UNKNOWN`; the overlap patient remains `ON`.
- In the sensitivity scenario, all 12 potential-variant carriers are provisionally `ON`.
- NF1 copy-number status remains separate (511 CNA-profiled, 55 not profiled).

## Important interpretation limits

This integrated package uses the user-provided sample master, curated mutation table, previously generated patient profiles (to preserve their already-derived CNA status), and WES/CNA coverage decision. The raw 232 MB MAF and raw CNA matrix were not uploaded to this chat, so this package does not claim a fresh raw-file parse here. The upstream local processing run was reported by the user to pass its full QC checks. The present regeneration independently validates the NF1 scenario outputs and sample-preservation invariants against the uploaded processed tables.

All variant evidence statuses remain `PENDING_EXTERNAL_VERIFICATION`. The splice-position label is derived from HGVSc coordinates only and is not a splice prediction. Whole-exome mutation coverage is an assay-level assumption; per-gene/per-base depth is not verified.

Outputs and detailed checks are in `real_tcga_outputs/`.
