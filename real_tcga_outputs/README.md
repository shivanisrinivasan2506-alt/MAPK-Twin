# MAPK-Twin NF1-regenerated real-data outputs

These files were regenerated from the four files uploaded in this chat using the MAPK-Twin v0.2.3 profile-building functions.

## Main outputs

- `curated_mutation_table.csv`: source-derived curated mutation table with the 12 potential NF1 splice/start-loss records blanked from the conservative primary Boolean mapping; original classifications and evidence fields are retained.
- `patient_mutation_profiles.csv`: conservative primary profile table.
- `tcga_luad_boolean_inputs.csv`: conservative primary app input.
- `patient_mutation_profiles_sensitivity_nf1_potential_on.csv`: sensitivity profiles.
- `tcga_luad_boolean_inputs_sensitivity_nf1_potential_on.csv`: sensitivity app input.
- `mutation_to_boolean_mapping.csv` and `mutation_evidence_table.csv`: model rule/evidence references.
- `nf1_potential_variant_review.csv`: the 12 potential NF1 variants and positional HGVS descriptor.
- `nf1_sensitivity_summary.csv`, `nf1_policy_validation_report.md`: focused scenario summary and validation.

## Scenario semantics

Primary: supported NF1 loss records map to `NF1_loss=ON`. Potential-only splice/start-loss carriers have `NF1_Status=MUTATED` but `NF1_loss=UNKNOWN`. A patient with a supported NF1 loss record remains `ON` even if a potential variant is also present.

Sensitivity: potential NF1 splice/start-loss carriers are provisionally assigned `NF1_loss=ON`. This is an assumption for sensitivity analysis, not a pathogenicity conclusion.

## CNA and coverage

The supplied `coverage_decision.json` records WES-sequenced-list coverage (566 samples; per-gene depth not verified) and discrete GISTIC CNA coverage (511 samples). The previous patient-profile table was used to preserve its already-derived `NF1_CNA_Status` labels; CNA status remains separate from mutation-derived NF1 loss.

## Important scope limitation

The raw 232 MB MAF and raw clinical/CNA matrix files were not uploaded to this chat. Therefore, these are regenerated profile outputs from the uploaded eligible sample master, curated mutation table, existing patient profiles and coverage decision. This is not a fresh raw-MAF parse or a rerun of the complete raw-data QC pipeline. All evidence statuses remain `PENDING_EXTERNAL_VERIFICATION`.
