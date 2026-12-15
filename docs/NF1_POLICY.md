# NF1 potential splice/start-loss policy

## Conservative primary scenario

- `NF1_TRUNCATING` variants classified as `LOSS_OF_FUNCTION_SUPPORTED` remain mapped to `NF1_loss`. This mapping is still `PENDING_EXTERNAL_VERIFICATION`; the code label does not substitute for transcript-specific evidence or zygosity assessment.
- `NF1_SPLICE_SITE` and `NF1_TSS` variants remain observed qualifying mutations, so `NF1_Status` remains `MUTATED`. They are not mapped to `NF1_loss` by default.
- When a potential-only NF1 variant is present and no separate supported NF1 loss feature is present, `NF1_loss=UNKNOWN` and `Feature_Unknown_Reasons` records `POTENTIAL_NF1_SPLICE_EFFECT` or `POTENTIAL_NF1_START_LOSS_EFFECT`.
- If the same patient/sample has a separately supported NF1 loss variant, `NF1_loss=ON`; the potential variant does not downgrade the supported feature.
- NF1 copy-number evidence remains separate. A missing CNA profile never implies deletion.

## Separate sensitivity scenario

The profile builder can provisionally treat potential NF1 splice/start-loss variants as `NF1_loss=ON` for sensitivity analysis. It writes separate files:

- `patient_mutation_profiles_sensitivity_nf1_potential_on.csv`
- `tcga_luad_boolean_inputs_sensitivity_nf1_potential_on.csv`

These files do not replace the conservative primary outputs. The sensitivity assumption is not evidence that a variant is pathogenic or causes NF1 loss.

## Splice position descriptor

`splice_position_class` is derived from the HGVSc intronic offsets. It distinguishes canonical +/-1/2 junction positions from the noncanonical near-splice region (including +5 to +8). It is a positional label only; it is not a splice prediction. Transcript-specific prediction, RNA evidence, and external clinical/functional annotation remain pending.

## Evidence status

All variant rules remain `PENDING_EXTERNAL_VERIFICATION` until independently reviewed against authoritative variant-level evidence. Do not describe the Boolean outputs as clinical predictions.
