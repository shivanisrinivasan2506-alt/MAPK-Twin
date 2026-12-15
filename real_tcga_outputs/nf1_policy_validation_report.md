# NF1 policy regeneration — validation report

## Scope

This report validates regenerated patient profiles from the uploaded sample master, curated mutation table, existing patient profiles (used only to preserve the already-derived CNA status), and WES/CNA coverage decision. It is a focused NF1-policy regeneration check, **not** a rerun of the complete raw TCGA download/MAF parsing/QC pipeline.

## NF1 scenario policy

- Primary: only supported NF1 loss-of-function records activate `NF1_loss`; potential splice/start-loss records remain observed qualifying mutations but are not mapped. Potential-only carriers have `NF1_loss=UNKNOWN` with reason `POTENTIAL_NF1_SPLICE_EFFECT` or `POTENTIAL_NF1_START_LOSS_EFFECT`.
- Sensitivity: potential NF1 splice/start-loss variants are provisionally treated as `NF1_loss=ON`; this is a scenario assumption, not evidence of pathogenicity.
- A sample with both a supported and a potential NF1 loss variant remains `ON` in the primary scenario because the supported record is independently present.
- NF1 CNA values are retained as separate GISTIC evidence and do not activate `NF1_loss` under this run.

## Observed counts

- Patient profiles: 566
- Potential NF1 splice/start-loss records: 12
- Potential NF1 variant carriers: 12
- Potential-only carriers: 11
- Patients with supported and potential variants: 1
- Supported NF1 loss records: 28
- CNA-profiled samples: 511; CNA-not-profiled samples: 55
- Variant evidence statuses pending external verification: 396 / 396

## Validation checks

| Check | Result | Detail |
|---|---|---|
| SAMPLE_COUNT_PRESERVED | PASS | 566 primary profiles |
| SAMPLE_IDS_UNIQUE | PASS | 566 unique sample IDs |
| POTENTIAL_NF1_VARIANTS_UNMAPPED_IN_PRIMARY_ANNOTATION | PASS | 12 potential records unmapped in primary annotation |
| POTENTIAL_ONLY_PATIENTS_NF1_UNKNOWN | PASS | 11 patients |
| SUPPORTED_PLUS_POTENTIAL_PATIENT_REMAINS_ON | PASS | 1 patient |
| SENSITIVITY_POTENTIAL_CARRIERS_ON | PASS | 12 patients |
| NF1_GENE_STATUS_REMAINS_MUTATED | PASS | 12 potential carriers |
| CNA_COVERAGE_RETAINED_SEPARATELY | PASS | 511 CNA-profiled; 55 not profiled |
| OTHER_FEATURES_AND_GENE_STATUSES_IDENTICAL_ACROSS_SCENARIOS | PASS | Only intended NF1_loss feature scenario differs |
| ALL_EVIDENCE_REMAINS_PENDING | PASS | 396 / 396 records |

## Limitations

- The 12 potential splice variants are assigned a positional label from the supplied HGVSc text; this does not predict splice outcome.
- Transcript relevance, exon-level RNA consequences, reading-frame effects, and nonsense-mediated decay have not been independently checked here.
- All variant interpretation evidence remains `PENDING_EXTERNAL_VERIFICATION`.
- The WES coverage basis is assay-level based on the supplied coverage decision; per-gene/per-base depth is not verified.
- This focused report does not independently revalidate the raw MAF against the original TCGA source files, which were not among the uploaded attachments.
