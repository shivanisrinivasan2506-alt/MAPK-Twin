"""Data dictionary (single source for the Excel dictionaries and docs/data_dictionary.md)."""
from __future__ import annotations

from . import classify, profiles

STATUS_DOC = {
    "MUTATED": "At least one qualifying (protein-altering) variant in the selected sample.",
    "NO_DETECTED_MUTATION": "Sample is covered for the gene (sequenced list; panel genes if panels exist) and no qualifying variant was found. Not proof of wild type.",
    "UNKNOWN": "No evidence the sample/gene was profiled. Never treated as wild type or as OFF.",
}
FEATURE_STATE_DOC = {
    "ON": "A variant mapped to this feature is present.",
    "OFF": "Gene profiled and no *supported* alteration for this feature (unmapped variants may exist: see Unmapped_Variants).",
    "UNKNOWN": "The feature state is unresolved: either the gene was not profiled or an observed variant has a potential but unconfirmed functional effect. The simulation enumerates both possibilities.",
}
FEATURE_DOC = {
    "EGFR_act": "EGFR activating, TKI-sensitising variant (L858R, exon-19 del, G719X, L861Q, S768I).",
    "EGFR_ex20ins": "EGFR exon-20 insertion/duplication (active, insensitive to conventional EGFR TKIs).",
    "KRAS_act": "Activating KRAS variant other than G12C (G12D/V/A/S/R/other, G13X, Q61X, A146X, K117N).",
    "KRAS_G12C": "KRAS G12C (target of G12C inhibitors).",
    "BRAF_V600E": "Exact BRAF V600E.",
    "NF1_loss": "Supported NF1 loss-of-function evidence in the conservative primary scenario. Potential splice-site/start-loss variants remain UNKNOWN unless a separate sensitivity scenario provisionally treats them as ON. Mutation zygosity is unknown; CNA is separate.",
}

TABLE_COLUMNS = {
    "eligible_sample_master.csv": [
        ("sample_id", "cBioPortal SAMPLE_ID (TCGA sample barcode, 15 chars)"),
        ("patient_id", "Patient ID parsed from the barcode (first 12 chars); distinct from sample_id"),
        ("patient_id_clinical", "PATIENT_ID from the clinical sample file (cross-check)"),
        ("sample_type_code / sample_type", "TCGA sample-type digits 14-15 and their label"),
        ("vial", "Vial letter if present in the barcode"),
        ("in_sequenced_list", "True/False: listed in case_lists/cases_sequenced.txt (blank if list not available)"),
        ("selected / exclusion_reason", "Selection outcome; every excluded sample carries a reason"),
        ("selection_reason", "Why this sample won: ONLY_ELIGIBLE_SAMPLE, PREFERRED_TYPE, TIEBREAK_VIAL_OR_ID, PROFILED_OVER_UNPROFILED_PREFERRED_TYPE, TYPE_FIRST_POLICY_UNPROFILED_OVER_PROFILED"),
        ("n_eligible_candidates / profile_status_available", "Eligible samples of the patient; whether the sequenced list was available for the profiled criterion"),
        ("n_samples_for_patient", "Number of samples this patient has in the sample file"),
    ],
    "curated_mutation_table.csv": [
        ("Sample_ID / Patient_ID", "Original Tumor_Sample_Barcode and linked patient ID (exact match to sample master)"),
        ("(original MAF columns)", "Hugo_Symbol, Chromosome, Start/End, alleles, Variant_Classification, HGVSc/HGVSp(_Short), ... unmodified"),
        ("linked / in_selected_cohort", "Barcode found in the sample master / belongs to the selected sample of its patient"),
        ("gene, protein_change", "Gene and normalised protein change"),
        ("rule_id", "Rule from the catalog that classified the variant (see mutation_to_boolean_mapping.csv)"),
        ("splice_position_class", "For NF1 splice variants, a positional HGVSc descriptor (canonical +/-1/2, noncanonical near splice region, or unresolved); not a functional prediction"),
        ("functional_interpretation", "ACTIVATING_* / RESISTANCE_ASSOCIATED / LOSS_OF_FUNCTION_* / UNCERTAIN* / NOT_PROTEIN_ALTERING"),
        ("boolean_feature", "Mapped Boolean feature, or blank when not mapped (kept, not forced)"),
        ("confidence / evidence_source / evidence_status / mapping_justification", "Evidence trail; evidence_status is PENDING_EXTERNAL_VERIFICATION until checked against OncoKB/CIViC/ClinVar"),
        ("qualifying_mutation", "True if protein-altering: counts towards MUTATED status"),
        ("duplicate_record", "Flag for exact duplicate rows (kept, not removed)"),
    ],
    "tcga_luad_boolean_inputs.csv": [
        ("patient_id, sample_id, source, tags, genotype, notes", "Legacy app columns. tags = features that are ON (';'-separated)"),
        ("unknown_tags", "Features whose state is UNKNOWN (';'-separated)"),
        ("<GENE>_Status", "MUTATED / NO_DETECTED_MUTATION / UNKNOWN"),
        ("EGFR_act ... NF1_loss", "Feature state ON / OFF / UNKNOWN"),
        ("NF1_CNA_Status", "DEEP_DELETION / SHALLOW_DELETION / DIPLOID / GAIN / AMPLIFICATION from discrete GISTIC (separate evidence); NOT_PROFILED = not on the CNA case list (CNA coverage is separate from mutation coverage); NOT_ASSESSED = CNA not used"),
        ("Unmapped_Variants", "Qualifying variants with no Boolean feature, as GENE:change"),
        ("Feature_Unknown_Reasons", "Feature-level UNKNOWN reasons, e.g. NF1_loss=POTENTIAL_NF1_SPLICE_EFFECT"),
        ("NF1_Potential_LOF_Variants", "Observed NF1 splice/start-loss variants that remain potential, not confirmed, loss of function"),
        ("model_scenario", "CONSERVATIVE_PRIMARY or POTENTIAL_NF1_LOF_AS_ON_SENSITIVITY"),
        ("Data_Quality_Flag", "OK or ';'-separated flags (unknown feature state, potential NF1 splice effect, multiple variants, ...)"),
    ],
    "sample_selection_report.csv (06_Quality_Control)": [
        ("patient_id, selected_sample, selected_type, selected_profiled", "Patients needing review of the sample choice"),
        ("other_eligible_samples / issue", "MULTIPLE_ELIGIBLE_SAMPLES, PROFILED_OVER_UNPROFILED_PREFERRED_TYPE, TYPE_FIRST_POLICY_*, SELECTED_SAMPLE_NOT_MUTATION_PROFILED"),
    ],
    "coverage_decision.json (06_Quality_Control)": [
        ("mutation_coverage.mode", "WES_SEQUENCED_LIST / WES_METADATA_ONLY / PANEL / UNDETERMINED / NO_SEQUENCED_LIST, with explanation, panels used, missing panel definitions, WXS entry counts, whether WXS entries equal the sequenced list, coverage_basis (assay_level_whole_exome_assumption for WES) and per_gene_depth_verified (always false: WES coverage is an assay-design assumption, not measured per-gene depth). WXS is a whole-exome designation, not a gene panel ID"),
        ("cna", "CNA mode (off/auto/required), whether it was used and why"),
    ],
    "patient_mutation_profiles.csv": [
        ("Patient_ID, Sample_ID, Boolean_Features", "Same as patient_id, sample_id, tags (brief column names)"),
        ("<GENE>_Variants / <GENE>_Classes", "Observed qualifying protein changes and their functional interpretations"),
    ],
}


def dictionary_rows():
    rows = []
    for table, cols in TABLE_COLUMNS.items():
        for c, d in cols:
            rows.append({"table": table, "column": c, "description": d})
    return rows


def feature_dictionary_rows():
    rows = []
    for f in profiles.FEATURES:
        rows.append({"feature": f, "gene": classify.FEATURE_GENE[f], "meaning": FEATURE_DOC[f]})
    return rows
