"""End-to-end pipeline on the SYNTHETIC fixture (software test only; says nothing about real TCGA data)."""
import json

import pandas as pd
import pytest

import synthetic_study as syn
from mapk_twin import pipeline, sweep
from mapk_twin.paths import Layout
from mapk_twin.patients import load_cohort


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("out")
    lay = Layout(root).ensure()
    syn.build(lay.raw)
    pipeline.run_sample_master(lay, syn.STUDY)
    pipeline.run_variants(lay, syn.STUDY)
    prof = pipeline.run_profiles(lay, syn.STUDY).set_index("patient_id")
    checks = pipeline.run_qc(lay, syn.STUDY, allow_synthetic=True)
    return lay, prof, checks


def P(n):
    return syn.P(n)


def test_cohort_is_built_from_sample_list_not_mutations(run):
    lay, prof, _ = run
    m = pipeline.load_master(lay)
    assert len(m) == len(syn.SAMPLES) == 15 and int(m["selected"].sum()) == 12 and len(prof) == 12
    assert P(2) in prof.index and P(3) in prof.index          # no / silent-only mutations: retained
    assert P(5) not in prof.index and P(14) not in prof.index  # metastasis-only and normal-only patients: excluded with reason
    ex = m[~m["selected"]].set_index("sample_id")["exclusion_reason"]
    assert ex[P(5) + "-06"].startswith("SAMPLE_TYPE_NOT_ELIGIBLE:06") and ex[P(14) + "-11"].startswith("SAMPLE_TYPE_NOT_ELIGIBLE:11")
    assert ex[P(4) + "-06"].startswith("SAMPLE_TYPE_NOT_ELIGIBLE:06 Metastatic")


def test_primary_selected_over_metastasis_with_conflicting_calls(run):
    _, prof, _ = run
    assert prof.loc[P(4), "tags"] == "KRAS_act"   # -01 (G12D), not the -06 G12C


def test_three_states_in_final_output(run):
    _, prof, _ = run
    assert prof.loc[P(2), "KRAS_Status"] == "NO_DETECTED_MUTATION" and prof.loc[P(3), "KRAS_Status"] == "NO_DETECTED_MUTATION"
    assert prof.loc[P(6), "KRAS_Status"] == "UNKNOWN" and prof.loc[P(6), "KRAS_act"] == "UNKNOWN"
    assert prof.loc[P(1), "EGFR_Status"] == "MUTATED"


def test_variant_specific_outcomes(run):
    _, prof, _ = run
    assert prof.loc[P(1), "tags"] == "EGFR_act" and prof.loc[P(7), "tags"] == "BRAF_V600E"
    assert prof.loc[P(8), "BRAF_V600E"] == "OFF" and prof.loc[P(8), "BRAF_Variants"] == "V600K;G469A"
    assert prof.loc[P(9), "tags"] == "NF1_loss" and prof.loc[P(9), "NF1_Variants"] == "R1306*;K1423E"
    assert prof.loc[P(10), "tags"] == "EGFR_ex20ins"
    assert prof.loc[P(11), "EGFR_Status"] == "MUTATED" and prof.loc[P(11), "tags"] == ""   # FQEA-like: preserved, not mapped
    assert prof.loc[P(12), "tags"] == "EGFR_act" and "EGFR:T790M" in prof.loc[P(12), "Unmapped_Variants"]
    assert prof.loc[P(16), "tags"] == "KRAS_G12C"


def test_curated_table_preserves_everything_including_unlinked(run):
    lay, *_ = run
    ann = pipeline.load_annotated(lay)
    assert len(ann) == sum(1 for m in syn.MUTS if m[0] in ("EGFR", "KRAS", "BRAF", "NF1"))
    assert (~ann["linked"]).sum() == 1
    for col in ("evidence_source", "confidence", "mapping_justification", "functional_interpretation", "boolean_feature", "rule_id"):
        assert col in ann.columns
    assert (ann["evidence_status"] == "PENDING_EXTERNAL_VERIFICATION").all()


def test_cleaned_full_maf_written_with_all_rows(run):
    lay, *_ = run
    clean = pd.read_csv(lay.processed / "cleaned_mutation_data.csv.gz", dtype=str)
    assert len(clean) == len(syn.MUTS) and "TP53" in set(clean["Hugo_Symbol"])   # non-target genes kept in the cleaned file


def test_all_expected_files_exist(run):
    lay, *_ = run
    for p in [lay.processed / "eligible_sample_master.csv", lay.processed / "excluded_samples.csv",
              lay.annotation / "curated_mutation_table.csv", lay.annotation / "mutation_to_boolean_mapping.csv",
              lay.annotation / "mutation_evidence_table.csv", lay.inputs / "tcga_luad_boolean_inputs.csv",
              lay.inputs / "patient_mutation_profiles.csv",
              lay.inputs / "tcga_luad_boolean_inputs_sensitivity_nf1_potential_on.csv",
              lay.inputs / "patient_mutation_profiles_sensitivity_nf1_potential_on.csv",
              lay.qc / "nf1_sensitivity_summary.csv", lay.qc / "nf1_potential_variant_review.csv",
              lay.inputs / "boolean_feature_dictionary.xlsx",
              lay.docs / "data_dictionary.xlsx", lay.qc / "validation_report.md", lay.qc / "quality_control_log.csv",
              lay.qc / "cohort_summary.csv", lay.qc / "mutation_summary.csv"]:
        assert p.exists(), p


def test_qc_passes_and_flags_synthetic_and_unlinked(run):
    lay, _, checks = run
    st = {c["check"]: c["status"] for c in checks}
    assert "FAIL" not in st.values(), st
    assert st["DATA_IS_NOT_SYNTHETIC"] == "WARN" and st["UNLINKED_MUTATION_BARCODES"] == "WARN"
    assert st["UNKNOWN_NOT_CONVERTED_TO_OFF"] == "PASS" and st["SELECTED_SAMPLES_REPRESENTED_EXACTLY_ONCE"] == "PASS"
    assert st["MUTATION_NEGATIVE_PROFILED_RETAINED"] == "PASS" and st["MUTATION_COVERAGE_DECISION"] == "PASS"
    assert st["NF1_POTENTIAL_ONLY_PRIMARY_UNKNOWN"] == "PASS"
    assert st["NF1_SUPPORTED_OVERLAP_REMAINS_ON"] == "PASS"
    assert st["NF1_POTENTIAL_SENSITIVITY_OUTPUT"] == "PASS"
    strict = pipeline.run_qc(lay, syn.STUDY, allow_synthetic=False)
    assert {c["check"]: c["status"] for c in strict}["DATA_IS_NOT_SYNTHETIC"] == "FAIL"


def test_synthetic_label_propagates_and_app_input_loads(run):
    lay, *_ = run
    c = load_cohort(lay.inputs / "tcga_luad_boolean_inputs.csv")
    assert (c["source"] == "SYNTHETIC").all()
    out = sweep.cohort_outcomes(c)
    assert len(out) == len(c) == 12


def test_wrong_study_id_rejected(tmp_path):
    lay = Layout(tmp_path).ensure()
    d = syn.build(lay.raw, study="other_study")
    (d / "meta_study.txt").write_text("cancer_study_identifier: not_the_same\n")
    with pytest.raises(ValueError):
        pipeline.run_sample_master(lay, "other_study")


def test_pointer_file_in_raw_dir_fails_qc(run, tmp_path):
    lay, prof, _ = run
    d = lay.study_dir(syn.STUDY)
    bad = d / "data_fake.txt"
    bad.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:ab\nsize 1\n")
    try:
        checks = pipeline.run_qc(lay, syn.STUDY, allow_synthetic=True)
        assert {c["check"]: c["status"] for c in checks}["RAW_FILES_ARE_NOT_LFS_POINTERS_OR_HTML"] == "FAIL"
    finally:
        bad.unlink()
