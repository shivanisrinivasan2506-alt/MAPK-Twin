"""Sample-selection policy, gene-panel / WES coverage, CNA modes and QC regressions (SYNTHETIC inputs only)."""
import json

import pandas as pd
import pytest

import synthetic_study as syn
from mapk_twin import classify, coverage, pipeline, profiles, samples, variants
from mapk_twin.paths import Layout


def cs(ids):
    return pd.DataFrame({"SAMPLE_ID": ids, "PATIENT_ID": [i[:12] for i in ids]})


U01, P05 = "TCGA-AA-0001-01", "TCGA-AA-0001-05"


# ------------------------------------------------------------------ selection policy
def test_profiled_additional_primary_beats_unprofiled_primary_and_is_documented():
    m = samples.build_sample_master(cs([U01, P05]), sequenced_ids={P05})
    sel = m[m["selected"]].iloc[0]
    assert sel["sample_id"] == P05 and sel["selection_reason"] == "PROFILED_OVER_UNPROFILED_PREFERRED_TYPE"
    assert m.loc[m["sample_id"] == U01, "exclusion_reason"].item() == f"NOT_SELECTED_OTHER_SAMPLE_PREFERRED:{P05}"
    rep = samples.selection_report(m)
    assert len(rep) == 1 and "PROFILED_OVER_UNPROFILED_PREFERRED_TYPE" in rep.loc[0, "issue"] and "MULTIPLE_ELIGIBLE_SAMPLES" in rep.loc[0, "issue"]
    assert U01 in rep.loc[0, "other_eligible_samples"]


def test_type_first_policy_selects_unprofiled_primary_and_flags_it():
    m = samples.build_sample_master(cs([U01, P05]), sequenced_ids={P05}, policy=samples.SelectionPolicy(profiled_first=False))
    sel = m[m["selected"]].iloc[0]
    assert sel["sample_id"] == U01 and sel["selection_reason"] == "TYPE_FIRST_POLICY_UNPROFILED_OVER_PROFILED"
    assert "SELECTED_SAMPLE_NOT_MUTATION_PROFILED" in samples.selection_report(m).loc[0, "issue"]


def test_both_profiled_prefers_primary_01_over_05():
    m = samples.build_sample_master(cs([U01, P05]), sequenced_ids={U01, P05})
    sel = m[m["selected"]].iloc[0]
    assert sel["sample_id"] == U01 and sel["selection_reason"] == "PREFERRED_TYPE"


def test_unprofiled_only_patient_listed_for_review_with_no_alternative():
    m = samples.build_sample_master(cs([U01]), sequenced_ids=set())
    rep = samples.selection_report(m)
    assert list(rep["issue"]) == ["SELECTED_SAMPLE_NOT_MUTATION_PROFILED"]


def test_vial_tiebreak_reason_and_no_sequenced_list_skips_profile_criterion():
    ids = ["TCGA-AA-0002-01A", "TCGA-AA-0002-01B"]
    m = samples.build_sample_master(cs(ids), sequenced_ids={ids[1]})
    assert m[m["selected"]].iloc[0]["sample_id"] == ids[1]
    m = samples.build_sample_master(cs(ids), sequenced_ids=set(ids))
    assert m[m["selected"]].iloc[0]["selection_reason"] == "TIEBREAK_VIAL_OR_ID"
    m = samples.build_sample_master(cs([U01, P05]), sequenced_ids=None)
    assert m[m["selected"]].iloc[0]["sample_id"] == U01 and not m["profile_status_available"].any()


def test_metastatic_and_recurrent_never_enter_by_default_even_if_profiled():
    ids = ["TCGA-AA-0003-01", "TCGA-AA-0003-06", "TCGA-AA-0003-02", "TCGA-AA-0004-06"]
    m = samples.build_sample_master(cs(ids), sequenced_ids=set(ids))
    assert list(m.loc[m["selected"], "sample_id"]) == ["TCGA-AA-0003-01"]
    assert m[m["sample_id"].isin(ids[1:])]["exclusion_reason"].str.startswith("SAMPLE_TYPE_NOT_ELIGIBLE").all()
    assert "profiled" in samples.SelectionPolicy().describe() and "excluded by default" in samples.SelectionPolicy().describe()


def test_selection_flag_reaches_patient_profile():
    m = samples.build_sample_master(cs([U01, P05]), sequenced_ids={P05})
    ann = variants.annotate_variants(pd.DataFrame(columns=["Hugo_Symbol", "Tumor_Sample_Barcode", "HGVSp_Short", "Variant_Classification"]), m)
    cov, _ = coverage.build_coverage(m["sample_id"], {P05}, {"profile_description": "whole exome sequencing"})
    p = profiles.build_profiles(m, ann, cov)
    assert "SELECTION:PROFILED_OVER_UNPROFILED_PREFERRED_TYPE" in p.loc[0, "Data_Quality_Flag"] and p.loc[0, "sample_id"] == P05


# ------------------------------------------------------------------ coverage: WES / panels / unknown
WES = {"profile_description": "Mutation data from whole exome sequencing of 3 samples."}


def matrix(**rows):
    return pd.DataFrame({"SAMPLE_ID": list(rows), "mutations": list(rows.values())})


def test_wes_without_panels_covers_sequenced_samples_only():
    cov, dec = coverage.build_coverage(["A", "B", "C"], {"A", "B"}, WES, matrix(A="NA", B="", C="NA"))
    assert dec.mode == "WES_SEQUENCED_LIST" and all(cov[g] == {"A", "B"} for g in classify.TARGET_GENES)   # C (not sequenced) stays uncovered


def test_wes_metadata_only_when_matrix_missing_and_undetermined_without_wes_statement():
    cov, dec = coverage.build_coverage(["A"], {"A"}, WES, None)
    assert dec.mode == "WES_METADATA_ONLY" and cov["KRAS"] == {"A"}
    cov, dec = coverage.build_coverage(["A"], {"A"}, {"profile_description": "Mutation data."}, None)
    assert dec.mode == "UNDETERMINED" and all(not v for v in cov.values())
    cov, dec = coverage.build_coverage(["A"], {"A"}, {"profile_description": "Mutation data."}, matrix(A="NA"))
    assert dec.mode == "UNDETERMINED" and all(not v for v in cov.values())


def test_no_sequenced_list_means_nothing_established():
    cov, dec = coverage.build_coverage(["A"], None, WES, matrix(A="NA"))
    assert dec.mode == "NO_SEQUENCED_LIST" and all(not v for v in cov.values())


def test_panel_mode_gives_gene_level_coverage_from_definitions(tmp_path):
    (tmp_path / "SMALL.txt").write_text("stable_id: SMALL\ngene_list: EGFR\tKRAS\n")
    cov, dec = coverage.build_coverage(["A", "B"], {"A", "B"}, None, matrix(A="SMALL", B="SMALL"), tmp_path)
    assert dec.mode == "PANEL" and cov["EGFR"] == {"A", "B"} and cov["KRAS"] == {"A", "B"}
    assert cov["BRAF"] == set() and cov["NF1"] == set()          # panel lacks BRAF/NF1 -> UNKNOWN, not wild type


def test_missing_panel_definition_keeps_unknown_and_is_reported(tmp_path):
    cov, dec = coverage.build_coverage(["A"], {"A"}, WES, matrix(A="GHOST"), tmp_path)
    assert dec.mode == "PANEL" and dec.missing_definitions == ["GHOST"] and all(not v for v in cov.values())


def test_panel_mode_sample_without_panel_is_wes_only_if_metadata_says_so(tmp_path):
    (tmp_path / "P.txt").write_text("gene_list: EGFR\n")
    m = matrix(A="P", B="NA")
    cov, _ = coverage.build_coverage(["A", "B"], {"A", "B"}, WES, m, tmp_path)
    assert "B" in cov["KRAS"] and "A" not in cov["KRAS"]
    cov, _ = coverage.build_coverage(["A", "B"], {"A", "B"}, None, m, tmp_path)
    assert "B" not in cov["KRAS"]


def test_gene_panel_matrix_interpretation(tmp_path):
    f = tmp_path / "data_gene_panel_matrix.txt"
    f.write_text("SAMPLE_ID\tmutations\tcna\nS1\tNA\tNA\nS2\tIMPACT\tNA\nS3\t\tNA\n")
    assert samples.panels_in_matrix(f) == {"IMPACT"}
    assert samples.mutation_panel_map(samples.read_gene_panel_matrix(f)) == {"S1": "", "S2": "IMPACT", "S3": ""}
    f.write_text("SAMPLE_ID\tcna\nS1\tNA\n")
    with pytest.raises(ValueError):
        samples.panels_in_matrix(f)


def test_declared_count_parsed_from_file_text():
    assert samples.declared_count("Samples with mutation data (566 samples)") == 566
    assert samples.declared_count("no number here") is None


# ------------------------------------------------------------------ pipeline: coverage + CNA + QC regressions
def run(tmp_path, cna_mode="auto", **kw):
    lay = Layout(tmp_path).ensure()
    syn.build(lay.raw, **{k: v for k, v in kw.items() if k != "after"})
    pipeline.run_sample_master(lay, syn.STUDY)
    pipeline.run_variants(lay, syn.STUDY)
    if "after" in kw:
        kw["after"](lay)
    prof = pipeline.run_profiles(lay, syn.STUDY, cna_mode)
    return lay, prof.set_index("patient_id")


def test_pipeline_wes_decision_recorded(tmp_path):
    lay, prof = run(tmp_path)
    d = json.loads((lay.qc / "coverage_decision.json").read_text())
    assert d["mutation_coverage"]["mode"] == "WES_SEQUENCED_LIST" and d["cna"]["used"] is False
    assert prof.loc[syn.P(6), "KRAS_Status"] == "UNKNOWN" and prof.loc[syn.P(2), "KRAS_Status"] == "NO_DETECTED_MUTATION"


def test_pipeline_without_wes_statement_leaves_everything_unknown_and_qc_fails(tmp_path):
    lay, prof = run(tmp_path, wes=False)
    assert (prof.loc[syn.P(2), [f"{g}_Status" for g in classify.TARGET_GENES]] == "UNKNOWN").all()
    assert prof.loc[syn.P(1), "EGFR_Status"] == "MUTATED"          # a mutation record is still evidence
    checks = {c["check"]: c["status"] for c in pipeline.run_qc(lay, syn.STUDY, allow_synthetic=True)}
    assert checks["MUTATION_COVERAGE_DECISION"] == "FAIL" and checks["MUTATION_NEGATIVE_PROFILED_RETAINED"] == "WARN"


def test_pipeline_panel_mode_reads_reference_data_dir_not_study_dir(tmp_path):
    ids = [s for s, _ in syn.SAMPLES]
    panels = {s: "TINY" for s in ids}
    lay, prof = run(tmp_path, panels=panels, panel_defs={"TINY": ["EGFR", "KRAS"]})
    d = json.loads((lay.qc / "coverage_decision.json").read_text())["mutation_coverage"]
    assert d["mode"] == "PANEL" and d["panels_used"] == ["TINY"] and not d["missing_panel_definitions"]
    assert prof.loc[syn.P(2), "EGFR_Status"] == "NO_DETECTED_MUTATION" and prof.loc[syn.P(2), "BRAF_Status"] == "UNKNOWN"
    assert (lay.raw / "reference_data" / "gene_panels" / "TINY.txt").exists() and not (lay.study_dir(syn.STUDY) / "gene_panels").exists()


def test_pipeline_missing_panel_definition_unknown_and_qc_fail(tmp_path):
    panels = {s: "GHOST" for s, _ in syn.SAMPLES}
    lay, prof = run(tmp_path, panels=panels)
    assert (prof.loc[syn.P(2), [f"{g}_Status" for g in classify.TARGET_GENES]] == "UNKNOWN").all()
    checks = {c["check"]: c["status"] for c in pipeline.run_qc(lay, syn.STUDY, allow_synthetic=True)}
    assert checks["MUTATION_COVERAGE_DECISION"] == "FAIL"


def test_cna_off_by_default_when_file_absent_and_default_pipeline_does_not_touch_it(tmp_path):
    lay, prof = run(tmp_path, cna_mode="auto")
    assert (prof["NF1_CNA_Status"] == "NOT_ASSESSED").all()
    checks = {c["check"]: c["status"] for c in pipeline.run_qc(lay, syn.STUDY, allow_synthetic=True)}
    assert checks["NF1_CNA_STATUS"] == "WARN"


def test_cna_required_fails_when_missing_and_auto_uses_it_when_present(tmp_path):
    with pytest.raises(FileNotFoundError):
        run(tmp_path / "a", cna_mode="required")
    lay, prof = run(tmp_path / "b", cna_mode="auto", cna=True)
    assert prof.loc[syn.P(2), "NF1_CNA_Status"] == "DEEP_DELETION" and prof.loc[syn.P(2), "NF1_loss"] == "OFF"    # separate evidence
    assert prof.loc[syn.P(16), "NF1_CNA_Status"] == "NOT_PROFILED"                   # CNA coverage differs from mutation coverage
    assert prof.loc[syn.P(16), "NF1_Status"] == "NO_DETECTED_MUTATION" or prof.loc[syn.P(16), "NF1_Status"] == "UNKNOWN"
    assert json.loads((lay.qc / "coverage_decision.json").read_text())["cna"]["used"] is True


def test_cna_data_without_meta_or_wrong_datatype_is_rejected(tmp_path):
    def break_meta(lay):
        (lay.study_dir(syn.STUDY) / "meta_cna.txt").write_text("genetic_alteration_type: COPY_NUMBER_ALTERATION\ndatatype: LOG2-VALUE\n")
    with pytest.raises(ValueError):
        run(tmp_path / "a", cna=True, after=break_meta)
    def drop_meta(lay):
        (lay.study_dir(syn.STUDY) / "meta_cna.txt").unlink()
    with pytest.raises(FileNotFoundError):
        run(tmp_path / "b", cna=True, after=drop_meta)


def test_cna_off_ignores_present_cna_files(tmp_path):
    lay, prof = run(tmp_path, cna_mode="off", cna=True)
    assert (prof["NF1_CNA_Status"] == "NOT_ASSESSED").all()


def test_declared_counts_checked_against_parsed_ids(tmp_path):
    lay, prof = run(tmp_path, cna=True)
    assert {c["check"]: c["status"] for c in pipeline.run_qc(lay, syn.STUDY, allow_synthetic=True)}["CASE_LIST_COUNT:cases_sequenced"] == "PASS"
    p = lay.study_dir(syn.STUDY) / "case_lists" / "cases_sequenced.txt"
    p.write_text(p.read_text().replace("(12 samples)", "(99 samples)").replace("(14 samples)", "(99 samples)"))
    c = {c["check"]: c["status"] for c in pipeline.run_qc(lay, syn.STUDY, allow_synthetic=True)}
    assert c["CASE_LIST_COUNT:cases_sequenced"] == "FAIL"


# ------------------------------------------------------------------ QC regressions (sample preservation)
def _prep(tmp_path):
    lay = Layout(tmp_path).ensure()
    syn.build(lay.raw)
    pipeline.run_sample_master(lay, syn.STUDY)
    pipeline.run_variants(lay, syn.STUDY)
    pipeline.run_profiles(lay, syn.STUDY, "off")
    return lay


def checks_of(lay):
    return {c["check"]: c for c in pipeline.run_qc(lay, syn.STUDY, allow_synthetic=True)}


def test_mutation_negative_check_counts_only_explicit_no_detected_not_unknown(tmp_path):
    lay = _prep(tmp_path)
    c = checks_of(lay)
    assert c["MUTATION_NEGATIVE_PROFILED_RETAINED"]["status"] == "PASS"
    cs_ = pd.read_csv(lay.qc / "cohort_summary.csv").set_index("metric")["value"]
    prof = pd.read_csv(lay.inputs / "tcga_luad_boolean_inputs.csv", dtype=str)
    genes = [f"{g}_Status" for g in classify.TARGET_GENES]
    assert cs_["selected_samples_all_four_genes_NO_DETECTED_MUTATION"] == int((prof[genes] == "NO_DETECTED_MUTATION").all(axis=1).sum()) == 2
    assert cs_["selected_samples_with_at_least_one_UNKNOWN_gene"] == 1                    # P006 unprofiled: NOT counted as mutation-negative
    assert cs_["patients_with_at_least_one_qualifying_mutation"] == 9


def test_regression_old_check_counted_unknown_as_negative():
    """The v0.2 logic ('no gene MUTATED') would have counted the UNKNOWN sample too: 3 instead of 2."""
    prof = pd.DataFrame({f"{g}_Status": ["NO_DETECTED_MUTATION", "UNKNOWN", "MUTATED"] for g in classify.TARGET_GENES})
    genes = list(prof.columns)
    old = int((prof[genes] != "MUTATED").all(axis=1).sum())
    new = int((prof[genes] == "NO_DETECTED_MUTATION").all(axis=1).sum())
    assert (old, new) == (2, 1)


def test_dropping_a_mutation_negative_sample_makes_qc_fail(tmp_path):
    lay = _prep(tmp_path)
    f = lay.inputs / "tcga_luad_boolean_inputs.csv"
    df = pd.read_csv(f, dtype=str, keep_default_na=False)
    pd.concat([df[df["patient_id"] != syn.P(2)]]).to_csv(f, index=False)           # simulate losing a mutation-negative sample
    c = checks_of(lay)
    assert c["MUTATION_NEGATIVE_PROFILED_RETAINED"]["status"] == "FAIL" and c["SELECTED_SAMPLES_REPRESENTED_EXACTLY_ONCE"]["status"] == "FAIL"


def test_wrong_status_for_mutation_negative_sample_makes_qc_fail(tmp_path):
    lay = _prep(tmp_path)
    f = lay.inputs / "tcga_luad_boolean_inputs.csv"
    df = pd.read_csv(f, dtype=str, keep_default_na=False)
    df.loc[df["patient_id"] == syn.P(2), "KRAS_Status"] = "UNKNOWN"
    df.to_csv(f, index=False)
    assert checks_of(lay)["MUTATION_NEGATIVE_PROFILED_RETAINED"]["status"] == "FAIL"


def test_duplicate_profile_row_makes_qc_fail(tmp_path):
    lay = _prep(tmp_path)
    f = lay.inputs / "tcga_luad_boolean_inputs.csv"
    df = pd.read_csv(f, dtype=str, keep_default_na=False)
    pd.concat([df, df.iloc[[0]]]).to_csv(f, index=False)
    assert checks_of(lay)["SELECTED_SAMPLES_REPRESENTED_EXACTLY_ONCE"]["status"] == "FAIL"


def test_zero_mutation_negative_samples_is_a_warning_not_a_pass(tmp_path):
    lay = _prep(tmp_path)
    ann_p = lay.annotation / "curated_mutation_table.csv"
    master = pipeline.load_master(lay)
    sel_ids = master.loc[master["selected"], "sample_id"]
    ann = pd.read_csv(ann_p, dtype=str, keep_default_na=False)
    fake = ann.iloc[[0]].copy()
    rows = []
    for s in sel_ids:
        r = ann.iloc[0].copy()
        r["Sample_ID"] = s
        rows.append(r)
    pd.DataFrame(rows).to_csv(ann_p, index=False)       # pretend every selected sample has a qualifying variant
    assert checks_of(lay)["MUTATION_NEGATIVE_PROFILED_RETAINED"]["status"] == "WARN"


def test_selection_report_file_and_qc_entry_exist(tmp_path):
    lay = _prep(tmp_path)
    assert (lay.qc / "sample_selection_report.csv").exists()
    assert "SAMPLE_SELECTION_REPORT" in checks_of(lay)


def test_full_cohort_row_preservation_through_to_boolean_inputs(tmp_path):
    lay = _prep(tmp_path)
    master = pipeline.load_master(lay)
    bi = pd.read_csv(lay.inputs / "tcga_luad_boolean_inputs.csv", dtype=str)
    assert set(bi["sample_id"]) == set(master.loc[master["selected"], "sample_id"]) and len(bi) == int(master["selected"].sum())
