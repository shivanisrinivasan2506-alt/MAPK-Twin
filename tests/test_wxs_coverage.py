"""WXS (whole-exome designation) handling. SYNTHETIC inputs only; no real TCGA data is touched."""
import json

import pandas as pd

import synthetic_study as syn
from mapk_twin import classify, coverage, pipeline, samples
from mapk_twin.paths import Layout

WES_META = {"profile_description": "Mutation data from whole exome sequencing of 4 Lung Adenocarcinoma samples."}
IDS = ["A", "B", "C", "D"]


def mx(mut, cna=None):
    return pd.DataFrame({"SAMPLE_ID": IDS, "mutations": mut, "cna": cna or ["NA"] * 4})


def test_wes_metadata_plus_all_wxs_gives_wes_sequenced_list_with_assumption_recorded():
    cov, dec = coverage.build_coverage(IDS, set(IDS), WES_META, mx(["WXS"] * 4))
    assert dec.mode == "WES_SEQUENCED_LIST" and dec.panels_used == [] and dec.missing_definitions == []
    assert all(cov[g] == set(IDS) for g in classify.TARGET_GENES)
    assert dec.coverage_basis == "assay_level_whole_exome_assumption" and "NOT independently measured" in dec.explanation


def test_wxs_samples_match_sequenced_list_is_reported():
    _, dec = coverage.build_coverage(IDS, set(IDS), WES_META, mx(["WXS"] * 4))
    assert (dec.n_wxs_entries, dec.n_wxs_in_sequenced_list, dec.wxs_matches_sequenced_list) == (4, 4, True)
    _, dec = coverage.build_coverage(IDS, {"A", "B", "C"}, WES_META, mx(["WXS"] * 4))      # D is WXS but not on the list
    assert dec.wxs_matches_sequenced_list is False and "WARNING" in dec.explanation


def test_wxs_sample_not_on_sequenced_list_stays_uncovered():
    cov, _ = coverage.build_coverage(IDS, {"A", "B", "C"}, WES_META, mx(["WXS"] * 4))
    assert "D" not in cov["NF1"] and cov["NF1"] == {"A", "B", "C"}


def test_wxs_is_not_a_panel_id_so_panels_in_matrix_is_empty(tmp_path):
    f = tmp_path / "data_gene_panel_matrix.txt"
    f.write_text("SAMPLE_ID\tmutations\tcna\tsv\nS1\tWXS\tWXS\tNA\nS2\twxs\tNA\tWXS\nS3\tNA\tNA\tNA\n")
    assert samples.panels_in_matrix(f) == set()
    assert samples.mutation_panel_map(samples.read_gene_panel_matrix(f)) == {"S1": "", "S2": "", "S3": ""}
    a = samples.mutation_assay_counts(samples.read_gene_panel_matrix(f))
    assert a["wes"] == {"S1", "S2"} and a["na"] == {"S3"} and a["panel"] == {}


def test_wxs_without_wes_metadata_does_not_establish_coverage():
    cov, dec = coverage.build_coverage(IDS, set(IDS), {"profile_description": "Mutation data."}, mx(["WXS"] * 4))
    assert dec.mode == "UNDETERMINED" and all(not v for v in cov.values())


def test_targeted_panel_ids_still_use_panel_definitions(tmp_path):
    (tmp_path / "IMPACT.txt").write_text("stable_id: IMPACT\ngene_list: EGFR\tKRAS\n")
    cov, dec = coverage.build_coverage(IDS, set(IDS), WES_META, mx(["IMPACT", "IMPACT", "WXS", "WXS"]), tmp_path)
    assert dec.mode == "PANEL" and dec.panels_used == ["IMPACT"]            # WXS is never listed as a panel
    assert cov["NF1"] == {"C", "D"} and cov["EGFR"] == set(IDS)             # panel lacks NF1: A,B UNKNOWN; WXS samples covered


def test_missing_targeted_panel_definition_still_unknown(tmp_path):
    cov, dec = coverage.build_coverage(IDS, set(IDS), WES_META, mx(["GHOST"] * 4), tmp_path)
    assert dec.mode == "PANEL" and dec.missing_definitions == ["GHOST"] and all(not v for v in cov.values())


def test_wes_coverage_is_not_verified_per_gene_depth():
    _, dec = coverage.build_coverage(IDS, set(IDS), WES_META, mx(["WXS"] * 4))
    d = dec.as_dict()
    assert d["per_gene_depth_verified"] is False and d["coverage_basis"] == "assay_level_whole_exome_assumption"


def test_cna_coverage_stays_separate_from_mutation_coverage(tmp_path):
    ids = [s for s, _ in syn.SAMPLES]
    lay = Layout(tmp_path).ensure()
    syn.build(lay.raw, cna=True, panels={s: "WXS" for s, ok in syn.SAMPLES if ok})
    pipeline.run_sample_master(lay, syn.STUDY)
    pipeline.run_variants(lay, syn.STUDY)
    prof = pipeline.run_profiles(lay, syn.STUDY, "auto").set_index("patient_id")
    d = json.loads((lay.qc / "coverage_decision.json").read_text())
    assert d["mutation_coverage"]["mode"] == "WES_SEQUENCED_LIST" and d["mutation_coverage"]["wxs_matches_sequenced_list"] is True
    assert d["cna"]["n_cna_profiled"] < d["mutation_coverage"]["n_sequenced_samples"]          # not 1:1
    assert not (lay.raw / "reference_data" / "gene_panels" / "WXS.txt").exists()
    # P016: mutation-profiled (WXS) but not CNA-profiled -> NF1 CNA NOT_PROFILED, and no loss inferred from missing CNA
    assert prof.loc[syn.P(16), "NF1_CNA_Status"] == "NOT_PROFILED" and prof.loc[syn.P(16), "NF1_loss"] != "ON"
    assert prof.loc[syn.P(2), "NF1_CNA_Status"] == "DEEP_DELETION"
