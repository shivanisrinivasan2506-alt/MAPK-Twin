import pandas as pd
import pytest

from mapk_twin import classify, model, profiles, samples, sweep, variants
from mapk_twin.patients import load_cohort


def master(ids, seq=None):
    cs = pd.DataFrame({"SAMPLE_ID": ids, "PATIENT_ID": [i[:12] for i in ids]})
    return samples.build_sample_master(cs, seq)


def maf(rows):
    return pd.DataFrame(rows, columns=["Hugo_Symbol", "Tumor_Sample_Barcode", "HGVSp_Short", "Variant_Classification"])


def prof(ids, rows, seq, **kw):
    m = master(ids, seq)
    ann = variants.annotate_variants(maf(rows), m)
    cov = profiles.gene_coverage(m["sample_id"], seq)
    return profiles.build_profiles(m, ann, cov, **kw).set_index("sample_id")


A, B, C, D = "TCGA-AA-0001-01", "TCGA-AA-0002-01", "TCGA-AA-0003-01", "TCGA-AA-0004-01"


def test_three_state_status():
    p = prof([A, B, C], [("EGFR", A, "L858R", "Missense_Mutation")], seq={A, B})
    assert p.loc[A, "EGFR_Status"] == "MUTATED"
    assert p.loc[B, "EGFR_Status"] == "NO_DETECTED_MUTATION"   # sequenced, nothing found
    assert p.loc[C, "EGFR_Status"] == "UNKNOWN"                # not in sequenced list: NOT wild type


def test_missing_mutation_data_is_never_wild_type():
    p = prof([A, B], [], seq=None)  # no coverage information at all
    assert (p[[f"{g}_Status" for g in classify.TARGET_GENES]] == "UNKNOWN").all().all()
    assert (p[profiles.FEATURES] == "UNKNOWN").all().all()


def test_unknown_features_not_converted_to_off():
    p = prof([A, C], [("KRAS", A, "G12D", "Missense_Mutation")], seq={A})
    assert p.loc[C, "KRAS_act"] == "UNKNOWN" and p.loc[C, "KRAS_G12C"] == "UNKNOWN"
    assert p.loc[A, "KRAS_act"] == "ON" and p.loc[A, "KRAS_G12C"] == "OFF"
    assert "KRAS_act" in p.loc[C, "unknown_tags"] and p.loc[C, "tags"] == ""


def test_only_silent_or_nonqualifying_records_means_no_detected_mutation():
    p = prof([A], [("KRAS", A, "G12D", "Silent"), ("EGFR", A, "L858R", "Intron")], seq={A})
    assert p.loc[A, "KRAS_Status"] == "NO_DETECTED_MUTATION" and p.loc[A, "EGFR_Status"] == "NO_DETECTED_MUTATION"
    assert p.loc[A, "tags"] == "" and "NONQUALIFYING_RECORDS:KRAS(n=1)" in p.loc[A, "Data_Quality_Flag"]


def test_non_target_gene_mutations_do_not_change_status():
    p = prof([A], [("TP53", A, "R175H", "Missense_Mutation")], seq={A})
    assert (p.loc[A, [f"{g}_Status" for g in classify.TARGET_GENES]] == "NO_DETECTED_MUTATION").all()


def test_multiple_variants_in_one_gene_all_preserved():
    p = prof([A], [("NF1", A, "R1306*", "Nonsense_Mutation"), ("NF1", A, "K1423E", "Missense_Mutation")], seq={A})
    assert p.loc[A, "NF1_Variants"] == "R1306*;K1423E"
    assert p.loc[A, "NF1_loss"] == "ON" and "MULTIPLE_VARIANTS:NF1(n=2)" in p.loc[A, "Data_Quality_Flag"]
    assert "NF1:K1423E" in p.loc[A, "Unmapped_Variants"]


def test_mutated_gene_with_only_unmapped_variant_is_off_but_flagged():
    p = prof([A], [("BRAF", A, "V600K", "Missense_Mutation")], seq={A})
    assert p.loc[A, "BRAF_Status"] == "MUTATED" and p.loc[A, "BRAF_V600E"] == "OFF"
    assert "UNMAPPED_VARIANTS_PRESENT" in p.loc[A, "Data_Quality_Flag"] and p.loc[A, "Unmapped_Variants"] == "BRAF:V600K"


def test_kras_g12c_vs_other_and_ex20_features():
    p = prof([A, B, C], [("KRAS", A, "G12C", "Missense_Mutation"), ("KRAS", B, "G12D", "Missense_Mutation"),
                         ("EGFR", C, "D770_N771insG", "In_Frame_Ins")], seq={A, B, C})
    assert p.loc[A, "tags"] == "KRAS_G12C" and p.loc[B, "tags"] == "KRAS_act" and p.loc[C, "tags"] == "EGFR_ex20ins"


def test_mutation_record_without_coverage_is_flagged_but_mutated():
    p = prof([A], [("EGFR", A, "L858R", "Missense_Mutation")], seq=set())
    assert p.loc[A, "EGFR_Status"] == "MUTATED" and "MUTATION_RECORD_WITHOUT_COVERAGE:EGFR" in p.loc[A, "Data_Quality_Flag"]


def test_unlinked_barcode_not_silently_prefix_matched():
    m = master([A], {A})
    ann = variants.annotate_variants(maf([("KRAS", "TCGA-AA-0001-01A", "G12D", "Missense_Mutation")]), m)
    assert not ann["linked"].any() and not ann["in_selected_cohort"].any()


def test_only_selected_sample_mutations_enter_profile():
    ids = ["TCGA-AA-0001-01", "TCGA-AA-0001-06"]
    p = prof(ids, [("KRAS", ids[1], "G12C", "Missense_Mutation")], seq=set(ids))
    assert list(p.index) == [ids[0]] and p.loc[ids[0], "KRAS_Status"] == "NO_DETECTED_MUTATION"


def test_nf1_cna_kept_separate_from_mutation_evidence():
    p = prof([A, B], [], seq={A, B}, cna_nf1={A: "-2", B: "0"})
    assert p.loc[A, "NF1_CNA_Status"] == "DEEP_DELETION" and p.loc[A, "NF1_loss"] == "OFF"
    assert "NF1_DEEP_DELETION_NOT_MODELLED" in p.loc[A, "Data_Quality_Flag"]
    p2 = prof([A], [], seq={A}, cna_nf1={A: "-2"}, nf1_cna_as_loss=True)
    assert p2.loc[A, "NF1_loss"] == "ON" and p2.loc[A, "NF1_Status"] == "NO_DETECTED_MUTATION"


def test_cna_reader_rejects_non_discrete(tmp_path):
    f = tmp_path / "cna.txt"
    f.write_text("Hugo_Symbol\tEntrez_Gene_Id\tS1\tS2\nNF1\t4763\t-2\t0.37\n")
    with pytest.raises(ValueError):
        profiles.read_cna_gene(f, "NF1")
    f.write_text("Hugo_Symbol\tEntrez_Gene_Id\tS1\tS2\nNF1\t4763\t-2\t0\n")
    assert profiles.read_cna_gene(f, "NF1") == {"S1": "-2", "S2": "0"}


# ---------------- full-cohort statistics
def _cohort():
    ids = [f"TCGA-AA-{i:04d}-01" for i in range(1, 11)]
    rows = [("KRAS", ids[0], "G12C", "Missense_Mutation"), ("KRAS", ids[1], "G12D", "Missense_Mutation"),
            ("EGFR", ids[2], "L858R", "Missense_Mutation"), ("BRAF", ids[3], "V600K", "Missense_Mutation")]
    return prof(ids, rows, seq=set(ids[:8])).reset_index()   # ids[8], ids[9] unprofiled


def test_frequencies_use_profiled_denominator_and_all_samples():
    p = _cohort()
    ms = profiles.mutation_summary(p).set_index("gene")
    assert ms.loc["KRAS", "n_samples"] == 10 and ms.loc["KRAS", "n_profiled"] == 8
    assert ms.loc["KRAS", "n_mutated"] == 2 and ms.loc["KRAS", "mutated_fraction_of_profiled"] == 0.25
    assert ms.loc["KRAS", "n_unknown"] == 2
    fs = profiles.feature_summary(p).set_index("feature")
    assert fs.loc["KRAS_G12C", "n_ON"] == 1 and fs.loc["KRAS_G12C", "n_UNKNOWN"] == 2


def test_genotype_classes_cover_every_patient():
    p = _cohort()
    assert profiles.genotype_classes(p)["n_patients"].sum() == len(p) == 10


def test_representative_subset_is_separate_from_full_cohort():
    p = _cohort()
    sub = profiles.representative_patients(p, per_class=1)
    assert len(sub) < len(p) and len(p) == 10   # subset never replaces the cohort


# ---------------- boolean inputs & simulation with unknowns
def test_boolean_input_columns_and_app_compat(tmp_path):
    p = _cohort()
    bi = profiles.boolean_inputs(p)
    f = tmp_path / "b.csv"
    bi.to_csv(f, index=False)
    back = load_cohort(f)
    assert list(back.columns[:6]) == ["patient_id", "sample_id", "source", "tags", "genotype", "notes"]
    assert {"unknown_tags", "KRAS_Status", "KRAS_act", "Data_Quality_Flag"} <= set(back.columns)
    assert back["patient_id"].is_unique and len(back) == 10


def test_tri_simulation_unknown_is_indeterminate_not_off():
    assert model.prolif_tri(["EGFR_act"], [], ["EGFRi"]) == "OFF"
    assert model.prolif_tri([], ["KRAS_act"], ["EGFRi"]) == "INDETERMINATE"   # depends on the unknown
    assert model.prolif_tri([], ["KRAS_act"], ["MEKi"]) == "OFF"               # outcome same either way
    assert model.prolif_tri([], [], []) == "ON"
    assert model.simulate_tri([], ["KRAS_act"], ["EGFRi"])["RAS"] == "?"


def test_exon20_ins_not_blocked_by_conventional_tki_but_by_mek():
    assert model.proliferating(["EGFR_ex20ins"], ["EGFRi"]) is True
    assert model.proliferating(["EGFR_ex20ins"], ["MEKi"]) is False
    assert model.proliferating(["EGFR_act"], ["EGFRi"]) is False


def test_cohort_outcomes_cover_all_patients_and_match_direct_simulation():
    p = _cohort()
    out = sweep.cohort_outcomes(p, max_combo=2)
    assert len(out) == len(p)
    for r in p.itertuples():
        on, unk = r.tags.split(";") if r.tags else [], r.unknown_tags.split(";") if r.unknown_tags else []
        assert out.loc[r.patient_id, "EGFRi"] == model.prolif_tri(on, unk, ["EGFRi"])
        assert out.loc[r.patient_id, "EGFRi+MEKi"] == model.prolif_tri(on, unk, ["EGFRi", "MEKi"])
    summ = sweep.outcome_summary(out)
    assert (summ[["ON", "OFF", "INDETERMINATE"]].sum(axis=1) == len(p)).all()   # no patient silently dropped
    cls = sweep.class_outcomes(p, out)
    assert cls["n_patients"].sum() == len(p)


def test_boolean_sweep_refuses_cohorts_with_unknowns():
    with pytest.raises(ValueError):
        sweep.sweep(_cohort())


def test_heatmap_tri_builds():
    from mapk_twin import viz
    p = _cohort()
    out = sweep.cohort_outcomes(p)
    cls = sweep.class_outcomes(p, out)
    assert len(viz.heatmap_tri(cls, [c for c in cls.columns if c not in ("baseline", "n_patients")]).data) == 1
    fig = viz.network_figure({"GF": True, "EGFR": None, "RAS": False, "RAF": False, "MEK": False, "ERK": False, "PROLIF": False},
                             [], [], "t", unknown=["EGFR_act"])
    assert len(fig.data) == 1


def test_nf1_potential_only_variant_is_feature_unknown_in_primary_and_on_in_sensitivity():
    ids = [A, B, C]
    rows = [
        ("NF1", A, "X548_splice", "Splice_Site"),
        ("NF1", B, "R1306*", "Nonsense_Mutation"),
        ("NF1", B, "X1938_splice", "Splice_Site"),
    ]
    m = master(ids, set(ids))
    raw = maf(rows)
    raw["HGVSc"] = ["ENST00000358273.4:c.1642-2A>T", "", "ENST00000358273.4:c.5812+2T>A"]
    ann = variants.annotate_variants(raw, m)
    cov = profiles.gene_coverage(m["sample_id"], set(ids))

    primary = profiles.build_profiles(m, ann, cov).set_index("sample_id")
    assert primary.loc[A, "NF1_Status"] == "MUTATED"
    assert primary.loc[A, "NF1_loss"] == "UNKNOWN"
    assert "NF1_loss" in primary.loc[A, "unknown_tags"]
    assert "POTENTIAL_NF1_SPLICE_EFFECT" in primary.loc[A, "Feature_Unknown_Reasons"]
    assert primary.loc[A, "NF1_Potential_LOF_Variants"] == "X548_splice"
    assert primary.loc[B, "NF1_Status"] == "MUTATED"
    assert primary.loc[B, "NF1_loss"] == "ON"  # supported truncation takes precedence
    assert "NF1_loss" not in primary.loc[B, "unknown_tags"]

    sensitivity = profiles.build_profiles(m, ann, cov, nf1_potential_as_loss=True).set_index("sample_id")
    assert sensitivity.loc[A, "NF1_Status"] == "MUTATED"
    assert sensitivity.loc[A, "NF1_loss"] == "ON"
    assert sensitivity.loc[A, "model_scenario"] == "POTENTIAL_NF1_LOF_AS_ON_SENSITIVITY"
    assert primary.loc[A, "model_scenario"] == "CONSERVATIVE_PRIMARY"


def test_nf1_splice_position_descriptor_distinguishes_plus5_to_plus8():
    ids = [A, B]
    m = master(ids, set(ids))
    raw = maf([
        ("NF1", A, "X548_splice", "Splice_Site"),
        ("NF1", B, "X1938_splice", "Splice_Site"),
    ])
    raw["HGVSc"] = ["ENST00000358273.4:c.1642-2A>T", "ENST00000358273.4:c.5812+5_5812+8del"]
    ann = variants.annotate_variants(raw, m)
    classes = dict(zip(ann["Sample_ID"], ann["splice_position_class"]))
    assert classes[A] == "CANONICAL_SPLICE_JUNCTION"
    assert classes[B] == "NONCANONICAL_NEAR_SPLICE_REGION"
    assert "outside canonical" in ann.loc[ann["Sample_ID"] == B, "mapping_justification"].iloc[0]


def test_nf1_eleven_potential_only_and_one_overlap_patient_scenario():
    ids = [f"TCGA-ZZ-{i:04d}-01" for i in range(1, 13)]
    rows = [("NF1", sid, f"X{i}_splice", "Splice_Site") for i, sid in enumerate(ids, start=1)]
    rows.append(("NF1", ids[0], "R1306*", "Nonsense_Mutation"))  # one supported+potential overlap
    m = master(ids, set(ids))
    raw = maf(rows)
    raw["HGVSc"] = [f"ENST00000358273.4:c.{1000+i}-2A>T" for i in range(12)] + [""]
    ann = variants.annotate_variants(raw, m)
    cov = profiles.gene_coverage(m["sample_id"], set(ids))

    primary = profiles.build_profiles(m, ann, cov)
    potential_only = primary[primary["patient_id"].isin([sid[:12] for sid in ids[1:]])]
    overlap = primary[primary["patient_id"] == ids[0][:12]]
    assert len(potential_only) == 11
    assert (potential_only["NF1_Status"] == "MUTATED").all()
    assert (potential_only["NF1_loss"] == "UNKNOWN").all()
    assert potential_only["Feature_Unknown_Reasons"].str.contains("POTENTIAL_NF1_SPLICE_EFFECT").all()
    assert len(overlap) == 1 and overlap.iloc[0]["NF1_loss"] == "ON"

    sensitivity = profiles.build_profiles(m, ann, cov, nf1_potential_as_loss=True)
    assert (sensitivity["NF1_loss"] == "ON").all()
    assert set(sensitivity["sample_id"]) == set(primary["sample_id"])
