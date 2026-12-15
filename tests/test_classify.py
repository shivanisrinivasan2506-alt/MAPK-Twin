import pytest

from mapk_twin import classify as c


def call(g, p, vc, **kw):
    return c.classify_variant(g, p, vc, c.Policy(**kw) if kw else c.DEFAULT_POLICY)


@pytest.mark.parametrize("p,vc,feat,interp", [
    ("L858R", "Missense_Mutation", "EGFR_act", "ACTIVATING_SENSITISING"),
    ("E746_A750del", "In_Frame_Del", "EGFR_act", "ACTIVATING_SENSITISING"),
    ("L747_P753delinsS", "In_Frame_Del", "EGFR_act", "ACTIVATING_SENSITISING"),
    ("G719S", "Missense_Mutation", "EGFR_act", "ACTIVATING_SENSITISING_UNCOMMON"),
    ("L861Q", "Missense_Mutation", "EGFR_act", "ACTIVATING_SENSITISING_UNCOMMON"),
    ("T790M", "Missense_Mutation", "", "RESISTANCE_ASSOCIATED"),
    ("C797S", "Missense_Mutation", "", "RESISTANCE_ASSOCIATED"),
    ("D770_N771insG", "In_Frame_Ins", "EGFR_ex20ins", "ACTIVATING_TKI_INSENSITIVE"),
    ("A767_V769dup", "In_Frame_Ins", "EGFR_ex20ins", "ACTIVATING_TKI_INSENSITIVE"),
    ("A763_Y764insFQEA", "In_Frame_Ins", "", "EXON20_INS_TKI_SENSITIVE_POTENTIAL"),
    ("R521K", "Missense_Mutation", "", "UNCERTAIN"),
    ("E746Afs*5", "Frame_Shift_Del", "", "UNCERTAIN"),
])
def test_egfr(p, vc, feat, interp):
    r = call("EGFR", p, vc)
    assert (r.feature, r.functional_interpretation) == (feat, interp)


def test_egfr_exon20_is_not_the_same_class_as_sensitising():
    assert call("EGFR", "D770_N771insG", "In_Frame_Ins").feature != call("EGFR", "L858R", "Missense_Mutation").feature
    assert call("EGFR", "A763_Y764insFQEA", "In_Frame_Ins").rule_id != call("EGFR", "D770_N771insG", "In_Frame_Ins").rule_id


def test_fqea_policy_switch():
    assert call("EGFR", "A763_Y764insFQEA", "In_Frame_Ins", ex20_fqea_like_as_egfr_act=True).feature == "EGFR_act"


@pytest.mark.parametrize("p,feat", [("G12C", "KRAS_G12C"), ("G12D", "KRAS_act"), ("G12V", "KRAS_act"), ("G12A", "KRAS_act"),
                                    ("G12S", "KRAS_act"), ("G12F", "KRAS_act"), ("G13C", "KRAS_act"), ("G13D", "KRAS_act"),
                                    ("Q61H", "KRAS_act"), ("A146T", "KRAS_act"), ("K117N", "KRAS_act"), ("K5N", ""), ("R68S", "")])
def test_kras(p, feat):
    assert call("KRAS", p, "Missense_Mutation").feature == feat


def test_kras_g12c_distinct_and_individual_changes_preserved():
    a, b = call("KRAS", "G12C", "Missense_Mutation"), call("KRAS", "G12D", "Missense_Mutation")
    assert a.feature != b.feature and a.protein_change == "G12C" and b.protein_change == "G12D"
    assert a.functional_interpretation != b.functional_interpretation


def test_kras_unlisted_missense_not_forced():
    r = call("KRAS", "K5N", "Missense_Mutation")
    assert r.feature == "" and r.qualifying and r.functional_interpretation == "UNCERTAIN"


def test_braf_exact_v600e_only():
    assert call("BRAF", "V600E", "Missense_Mutation").feature == "BRAF_V600E"
    for p in ("V600K", "V600M", "V600R", "V600D"):
        r = call("BRAF", p, "Missense_Mutation")
        assert r.feature == "" and r.rule_id == "BRAF_V600_OTHER" and r.qualifying
    assert call("BRAF", "V600K", "Missense_Mutation", v600_non_e_as_v600e=True).feature == "BRAF_V600E"


@pytest.mark.parametrize("p,rule", [("G469A", "BRAF_CLASS2"), ("K601E", "BRAF_CLASS2"), ("G466V", "BRAF_CLASS3"),
                                    ("D594G", "BRAF_CLASS3"), ("N581S", "BRAF_CLASS3"), ("P403L", "BRAF_OTHER_MISSENSE")])
def test_braf_non_v600_preserved_not_mapped(p, rule):
    r = call("BRAF", p, "Missense_Mutation")
    assert r.rule_id == rule and r.feature == "" and r.qualifying


@pytest.mark.parametrize("p,vc,feat", [("R1306*", "Nonsense_Mutation", "NF1_loss"), ("K1423fs", "Frame_Shift_Del", "NF1_loss"),
                                       ("X1234_splice", "Splice_Site", ""), ("M1?", "Translation_Start_Site", ""),
                                       ("K1423E", "Missense_Mutation", ""), ("A100T", "Missense_Mutation", ""),
                                       ("L100_E101del", "In_Frame_Del", "")])
def test_nf1(p, vc, feat):
    assert call("NF1", p, vc).feature == feat


def test_nf1_missense_is_vus_and_truncation_makes_no_biallelic_claim():
    assert call("NF1", "K1423E", "Missense_Mutation").functional_interpretation == "UNCERTAIN_VUS"
    assert "biallelic" in call("NF1", "R1306*", "Nonsense_Mutation").mapping_justification
    assert call("NF1", "X1_splice", "Splice_Site").feature == ""
    assert call("NF1", "M1?", "Translation_Start_Site").feature == ""
    assert call("NF1", "X1_splice", "Splice_Site", splice_site_as_nf1_loss=True).feature == "NF1_loss"
    assert call("NF1", "M1?", "Translation_Start_Site", tss_as_nf1_loss=True).feature == "NF1_loss"


@pytest.mark.parametrize("vc", ["Silent", "Intron", "3'UTR", "5'Flank", "Splice_Region", "RNA", ""])
def test_nonqualifying_classes_kept_but_not_mutations(vc):
    r = call("KRAS", "G12D", vc)
    assert not r.qualifying and r.feature == "" and r.rule_id == "NONQUALIFYING_CLASS"


def test_every_rule_has_evidence_trail_and_pending_status():
    for rid, m in c.RULE_CATALOG.items():
        assert m["evidence_status"] == c.PENDING and m["confidence"] in {"high", "medium", "low"} and m["mapping_justification"]
        assert m["default_feature"] == "" or m["default_feature"] in c.FEATURE_GENE


def test_features_are_in_model_vocabulary():
    from mapk_twin import model
    for f in c.FEATURE_GENE:
        assert f in model.MUTATION_TAGS
    assert set(model.MUTATION_TAGS) == set(c.FEATURE_GENE)


def test_hgvsp_three_letter_fallback():
    assert c.hgvsp_to_short("p.Leu858Arg") == "L858R" and c.hgvsp_to_short("p.Arg1306Ter") == "R1306*"
    assert c.hgvsp_to_short("p.Glu746_Ala750del") == "p.Glu746_Ala750del".replace("p.", "")


def test_nf1_mapping_table_separates_primary_and_sensitivity_policy():
    rules = {r["rule_id"]: r for r in c.mapping_table()}
    for rid in ("NF1_SPLICE_SITE", "NF1_TSS"):
        assert rules[rid]["feature_under_default_policy"] == ""
        assert rules[rid]["feature_under_potential_nf1_sensitivity"] == "NF1_loss"
