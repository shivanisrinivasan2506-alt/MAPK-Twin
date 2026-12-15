"""Tests for the mutation mapping, cohort building, sweeps and plots.

The MAF below is a tiny SYNTHETIC fixture written for the tests, not TCGA data.
"""
import pandas as pd
import pytest

from mapk_twin import model, patients, sweep, viz


@pytest.mark.parametrize(
    "gene,p,vc,tag",
    [
        ("EGFR", "p.L858R", "Missense_Mutation", "EGFR_act"),
        ("EGFR", "p.E746_A750del", "In_Frame_Del", "EGFR_act"),
        ("EGFR", "p.L747_P753delinsS", "In_Frame_Del", "EGFR_act"),
        ("EGFR", "p.G719A", "Missense_Mutation", "EGFR_act"),
        ("EGFR", "p.D770_N771insG", "In_Frame_Ins", "EGFR_ex20ins"),  # changed from EGFR_act: exon-20 ins are TKI-insensitive
        ("EGFR", "p.R521K", "Missense_Mutation", None),
        ("EGFR", "p.T790M", "Missense_Mutation", None),
        ("KRAS", "p.G12C", "Missense_Mutation", "KRAS_G12C"),
        ("KRAS", "p.G12D", "Missense_Mutation", "KRAS_act"),
        ("KRAS", "p.Q61H", "Missense_Mutation", "KRAS_act"),
        ("KRAS", "p.K5N", "Missense_Mutation", None),
        ("BRAF", "p.V600E", "Missense_Mutation", "BRAF_V600E"),
        ("BRAF", "p.G469A", "Missense_Mutation", None),
        ("NF1", "p.R1306*", "Nonsense_Mutation", "NF1_loss"),
        ("NF1", "p.A100T", "Missense_Mutation", None),
        ("TP53", "p.R175H", "Missense_Mutation", None),
    ],
)
def test_mutation_to_tag(gene, p, vc, tag):
    assert patients.mutation_to_tag(gene, p, vc)[0] == tag


def test_exon20_and_v600k_are_flagged():
    assert patients.mutation_to_tag("EGFR", "p.D770_N771insG", "In_Frame_Ins")[1]
    assert patients.mutation_to_tag("BRAF", "p.V600K", "Missense_Mutation")[1]


@pytest.fixture
def maf():
    rows = [
        ("EGFR", "TCGA-AA-0001-01", "p.L858R", "Missense_Mutation"),
        ("TP53", "TCGA-AA-0001-01", "p.R175H", "Missense_Mutation"),
        ("KRAS", "TCGA-AA-0002-01", "p.G12C", "Missense_Mutation"),
        ("KRAS", "TCGA-AA-0003-01", "p.G12D", "Missense_Mutation"),
        ("KRAS", "TCGA-AA-0004-01", "p.G12V", "Missense_Mutation"),
        ("BRAF", "TCGA-AA-0005-01", "p.V600E", "Missense_Mutation"),
        ("NF1", "TCGA-AA-0006-01", "p.R1306*", "Nonsense_Mutation"),
        ("TP53", "TCGA-AA-0007-01", "p.R248Q", "Missense_Mutation"),
        ("KRAS", "TCGA-AA-0007-01", "p.G12D", "Silent"),
    ]
    return pd.DataFrame(rows, columns=["Hugo_Symbol", "Tumor_Sample_Barcode", "HGVSp_Short", "Variant_Classification"])


def test_profiles_from_maf(maf):
    prof = patients.profiles_from_maf(maf).set_index("patient_id")
    assert prof.loc["TCGA-AA-0001", "tags"] == "EGFR_act"
    assert prof.loc["TCGA-AA-0002", "tags"] == "KRAS_G12C"
    assert prof.loc["TCGA-AA-0003", "genotype"] == "KRAS_act"
    assert prof.loc["TCGA-AA-0006", "tags"] == "NF1_loss"
    # silent KRAS must not count; TP53 only -> none detected
    assert prof.loc["TCGA-AA-0007", "genotype"] == patients.NONE_LABEL
    assert prof["source"].eq("TCGA").all()


def test_select_cohort_is_reproducible_and_capped(maf):
    prof = patients.profiles_from_maf(maf)
    a = patients.select_cohort(prof, per_class=1, seed=3)
    b = patients.select_cohort(prof, per_class=1, seed=3)
    assert a.equals(b)
    assert (a["genotype"].value_counts() <= 1).all()


def test_maf_missing_columns_raises():
    with pytest.raises(KeyError):
        patients.profiles_from_maf(pd.DataFrame({"Hugo_Symbol": ["KRAS"]}))


def test_cohort_roundtrip(tmp_path):
    c = patients.synthetic_cohort()
    f = tmp_path / "c.csv"
    patients.save_cohort(c, f)
    back = patients.load_cohort(f)
    assert list(back["patient_id"]) == list(c["patient_id"])
    assert patients.parse_tags(back.loc[2, "tags"]) == patients.parse_tags(c.loc[2, "tags"])


def test_synthetic_cohort_is_labelled():
    c = patients.synthetic_cohort()
    assert (c["source"] == "SYNTHETIC").all()
    assert c["patient_id"].str.startswith("SYN-").all()


def test_sweep_matches_direct_simulation():
    c = patients.synthetic_cohort()
    res = sweep.sweep(c, max_combo=2)
    assert res.shape[0] == len(c)
    for r in c.itertuples():
        muts = patients.parse_tags(r.tags)
        assert res.loc[r.patient_id, "EGFRi"] == model.proliferating(muts, ["EGFRi"])
        assert res.loc[r.patient_id, "EGFRi+MEKi"] == model.proliferating(muts, ["EGFRi", "MEKi"])


def test_sweep_personalisation_differs_across_patients():
    """The core story: same intervention, different virtual patients, different responses."""
    c = patients.synthetic_cohort()
    res = sweep.sweep(c)
    by = c.set_index("patient_id")["genotype"]
    egfr_mut = res[by == "EGFR_act"]["EGFRi"]
    kras_mut = res[by == "KRAS_act"]["EGFRi"]
    assert not egfr_mut.any()      # EGFR TKI suppresses EGFR-mutant
    assert kras_mut.all()          # but not KRAS-mutant


def test_universal_suppressors_flagged():
    res = sweep.sweep(patients.synthetic_cohort())
    assert {"MEKi", "ERKi"} <= set(sweep.universal_suppressors(res))
    assert "EGFRi" not in sweep.universal_suppressors(res)


def test_class_summary_and_labels():
    c = patients.synthetic_cohort()
    res = sweep.sweep(c)
    summ = sweep.class_summary(c, res)
    assert summ.loc["EGFR_act", "EGFRi"] == 1.0
    assert summ.loc["KRAS_act", "EGFRi"] == 0.0
    labels = sweep.response_labels(res)
    assert labels.loc["SYN-03", "EGFRi"] == "suppressed"
    assert labels.loc["SYN-07", "EGFRi"] == "persists"


def test_duplicate_patient_ids_rejected():
    c = patients.synthetic_cohort()
    dup = pd.concat([c, c.iloc[[0]]])
    with pytest.raises(ValueError):
        sweep.sweep(dup)


def test_figures_build():
    st_ = model.simulate(["KRAS_act"], ["EGFRi"])
    fig = viz.network_figure(st_, ["KRAS_act"], ["EGFRi"], "t")
    assert len(fig.data) == 1
    c = patients.synthetic_cohort()
    res = sweep.sweep(c)
    assert len(viz.heatmap_figure(res, c).data) == 1
