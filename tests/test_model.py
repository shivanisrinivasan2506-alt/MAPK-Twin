"""Truth-table validation of the Boolean model (Person 2's core deliverable)."""
from itertools import chain, combinations

import pytest

from mapk_twin import model


@pytest.mark.parametrize(
    "name,muts,inhs,expected,why", model.KNOWN_BIOLOGY, ids=[k[0] for k in model.KNOWN_BIOLOGY]
)
def test_known_biology(name, muts, inhs, expected, why):
    assert model.proliferating(muts, inhs) is expected, why


def test_no_ligand_wildtype_is_off():
    assert model.proliferating([], [], ligand=False) is False


def test_no_ligand_does_not_stop_mutant_drivers():
    assert model.proliferating(["KRAS_act"], [], ligand=False) is True
    assert model.proliferating(["EGFR_act"], [], ligand=False) is True


@pytest.mark.parametrize("muts", [[], ["EGFR_act"], ["KRAS_act"], ["KRAS_G12C"], ["BRAF_V600E"], ["NF1_loss"]])
@pytest.mark.parametrize("inh", ["MEKi", "ERKi"])
def test_downstream_inhibitors_are_universal(muts, inh):
    """Documents the model artefact: MEK/ERK inhibitors suppress every genotype."""
    assert model.proliferating(muts, [inh]) is False


def _subsets(items):
    return chain.from_iterable(combinations(items, k) for k in range(len(items) + 1))


def test_adding_an_inhibitor_never_increases_activity():
    for muts in _subsets(model.MUTATION_TAGS):
        for inhs in _subsets(model.INHIBITOR_TAGS):
            base = model.proliferating(muts, inhs)
            for extra in model.INHIBITOR_TAGS:
                if base is False:
                    assert model.proliferating(muts, set(inhs) | {extra}) is False


def test_converges_to_fixed_point_quickly():
    for muts in _subsets(model.MUTATION_TAGS):
        r = model.simulate_detailed(muts, ())
        assert r.fixed_point and r.cycle_length == 1
        assert r.steps <= len(model.NODES) + 1


def test_unknown_tags_raise():
    with pytest.raises(ValueError):
        model.simulate(["KRAS_G12Z"], [])
    with pytest.raises(ValueError):
        model.simulate([], ["notadrug"])


def test_simulate_returns_all_nodes():
    assert set(model.simulate([], [])) == set(model.NODES)


def test_edges_consistent_with_rules():
    for src, dst in model.EDGES:
        assert src in model.RULES[dst], f"{src} not used in rule for {dst}"
    for dst, rule in model.RULES.items():
        sources = {s for s, d in model.EDGES if d == dst}
        for node in model.NODES:
            if node != dst and node in rule.replace("(", " ").replace(")", " ").split():
                assert node in sources, f"rule for {dst} uses {node} but no edge exists"


def test_every_tag_has_target_and_label():
    for t in model.MUTATION_TAGS:
        assert t in model.MUTATION_TARGET and t in model.MUTATION_LABELS and t in model.MUTATION_SHORT
    for t in model.INHIBITOR_TAGS:
        assert t in model.INHIBITOR_TARGET and t in model.INHIBITOR_LABELS


def test_escape_drivers_counterfactual():
    assert model.escape_drivers(["KRAS_act"], ["EGFRi"]) == ["KRAS_act"]
    assert model.escape_drivers(["KRAS_act"], ["MEKi"]) == []
    assert model.escape_drivers([], ["G12Ci"]) == []  # no genotype to blame
    assert model.escape_drivers(["EGFR_act"], ["EGFR_ab"]) == ["EGFR_act"]


def test_explain_mentions_driver():
    assert "KRAS" in model.explain(["KRAS_act"], ["EGFRi"])
    assert "suppressed" in model.explain([], ["EGFRi"])
