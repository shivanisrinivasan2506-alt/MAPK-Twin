"""Boolean EGFR-RAS-MAPK model: single source of truth for the pathway logic.

Everything else (patient mapping, sweeps, plots, the Streamlit app, the tests)
imports from here, so the rules shown to the user are the rules that run.

Interface
---------
    simulate(mutations, inhibitors, ligand=True) -> dict[str, bool]

* ``mutations``  : iterable of tags from MUTATION_TAGS
* ``inhibitors`` : iterable of tags from INHIBITOR_TAGS
* ``ligand``     : state of the growth-factor input node (GF)

Update scheme: synchronous, starting from everything OFF (except GF), run until
a fixed point (or a cycle, which cannot occur in this feed-forward network but
is handled so that adding feedback later does not silently break things).

This is a pathway-logic prototype, NOT a validated clinical model.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# --------------------------------------------------------------------------
# Vocabulary
# --------------------------------------------------------------------------
NODES = ["GF", "EGFR", "RAS", "RAF", "MEK", "ERK", "PROLIF"]
INPUT_NODES = ["GF"]

MUTATION_TAGS = ["EGFR_act", "EGFR_ex20ins", "KRAS_act", "KRAS_G12C", "BRAF_V600E", "NF1_loss"]
INHIBITOR_TAGS = ["EGFRi", "EGFR_ab", "G12Ci", "RAFi", "MEKi", "ERKi"]

MUTATION_LABELS = {
    "EGFR_act": "EGFR activating, TKI-sensitising (L858R / exon19del / G719X / L861Q / S768I)",
    "EGFR_ex20ins": "EGFR exon-20 insertion (active, insensitive to conventional EGFR TKIs)",
    "KRAS_act": "KRAS activating (non-G12C: G12D/V/A, G13X, Q61X ...)",
    "KRAS_G12C": "KRAS G12C",
    "BRAF_V600E": "BRAF V600E",
    "NF1_loss": "NF1 loss of function",
}
MUTATION_SHORT = {
    "EGFR_act": "EGFR act.",
    "EGFR_ex20ins": "EGFR ex20ins",
    "KRAS_act": "KRAS act.",
    "KRAS_G12C": "KRAS G12C",
    "BRAF_V600E": "BRAF V600E",
    "NF1_loss": "NF1 loss",
}
INHIBITOR_LABELS = {
    "EGFRi": "Conventional EGFR kinase inhibitor (TKI-type; not exon-20-targeted)",
    "EGFR_ab": "Anti-EGFR antibody (ligand-blocking)",
    "G12Ci": "KRAS G12C inhibitor",
    "RAFi": "RAF inhibitor",
    "MEKi": "MEK inhibitor",
    "ERKi": "ERK inhibitor",
}

# Which node each mutation / inhibitor acts on (used for drawing).
MUTATION_TARGET = {
    "EGFR_act": "EGFR",
    "EGFR_ex20ins": "EGFR",
    "KRAS_act": "RAS",
    "KRAS_G12C": "RAS",
    "NF1_loss": "RAS",
    "BRAF_V600E": "RAF",
}
INHIBITOR_TARGET = {
    "EGFRi": "EGFR",
    "EGFR_ab": "EGFR",
    "G12Ci": "RAS",
    "RAFi": "RAF",
    "MEKi": "MEK",
    "ERKi": "ERK",
}

# Signalling edges (for drawing; consistency with RULES is unit-tested).
EDGES = [
    ("GF", "EGFR"),
    ("EGFR", "RAS"),
    ("RAS", "RAF"),
    ("RAF", "MEK"),
    ("MEK", "ERK"),
    ("ERK", "PROLIF"),
]

# --------------------------------------------------------------------------
# Rules. Each is a Python boolean expression over node names, mutation tags
# and inhibitor tags. Evaluated with no builtins.
# --------------------------------------------------------------------------
RULES = {
    "EGFR": "((GF and not EGFR_ab) or EGFR_act or EGFR_ex20ins) and not (EGFRi and not EGFR_ex20ins)",
    "RAS": "EGFR or NF1_loss or KRAS_act or (KRAS_G12C and not G12Ci)",
    "RAF": "(RAS or BRAF_V600E) and not RAFi",
    "MEK": "RAF and not MEKi",
    "ERK": "MEK and not ERKi",
    "PROLIF": "ERK",
}

RULE_JUSTIFICATION = {
    "GF": "External input (growth-factor ligand). Set by the `ligand` argument.",
    "EGFR": (
        "Active if ligand-bound (the antibody blocks this arm) or carrying an "
        "activating mutation (ligand-independent; the antibody does not block this). "
        "A conventional kinase inhibitor shuts off both, EXCEPT an exon-20 insertion "
        "(EGFR_ex20ins), which it does not block."
    ),
    "RAS": (
        "Driven by EGFR signalling, OR forced ON by NF1 loss (loss of the RAS-GAP "
        "brake) or an activating KRAS mutation. The G12C inhibitor only removes "
        "the G12C allele's contribution."
    ),
    "RAF": "Driven by RAS, OR by BRAF V600E (RAS-independent). RAF inhibitor forces OFF.",
    "MEK": "Activated by RAF. MEK inhibitor forces OFF.",
    "ERK": "Activated by MEK. ERK inhibitor forces OFF.",
    "PROLIF": "Output readout: proliferation signal follows ERK.",
}

_COMPILED = {n: compile(expr, f"<rule {n}>", "eval") for n, expr in RULES.items()}
_UPDATE_ORDER = [n for n in NODES if n in RULES]


# --------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class SimResult:
    state: dict[str, bool]
    fixed_point: bool          # False if the run ended in a cycle
    steps: int                 # synchronous steps until repeat was detected
    cycle_length: int          # 1 for a fixed point
    trajectory: list[dict[str, bool]] = field(default_factory=list)


def _validate(tags, allowed, kind: str) -> frozenset[str]:
    tags = frozenset(tags)
    unknown = tags - set(allowed)
    if unknown:
        raise ValueError(
            f"Unknown {kind} tag(s): {sorted(unknown)}. Allowed: {list(allowed)}"
        )
    return tags


def _step(state: dict[str, bool], muts: frozenset[str], inhs: frozenset[str]) -> dict[str, bool]:
    env: dict[str, bool] = {t: (t in muts) for t in MUTATION_TAGS}
    env.update({t: (t in inhs) for t in INHIBITOR_TAGS})
    env.update(state)
    new = dict(state)  # inputs (GF) are held constant
    for node in _UPDATE_ORDER:
        new[node] = bool(eval(_COMPILED[node], {"__builtins__": {}}, env))  # noqa: S307
    return new


def simulate_detailed(mutations=(), inhibitors=(), ligand: bool = True) -> SimResult:
    muts = _validate(mutations, MUTATION_TAGS, "mutation")
    inhs = _validate(inhibitors, INHIBITOR_TAGS, "inhibitor")

    state = {n: False for n in NODES}
    state["GF"] = bool(ligand)
    traj = [state]
    seen = {tuple(state[n] for n in NODES): 0}

    for _ in range(2 ** len(NODES) + 1):
        nxt = _step(traj[-1], muts, inhs)
        key = tuple(nxt[n] for n in NODES)
        traj.append(nxt)
        if key in seen:
            start = seen[key]
            cycle = traj[start:-1]
            if len(cycle) == 1:
                return SimResult(nxt, True, len(traj) - 1, 1, traj)
            # Cycle: report majority-vote activity over the cycle.
            voted = {n: sum(s[n] for s in cycle) * 2 > len(cycle) for n in NODES}
            return SimResult(voted, False, len(traj) - 1, len(cycle), traj)
        seen[key] = len(traj) - 1
    raise RuntimeError("simulation did not settle")  # pragma: no cover


def simulate(mutations=(), inhibitors=(), ligand: bool = True) -> dict[str, bool]:
    """Steady-state node values for one virtual tumour under one intervention."""
    return simulate_detailed(mutations, inhibitors, ligand).state


def proliferating(mutations=(), inhibitors=(), ligand: bool = True) -> bool:
    return simulate(mutations, inhibitors, ligand)["PROLIF"]


def escape_drivers(mutations=(), inhibitors=(), ligand: bool = True) -> list[str]:
    """Counterfactual explanation of resistance.

    If PROLIF is still ON under ``inhibitors``, return the mutations whose
    removal alone would switch it OFF (i.e. the alterations that let the tumour
    escape). Empty list if PROLIF is OFF, or if no single mutation is
    responsible (e.g. a wild-type tumour with an inhibitor that does not act on
    an active node).
    """
    muts = frozenset(mutations)
    if not proliferating(muts, inhibitors, ligand):
        return []
    return [m for m in sorted(muts) if not proliferating(muts - {m}, inhibitors, ligand)]


def explain(mutations=(), inhibitors=(), ligand: bool = True) -> str:
    """One-sentence plain-language result for the UI."""
    muts, inhs = frozenset(mutations), frozenset(inhibitors)
    if not inhs:
        return (
            "No intervention applied. Proliferation signal is "
            + ("ON." if proliferating(muts, inhs, ligand) else "OFF.")
        )
    if not proliferating(muts, inhs, ligand):
        return "Proliferation signal is suppressed: the signal is cut upstream of the readout."
    drivers = escape_drivers(muts, inhs, ligand)
    if drivers:
        names = ", ".join(MUTATION_LABELS[d] for d in drivers)
        return (
            "Proliferation signal persists: the model predicts escape because of "
            f"{names}, which keeps the pathway ON despite the intervention."
        )
    if not muts:
        return (
            "Proliferation signal persists: the chosen inhibitor does not act on "
            "an active node in a tumour with no tracked alterations."
        )
    return (
        "Proliferation signal persists: the selected intervention does not cut "
        "the active route (more than one alteration, or the inhibitor targets an inactive arm)."
    )


# --------------------------------------------------------------------------
# Known pathway behaviour. Used by the tests AND displayed in the app.
# (name, mutations, inhibitors, expected PROLIF, rationale)
# --------------------------------------------------------------------------
KNOWN_BIOLOGY = [
    ("WT, ligand ON", [], [], True, "Ligand-driven signalling reaches ERK."),
    ("WT + EGFR TKI", [], ["EGFRi"], False, "Receptor-dependent signalling is blocked."),
    ("WT + anti-EGFR antibody", [], ["EGFR_ab"], False, "Ligand-dependent receptor activation is blocked."),
    ("EGFR-mutant + EGFR TKI", ["EGFR_act"], ["EGFRi"], False,
     "EGFR-mutant LUAD is the textbook TKI-sensitive genotype."),
    ("EGFR exon20ins + conventional EGFR TKI", ["EGFR_ex20ins"], ["EGFRi"], True,
     "Exon-20 insertions are generally insensitive to conventional EGFR TKIs."),
    ("EGFR exon20ins + MEK inhibitor", ["EGFR_ex20ins"], ["MEKi"], False, "MEK is downstream of the receptor."),
    ("EGFR-mutant + antibody", ["EGFR_act"], ["EGFR_ab"], True,
     "In this model the antibody only blocks the ligand arm; a constitutively active receptor persists."),
    ("EGFR-mutant + RAF inhibitor", ["EGFR_act"], ["RAFi"], False, "Cut downstream of the receptor."),
    ("KRAS-mutant + EGFR TKI", ["KRAS_act"], ["EGFRi"], True,
     "KRAS is downstream of EGFR: receptor inhibition cannot switch it off."),
    ("KRAS-mutant + antibody", ["KRAS_act"], ["EGFR_ab"], True,
     "Same bypass; mirrors RAS-mutation exclusion for anti-EGFR antibodies."),
    ("KRAS-mutant + MEK inhibitor", ["KRAS_act"], ["MEKi"], False, "MEK is downstream of KRAS."),
    ("KRAS G12C + G12C inhibitor alone", ["KRAS_G12C"], ["G12Ci"], True,
     "Removes the mutant allele, but ligand-driven EGFR signalling still drives RAS "
     "(mirrors receptor-mediated adaptive resistance to G12C inhibitors)."),
    ("KRAS G12C + G12C inhibitor + EGFR TKI", ["KRAS_G12C"], ["G12Ci", "EGFRi"], False,
     "Blocking both the mutant allele and the receptor input shuts RAS off: a rational combination."),
    ("KRAS G12D + G12C inhibitor", ["KRAS_act"], ["G12Ci"], True, "Allele-specific inhibitor does not match allele."),
    ("WT + G12C inhibitor", [], ["G12Ci"], True, "No G12C allele: nothing for the drug to act on."),
    ("BRAF V600E + EGFR TKI", ["BRAF_V600E"], ["EGFRi"], True, "BRAF is downstream of EGFR and RAS."),
    ("BRAF V600E + RAF inhibitor", ["BRAF_V600E"], ["RAFi"], False, "Drug acts on the mutant node."),
    ("BRAF V600E + MEK inhibitor", ["BRAF_V600E"], ["MEKi"], False, "MEK is downstream of RAF."),
    ("NF1 loss + EGFR TKI", ["NF1_loss"], ["EGFRi"], True, "RAS is released from its GAP brake."),
    ("NF1 loss + MEK inhibitor", ["NF1_loss"], ["MEKi"], False, "MEK is downstream of RAS."),
]

# Deliberately honest list of what this model cannot capture.
LIMITATIONS = [
    "Linear feed-forward chain: RAF, MEK and ERK inhibitors suppress every genotype. Clinically, "
    "single-agent inhibition of these nodes is limited by feedback reactivation and bypass "
    "signalling, which are not modelled.",
    "RAF inhibitors can paradoxically activate signalling in RAS-mutant cells; this model "
    "predicts suppression there (a known mismatch).",
    "No PI3K/AKT or other parallel pathways, no negative feedback, no dose, kinetics, "
    "pharmacokinetics or tumour microenvironment.",
    "Antibodies also act through immune mechanisms (e.g. ADCC), which a signalling-only model cannot see.",
    "BRAF non-V600 (class II/III) and V600 non-E variants have no Boolean feature: the model has no "
    "dimer / RAS-dependence logic, so they are preserved in the annotation but not simulated.",
    "EGFR resistance alleles (T790M, C797S) and drug generations are not represented; one 'EGFRi' node.",
    "Mutation-to-function rules are simplified: variants are treated as fully activating "
    "or fully loss-of-function; zygosity and copy number are ignored.",
    "Outputs are hypothetical pathway dependencies, not treatment recommendations or "
    "clinical predictions.",
]


# --------------------------------------------------------------------------
# Three-state inputs: a mutation feature can be ON, OFF or UNKNOWN. Unknown is
# never silently treated as OFF: we enumerate both possibilities.
# --------------------------------------------------------------------------
def _subsets(items):
    items = list(items)
    for mask in range(2 ** len(items)):
        yield frozenset(it for i, it in enumerate(items) if mask >> i & 1)


def simulate_tri(on=(), unknown=(), inhibitors=(), ligand: bool = True) -> dict[str, str]:
    """Per-node 'ON' / 'OFF' / '?' ('?' = outcome depends on an unknown feature)."""
    on = _validate(on, MUTATION_TAGS, "mutation")
    unk = _validate(unknown, MUTATION_TAGS, "mutation") - on
    runs = [simulate(on | extra, inhibitors, ligand) for extra in _subsets(sorted(unk))]
    out = {}
    for n in NODES:
        vals = {r[n] for r in runs}
        out[n] = "ON" if vals == {True} else "OFF" if vals == {False} else "?"
    return out


def prolif_tri(on=(), unknown=(), inhibitors=(), ligand: bool = True) -> str:
    """'ON' / 'OFF' / 'INDETERMINATE' for the PROLIF readout."""
    v = simulate_tri(on, unknown, inhibitors, ligand)["PROLIF"]
    return "INDETERMINATE" if v == "?" else v
