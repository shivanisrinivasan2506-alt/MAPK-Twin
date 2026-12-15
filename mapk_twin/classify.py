"""Variant-level functional classification and Boolean-feature mapping.

Design rules
------------
* Every variant in EGFR / KRAS / BRAF / NF1 gets a ``rule_id``. The rule catalog
  (``RULE_CATALOG``) is the single source of truth for interpretation, default
  Boolean feature, confidence and evidence; it is exported verbatim as the
  mutation-to-Boolean mapping table.
* A variant maps to a Boolean feature only when its rule says so. Everything else
  keeps an explicit label (UNCERTAIN / RESISTANCE_ASSOCIATED / ...) and an empty
  feature: nothing is forced into a feature.
* EVIDENCE STATUS: the literature pointers below are recalled from the author's
  knowledge and were NOT re-verified against OncoKB / CIViC / ClinVar / cBioPortal
  annotations (those hosts were unreachable when this was written). Every rule is
  therefore ``PENDING_EXTERNAL_VERIFICATION`` until checked.
* Policy switches (``Policy``) make the contestable choices explicit and testable.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

TARGET_GENES = ("EGFR", "KRAS", "BRAF", "NF1")

# Boolean features per gene (model.MUTATION_TAGS is the full vocabulary).
GENE_FEATURES = {
    "EGFR": ("EGFR_act", "EGFR_ex20ins"),
    "KRAS": ("KRAS_act", "KRAS_G12C"),
    "BRAF": ("BRAF_V600E",),
    "NF1": ("NF1_loss",),
}
FEATURE_GENE = {f: g for g, fs in GENE_FEATURES.items() for f in fs}

# Variant_Classification values that change the protein (qualify as "a mutation").
PROTEIN_ALTERING = {
    "Missense_Mutation", "Nonsense_Mutation", "Frame_Shift_Del", "Frame_Shift_Ins",
    "In_Frame_Del", "In_Frame_Ins", "Splice_Site", "Translation_Start_Site", "Nonstop_Mutation",
}
TRUNCATING = {"Nonsense_Mutation", "Frame_Shift_Del", "Frame_Shift_Ins"}
PENDING = "PENDING_EXTERNAL_VERIFICATION"


@dataclass(frozen=True)
class Policy:
    """Contestable mapping choices, all off the conservative side by default."""
    v600_non_e_as_v600e: bool = False      # V600K/M/R/D... -> BRAF_V600E ?
    ex20_fqea_like_as_egfr_act: bool = False  # A763_Y764insFQEA-like -> EGFR_act ?
    splice_site_as_nf1_loss: bool = False  # potential splice effect is UNKNOWN in the primary model
    tss_as_nf1_loss: bool = False          # potential start-loss effect is UNKNOWN in the primary model


DEFAULT_POLICY = Policy()


def _rule(gene, interp, feature, conf, evidence, why):
    return dict(gene=gene, functional_interpretation=interp, default_feature=feature,
                confidence=conf, evidence_source=evidence, evidence_status=PENDING, mapping_justification=why)


_LYNCH = "Lynch 2004 NEJM 350:2129; Paez 2004 Science 304:1497 (EGFR kinase-domain mutations & gefitinib sensitivity)"
_YANG = "Yang 2015 Lancet Oncol 16:830 (afatinib, uncommon EGFR mutations)"
_ARCILA = "Arcila 2013 Mol Cancer Ther 12:220 (EGFR exon 20 insertions); Yasuda 2013 Sci Transl Med 5:216ra177"
_T790M = "Kobayashi 2005 NEJM 352:786; Pao 2005 PLoS Med 2:e73 (T790M acquired TKI resistance)"
_RAS = "Prior 2012 Cancer Res 72:2457 (RAS mutation frequencies/hotspots); Hunter 2015 Mol Cancer Res 13:1325"
_G12C = "Canon 2019 Nature 575:217; Skoulidis 2021 NEJM 384:2371 (KRAS G12C inhibition)"
_BRAF = "Davies 2002 Nature 417:949; Yao 2015 Cancer Cell 28:370; Yao 2019 Nature 575:143 (BRAF classes I-III)"
_NF1 = "Cancer Genome Atlas Research Network 2014 Nature 511:543 (LUAD); NF1 is a RAS-GAP (Xu 1990 Cell 62:599)"

RULE_CATALOG: dict[str, dict] = {
    # ---- EGFR
    "EGFR_L858R": _rule("EGFR", "ACTIVATING_SENSITISING", "EGFR_act", "high", _LYNCH,
                        "Canonical ligand-independent activating, TKI-sensitising substitution."),
    "EGFR_EX19DEL": _rule("EGFR", "ACTIVATING_SENSITISING", "EGFR_act", "high", _LYNCH,
                          "In-frame deletion/delins starting in exon 19 (codons 729-761): canonical TKI-sensitising class."),
    "EGFR_G719X": _rule("EGFR", "ACTIVATING_SENSITISING_UNCOMMON", "EGFR_act", "medium", _YANG,
                        "Uncommon activating substitution; TKI sensitivity is variant-dependent and generally lower than L858R/ex19del."),
    "EGFR_L861Q": _rule("EGFR", "ACTIVATING_SENSITISING_UNCOMMON", "EGFR_act", "medium", _YANG,
                        "Uncommon activating substitution; TKI-sensitive in clinical series."),
    "EGFR_S768I": _rule("EGFR", "ACTIVATING_SENSITISING_UNCOMMON", "EGFR_act", "medium", _YANG,
                        "Uncommon activating substitution (often co-occurs with G719X)."),
    "EGFR_T790M": _rule("EGFR", "RESISTANCE_ASSOCIATED", "", "high", _T790M,
                        "Gatekeeper substitution: resistance to 1st/2nd-generation TKIs. Preserved, not a driver feature; model has no resistance-allele tag."),
    "EGFR_RESISTANCE_OTHER": _rule("EGFR", "RESISTANCE_ASSOCIATED", "", "medium", _T790M,
                                   "Other known TKI-resistance substitutions (C797S, L792X). Preserved, not mapped."),
    "EGFR_EX20INS_FQEA_LIKE": _rule("EGFR", "EXON20_INS_TKI_SENSITIVE_POTENTIAL", "", "low", _ARCILA,
                                    "Insertions at A763-Y764 (e.g. FQEA) behave differently from near-loop insertions and may be TKI-sensitive. Not mapped by default (policy switch)."),
    "EGFR_EX20INS_OTHER": _rule("EGFR", "ACTIVATING_TKI_INSENSITIVE", "EGFR_ex20ins", "medium", _ARCILA,
                                "Near-loop/other exon-20 insertions and duplications activate EGFR but are generally insensitive to conventional EGFR TKIs; heterogeneity between insertions exists."),
    "EGFR_EX20INS_UNCLEAR": _rule("EGFR", "UNCERTAIN", "", "low", _ARCILA,
                                  "In-frame insertion at the edge of the exon-20 range; sensitivity class unclear. Preserved, not mapped."),
    "EGFR_OTHER_INFRAME": _rule("EGFR", "UNCERTAIN", "", "low", "none",
                                "In-frame indel outside exons 19/20 hotspots; function not established here."),
    "EGFR_OTHER_MISSENSE": _rule("EGFR", "UNCERTAIN", "", "low", "none",
                                 "Missense without established functional evidence in this pipeline (VUS)."),
    "EGFR_OTHER_NONMISSENSE": _rule("EGFR", "UNCERTAIN", "", "low", "none",
                                    "Truncating/splice EGFR variant: not an activating mechanism; no model feature."),
    # ---- KRAS
    "KRAS_G12C": _rule("KRAS", "ACTIVATING_G12C", "KRAS_G12C", "high", _G12C + "; " + _RAS,
                       "Activating; separate feature because it is the only allele targeted by G12C inhibitors."),
    "KRAS_G12_COMMON": _rule("KRAS", "ACTIVATING", "KRAS_act", "high", _RAS,
                             "G12D/V/A/S/R: established oncogenic hotspot substitutions (not G12C-inhibitor targets)."),
    "KRAS_G12_RARE": _rule("KRAS", "ACTIVATING", "KRAS_act", "medium", _RAS,
                           "Other substitutions at the G12 hotspot; assumed activating at codon level, allele-specific data limited."),
    "KRAS_G13X": _rule("KRAS", "ACTIVATING", "KRAS_act", "medium", _RAS,
                       "G13 substitutions are oncogenic hotspot alleles; biology differs from G12 (e.g. G13D retains partial GAP sensitivity)."),
    "KRAS_Q61X": _rule("KRAS", "ACTIVATING", "KRAS_act", "medium", _RAS,
                       "Q61 substitutions impair GTP hydrolysis (hotspot)."),
    "KRAS_A146X": _rule("KRAS", "ACTIVATING", "KRAS_act", "medium", _RAS,
                        "A146 substitutions are activating hotspot alleles."),
    "KRAS_K117N": _rule("KRAS", "ACTIVATING", "KRAS_act", "medium", _RAS, "K117N increases nucleotide exchange."),
    "KRAS_OTHER_MISSENSE": _rule("KRAS", "UNCERTAIN", "", "low", "none",
                                 "KRAS missense outside recognised hotspots: not forced to activating."),
    "KRAS_OTHER_NONMISSENSE": _rule("KRAS", "UNCERTAIN", "", "low", "none",
                                    "Truncating/in-frame KRAS variant: no established activating effect."),
    # ---- BRAF
    "BRAF_V600E": _rule("BRAF", "ACTIVATING_CLASS_I", "BRAF_V600E", "high", _BRAF,
                        "Exact V600E: RAS-independent monomeric signalling (class I)."),
    "BRAF_V600_OTHER": _rule("BRAF", "ACTIVATING_V600_NON_E", "", "medium", _BRAF,
                             "V600K/M/R/D...: class-I-like but not identical to V600E; not mapped by default (policy switch)."),
    "BRAF_CLASS2": _rule("BRAF", "ACTIVATING_CLASS_II_NON_V600", "", "medium", _BRAF,
                         "G469X/K601E: RAS-independent dimer signalling; paradoxical-activation behaviour. Model has no dimer logic, so not mapped."),
    "BRAF_CLASS3": _rule("BRAF", "KINASE_IMPAIRED_CLASS_III_NON_V600", "", "medium", _BRAF,
                         "G466X/D594X/N581X: kinase-impaired, RAS-dependent amplification. Not equivalent to V600E; not mapped."),
    "BRAF_OTHER_MISSENSE": _rule("BRAF", "UNCERTAIN", "", "low", "none", "BRAF missense without established class (VUS)."),
    "BRAF_OTHER_NONMISSENSE": _rule("BRAF", "UNCERTAIN", "", "low", "none", "Truncating/in-frame BRAF variant: not mapped."),
    # ---- NF1
    "NF1_TRUNCATING": _rule("NF1", "LOSS_OF_FUNCTION_SUPPORTED", "NF1_loss", "medium", _NF1,
                            "Nonsense/frameshift predicted loss of function. Zygosity and NMD escape (e.g. last exon) not assessed: no claim of biallelic loss."),
    "NF1_SPLICE_SITE": _rule("NF1", "LOSS_OF_FUNCTION_POTENTIAL", "", "low", _NF1,
                             "Splice-site variant with a potential, not established, loss-of-function effect; transcript-specific splice outcome and reading-frame consequence require review. Not mapped in the conservative primary model."),
    "NF1_TSS": _rule("NF1", "LOSS_OF_FUNCTION_POTENTIAL", "", "low", _NF1,
                     "Start-codon loss has a potential loss-of-function effect; not mapped in the conservative primary model pending transcript/protein evidence."),
    "NF1_MISSENSE_VUS": _rule("NF1", "UNCERTAIN_VUS", "", "low", "none",
                              "Missense: not classed as loss of function without ClinVar/OncoKB support (pending)."),
    "NF1_INFRAME_VUS": _rule("NF1", "UNCERTAIN_VUS", "", "low", "none", "In-frame indel: function unknown."),
    "NF1_NONSTOP": _rule("NF1", "UNCERTAIN", "", "low", "none", "Stop-loss: effect unclear."),
    # ---- generic
    "NONQUALIFYING_CLASS": _rule("", "NOT_PROTEIN_ALTERING", "", "high", "MAF Variant_Classification",
                                 "Silent / intronic / UTR / flank / splice-region etc.: preserved but does not count as a mutation."),
    "UNCLASSIFIED": _rule("", "UNCERTAIN", "", "low", "none", "Not covered by any rule."),
}


@dataclass(frozen=True)
class Call:
    gene: str
    protein_change: str
    variant_classification: str
    rule_id: str
    functional_interpretation: str
    feature: str            # Boolean feature or "" (not mapped)
    confidence: str
    evidence_source: str
    evidence_status: str
    mapping_justification: str
    qualifying: bool        # counts as "a mutation detected" for gene status


def normalise_protein(hgvsp: str | None) -> str:
    p = (hgvsp or "").strip()
    if p.startswith("p."):
        p = p[2:]
    return p


def _codon(p: str) -> int | None:
    m = re.search(r"(\d+)", p)
    return int(m.group(1)) if m else None


def _rule_id(gene: str, p: str, vc: str, policy: Policy) -> str:
    """Pick a rule for a *qualifying* (protein-altering) variant."""
    codon = _codon(p)
    is_fs = "fs" in p or vc in {"Frame_Shift_Del", "Frame_Shift_Ins"}
    if gene == "EGFR":
        if p == "L858R":
            return "EGFR_L858R"
        if p == "T790M":
            return "EGFR_T790M"
        if re.fullmatch(r"C797[A-Z]|L792[A-Z]", p):
            return "EGFR_RESISTANCE_OTHER"
        if re.fullmatch(r"G719[A-Z]", p):
            return "EGFR_G719X"
        if p == "L861Q":
            return "EGFR_L861Q"
        if p == "S768I":
            return "EGFR_S768I"
        if not is_fs and "del" in p and codon is not None and 729 <= codon <= 761:
            return "EGFR_EX19DEL"
        if not is_fs and ("ins" in p or "dup" in p) and codon is not None and 762 <= codon <= 775:
            if codon in (763, 764):
                return "EGFR_EX20INS_FQEA_LIKE"
            if 766 <= codon <= 775:
                return "EGFR_EX20INS_OTHER"
            return "EGFR_EX20INS_UNCLEAR"
        if vc in {"In_Frame_Del", "In_Frame_Ins"}:
            return "EGFR_OTHER_INFRAME"
        return "EGFR_OTHER_MISSENSE" if vc == "Missense_Mutation" else "EGFR_OTHER_NONMISSENSE"
    if gene == "KRAS":
        if p == "G12C":
            return "KRAS_G12C"
        if re.fullmatch(r"G12[DVASR]", p):
            return "KRAS_G12_COMMON"
        if re.fullmatch(r"G12[A-Z]", p):
            return "KRAS_G12_RARE"
        if re.fullmatch(r"G13[A-Z]", p):
            return "KRAS_G13X"
        if re.fullmatch(r"Q61[A-Z]", p):
            return "KRAS_Q61X"
        if re.fullmatch(r"A146[A-Z]", p):
            return "KRAS_A146X"
        if p == "K117N":
            return "KRAS_K117N"
        return "KRAS_OTHER_MISSENSE" if vc == "Missense_Mutation" else "KRAS_OTHER_NONMISSENSE"
    if gene == "BRAF":
        if p == "V600E":
            return "BRAF_V600E"
        if re.fullmatch(r"V600[A-Z]", p):
            return "BRAF_V600_OTHER"
        if re.fullmatch(r"G469[A-Z]|K601E", p):
            return "BRAF_CLASS2"
        if re.fullmatch(r"G466[A-Z]|D594[A-Z]|N581[A-Z]", p):
            return "BRAF_CLASS3"
        return "BRAF_OTHER_MISSENSE" if vc == "Missense_Mutation" else "BRAF_OTHER_NONMISSENSE"
    if gene == "NF1":
        if vc in TRUNCATING:
            return "NF1_TRUNCATING"
        if vc == "Splice_Site":
            return "NF1_SPLICE_SITE"
        if vc == "Translation_Start_Site":
            return "NF1_TSS"
        if vc == "Missense_Mutation":
            return "NF1_MISSENSE_VUS"
        if vc in {"In_Frame_Del", "In_Frame_Ins"}:
            return "NF1_INFRAME_VUS"
        return "NF1_NONSTOP"
    return "UNCLASSIFIED"


def _apply_policy(rule_id: str, feature: str, policy: Policy) -> str:
    if rule_id == "BRAF_V600_OTHER" and policy.v600_non_e_as_v600e:
        return "BRAF_V600E"
    if rule_id == "EGFR_EX20INS_FQEA_LIKE" and policy.ex20_fqea_like_as_egfr_act:
        return "EGFR_act"
    if rule_id == "NF1_SPLICE_SITE":
        return "NF1_loss" if policy.splice_site_as_nf1_loss else ""
    if rule_id == "NF1_TSS":
        return "NF1_loss" if policy.tss_as_nf1_loss else ""
    return feature


def classify_variant(gene: str, hgvsp: str | None, variant_class: str | None,
                     policy: Policy = DEFAULT_POLICY) -> Call:
    gene = (gene or "").upper()
    p = normalise_protein(hgvsp)
    vc = (variant_class or "").strip()
    if gene not in TARGET_GENES:
        rid = "UNCLASSIFIED"
    elif vc not in PROTEIN_ALTERING:
        rid = "NONQUALIFYING_CLASS"
    else:
        rid = _rule_id(gene, p, vc, policy)
    meta = RULE_CATALOG[rid]
    feature = _apply_policy(rid, meta["default_feature"], policy)
    return Call(
        gene=gene, protein_change=p, variant_classification=vc, rule_id=rid,
        functional_interpretation=meta["functional_interpretation"], feature=feature,
        confidence=meta["confidence"], evidence_source=meta["evidence_source"],
        evidence_status=meta["evidence_status"], mapping_justification=meta["mapping_justification"],
        qualifying=(gene in TARGET_GENES and vc in PROTEIN_ALTERING),
    )


def mapping_table(policy: Policy = DEFAULT_POLICY):
    """Rule catalog as rows (-> mutation_to_boolean_mapping.csv)."""
    rows = []
    sensitivity_policy = Policy(
        v600_non_e_as_v600e=policy.v600_non_e_as_v600e,
        ex20_fqea_like_as_egfr_act=policy.ex20_fqea_like_as_egfr_act,
        splice_site_as_nf1_loss=True,
        tss_as_nf1_loss=True,
    )
    for rid, m in RULE_CATALOG.items():
        rows.append({
            "rule_id": rid, **m,
            "feature_under_default_policy": _apply_policy(rid, m["default_feature"], policy),
            "feature_under_potential_nf1_sensitivity": _apply_policy(rid, m["default_feature"], sensitivity_policy),
        })
    return rows


# --- optional 3-letter HGVSp fallback (only simple missense/nonsense) ---------
_AA3 = {"Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q", "Glu": "E", "Gly": "G",
        "His": "H", "Ile": "I", "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P", "Ser": "S",
        "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V"}


def hgvsp_to_short(hgvsp: str | None) -> str:
    """p.Leu858Arg -> L858R (simple substitutions only; anything else returned unchanged)."""
    p = normalise_protein(hgvsp)
    m = re.fullmatch(r"([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2}|Ter|\*)", p)
    if m and m.group(1) in _AA3 and (m.group(3) in _AA3 or m.group(3) in {"Ter", "*"}):
        return f"{_AA3[m.group(1)]}{m.group(2)}{_AA3.get(m.group(3), '*')}"
    return p
