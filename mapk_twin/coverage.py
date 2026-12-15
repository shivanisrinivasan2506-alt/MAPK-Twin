"""Decide, from the retrieved files, which samples are profiled for which gene.

Modes (``CoverageDecision.mode``)
---------------------------------
WES_SEQUENCED_LIST   meta_mutations.txt describes whole-exome sequencing and the gene panel matrix assigns no mutation
                     panel: a sample on the sequenced case list is treated as covered for every target gene.
                     This is an ASSUMPTION about assay design (WES covers coding exons of EGFR/KRAS/BRAF/NF1);
                     it is not verified per gene or per base. Samples absent from the list stay UNKNOWN.
WES_METADATA_ONLY    same, but the gene panel matrix was not available (reported as a QC warning).
PANEL                the matrix assigns mutation panels: gene-level coverage comes from the shared panel definitions
                     (<repo>/reference_data/gene_panels/<id>.txt). A sample whose panel definition is missing, or whose
                     panel does not list the gene, is NOT covered (UNKNOWN). Samples with no panel entry are treated
                     as covered only if the metadata says whole-exome.
UNDETERMINED         neither metadata nor matrix establishes coverage: everything stays UNKNOWN.
NO_SEQUENCED_LIST    no sequenced case list: nothing can be established; everything stays UNKNOWN.

A mutation record always makes a gene MUTATED regardless of coverage (the record is itself evidence).
Copy-number coverage is separate (case_lists/cases_cna.txt) and is handled in profiles/pipeline, never here.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from . import samples
from .classify import TARGET_GENES

WES_RE = re.compile(r"whole[\s-]*exome|\bwes\b", re.I)


@dataclass
class CoverageDecision:
    mode: str
    explanation: str
    panels_used: list[str] = field(default_factory=list)
    missing_definitions: list[str] = field(default_factory=list)
    n_sequenced: int = 0
    n_wxs_entries: int = 0
    n_wxs_in_sequenced_list: int = 0
    wxs_matches_sequenced_list: bool | None = None
    coverage_basis: str = "not_established"
    per_gene_depth_verified: bool = False

    def as_dict(self) -> dict:
        return {"mode": self.mode, "explanation": self.explanation, "panels_used": self.panels_used,
                "missing_panel_definitions": self.missing_definitions, "n_sequenced_samples": self.n_sequenced,
                "n_wxs_entries": self.n_wxs_entries, "n_wxs_in_sequenced_list": self.n_wxs_in_sequenced_list,
                "wxs_matches_sequenced_list": self.wxs_matches_sequenced_list,
                "coverage_basis": self.coverage_basis, "per_gene_depth_verified": self.per_gene_depth_verified}


def meta_says_wes(meta: dict | None) -> bool:
    if not meta:
        return False
    return bool(WES_RE.search(" ".join(meta.get(k, "") for k in ("profile_description", "profile_name", "description"))))


def build_coverage(sample_ids, sequenced_ids: set[str] | None, meta_mutations: dict | None = None,
                   matrix: pd.DataFrame | None = None, panel_dir: Path | None = None,
                   genes=TARGET_GENES, mutation_column: str = "mutations"):
    """-> ({gene: set(sample_ids covered)}, CoverageDecision)."""
    ids = set(sample_ids)
    if sequenced_ids is None:
        return {g: set() for g in genes}, CoverageDecision("NO_SEQUENCED_LIST", "no sequenced case list: coverage cannot be established; all genes UNKNOWN unless a mutation record exists")
    seq = ids & set(sequenced_ids)
    wes = meta_says_wes(meta_mutations)
    dec = CoverageDecision("UNDETERMINED", "", n_sequenced=len(seq))
    if matrix is None:
        if wes:
            dec.mode, dec.explanation = "WES_METADATA_ONLY", ("meta_mutations describes whole-exome sequencing; gene panel matrix unavailable, so per-sample panels "
                                                             "could not be checked. Sequenced-list samples treated as covered for all target genes.")
            return {g: set(seq) for g in genes}, dec
        dec.explanation = "no gene panel matrix and the mutation metadata does not state whole-exome sequencing: coverage not established"
        return {g: set() for g in genes}, dec
    pmap = samples.mutation_panel_map(matrix, mutation_column)      # WXS/WES are not panels: mapped to ""
    assay = samples.mutation_assay_counts(matrix, ids, mutation_column)
    wxs = assay["wes"]
    dec.n_wxs_entries = len(wxs)
    dec.n_wxs_in_sequenced_list = len(wxs & seq)
    if wxs:
        dec.wxs_matches_sequenced_list = (wxs == seq)
    used = sorted({p for s, p in pmap.items() if p and s in ids})
    dec.panels_used = used
    if not used:
        if wes:
            dec.mode = "WES_SEQUENCED_LIST"
            dec.coverage_basis = "assay_level_whole_exome_assumption"
            dec.explanation = ("meta_mutations describes whole-exome sequencing and the panel matrix assigns no gene panel"
                               + (f" (all {len(wxs)} mutation-profile entries are the whole-exome designation WXS, not a panel ID: no panel definition is requested)" if wxs else "")
                               + ": sequenced-list samples treated as covered for all target genes. This is an assay-level whole-exome coverage "
                                 "assumption, NOT independently measured per-gene or per-base coverage.")
            if wxs and wxs != seq:
                dec.explanation += (f" WARNING: WXS entries ({len(wxs)}) and the sequenced list ({len(seq)}) differ; only samples on the "
                                    "sequenced list are treated as covered.")
            return {g: set(seq) for g in genes}, dec
        dec.explanation = ("panel matrix assigns no panel" + (" (entries are WXS) " if wxs else " ")
                           + "but the metadata does not state whole-exome sequencing: coverage not established")
        return {g: set() for g in genes}, dec
    # panel mode
    dec.mode = "PANEL"
    panel_genes: dict[str, set[str]] = {}
    for p in used:
        f = Path(panel_dir or ".") / f"{p}.txt"
        if f.exists():
            panel_genes[p] = samples.read_gene_panel(f)
        else:
            dec.missing_definitions.append(p)
    cov = {g: set() for g in genes}
    for s in seq:
        p = pmap.get(s, "")
        if not p:
            if wes:
                for g in genes:
                    cov[g].add(s)
            continue
        if p in panel_genes:
            for g in genes:
                if g in panel_genes[p]:
                    cov[g].add(s)
    dec.explanation = (f"gene-level coverage from panel definitions {sorted(panel_genes)}; "
                       + (f"MISSING definitions for {dec.missing_definitions}: those samples stay UNKNOWN; " if dec.missing_definitions else "")
                       + ("samples without a panel entry treated as whole-exome" if wes else "samples without a panel entry stay UNKNOWN"))
    return cov, dec
