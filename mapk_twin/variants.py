"""Stream the study-level MAF, keep every record, and annotate EGFR/KRAS/BRAF/NF1 variants.

* The full MAF is streamed in chunks (the real file is ~230 MB).
* Mutation rows are linked to samples by EXACT Tumor_Sample_Barcode == SAMPLE_ID.
  Unlinked barcodes are reported, never silently trimmed or matched by prefix.
* Target-gene rows keep all original columns plus curated annotation columns.
"""
from __future__ import annotations

import gzip
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from . import classify
from .samples import _skip_comment_lines

REQUIRED = ("Hugo_Symbol", "Tumor_Sample_Barcode", "Variant_Classification")
CLEAN_COLUMNS = [
    "Hugo_Symbol", "Entrez_Gene_Id", "Chromosome", "Start_Position", "End_Position", "Strand",
    "Variant_Classification", "Variant_Type", "Reference_Allele", "Tumor_Seq_Allele1", "Tumor_Seq_Allele2",
    "Tumor_Sample_Barcode", "Mutation_Status", "Validation_Status", "HGVSc", "HGVSp", "HGVSp_Short",
    "Transcript_ID", "t_ref_count", "t_alt_count", "n_ref_count", "n_alt_count",
]


@dataclass
class MafScan:
    target: pd.DataFrame
    columns: list[str]
    n_rows: int = 0
    samples_with_any_record: set[str] = field(default_factory=set)
    class_counts: dict[str, int] = field(default_factory=dict)
    barcodes_all: set[str] = field(default_factory=set)


def scan_maf(path, genes=classify.TARGET_GENES, chunksize: int = 200_000, clean_out=None) -> MafScan:
    """One streaming pass: collect target-gene rows; optionally write the cleaned full MAF.

    ``clean_out`` (a .csv/.csv.gz path) receives ALL rows restricted to CLEAN_COLUMNS
    (whichever exist in the source), unmodified values, so nothing is dropped.
    """
    skip = _skip_comment_lines(path)
    reader = pd.read_csv(path, sep="\t", skiprows=skip, dtype=str, keep_default_na=False,
                         chunksize=chunksize, low_memory=False)
    scan = MafScan(target=pd.DataFrame(), columns=[])
    parts = []
    writer = None
    first = True
    try:
        for chunk in reader:
            if first:
                scan.columns = list(chunk.columns)
                miss = [c for c in REQUIRED if c not in chunk.columns]
                if miss:
                    raise KeyError(f"MAF missing required column(s) {miss}; found {scan.columns[:12]}...")
                first = False
            scan.n_rows += len(chunk)
            bc = set(chunk["Tumor_Sample_Barcode"].unique())
            scan.samples_with_any_record |= bc
            for k, v in chunk["Variant_Classification"].value_counts().items():
                scan.class_counts[k] = scan.class_counts.get(k, 0) + int(v)
            parts.append(chunk[chunk["Hugo_Symbol"].isin(genes)])
            if clean_out is not None:
                keep = [c for c in CLEAN_COLUMNS if c in chunk.columns]
                if writer is None:
                    Path(clean_out).parent.mkdir(parents=True, exist_ok=True)
                    writer = (gzip.open(clean_out, "wt", encoding="utf-8", newline="")
                              if str(clean_out).endswith(".gz") else open(clean_out, "w", encoding="utf-8", newline=""))
                chunk[keep].to_csv(writer, index=False, header=(scan.n_rows == len(chunk)))
    finally:
        if writer is not None:
            writer.close()
    if first:
        raise ValueError(f"MAF {path} has no data rows")
    scan.target = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=scan.columns)
    return scan


def _nf1_splice_position_class(hgvsc: str | None) -> str:
    """Describe HGVSc intronic offsets; positional only, not a functional prediction."""
    text = str(hgvsc or "")
    offsets = [(sign, int(n)) for sign, n in re.findall(r"([+-])(\d+)", text)]
    if not offsets:
        return "SPLICE_POSITION_UNRESOLVED"
    magnitudes = {n for _, n in offsets}
    if magnitudes <= {1, 2}:
        return "CANONICAL_SPLICE_JUNCTION"
    if any(3 <= n <= 8 for n in magnitudes):
        return "NONCANONICAL_NEAR_SPLICE_REGION"
    return "NONCANONICAL_OR_UNRESOLVED_SPLICE_REGION"


def annotate_variants(target: pd.DataFrame, master: pd.DataFrame,
                      policy: classify.Policy = classify.DEFAULT_POLICY) -> pd.DataFrame:
    """Annotate target-gene MAF rows and link to the sample master (exact IDs).

    Returns one row per original MAF row (nothing removed). ``in_selected_cohort`` says whether the row's
    sample is the selected sample of its patient; unlinked barcodes get ``linked=False``.
    """
    t = target.copy()
    if "HGVSp_Short" not in t.columns:
        t["HGVSp_Short"] = t["HGVSp"].map(classify.hgvsp_to_short) if "HGVSp" in t.columns else ""
    info = master.set_index("sample_id")[["patient_id", "sample_type_code", "selected", "exclusion_reason"]]
    t = t.join(info, on="Tumor_Sample_Barcode")
    t["linked"] = t["patient_id"].notna()
    t["in_selected_cohort"] = t["selected"].eq(True)
    t["patient_id"] = t["patient_id"].fillna("")
    calls = [classify.classify_variant(g, p, vc, policy)
             for g, p, vc in zip(t["Hugo_Symbol"], t["HGVSp_Short"], t["Variant_Classification"])]
    ann = pd.DataFrame({
        "gene": [c.gene for c in calls], "protein_change": [c.protein_change for c in calls],
        "rule_id": [c.rule_id for c in calls],
        "functional_interpretation": [c.functional_interpretation for c in calls],
        "boolean_feature": [c.feature for c in calls], "confidence": [c.confidence for c in calls],
        "evidence_source": [c.evidence_source for c in calls], "evidence_status": [c.evidence_status for c in calls],
        "mapping_justification": [c.mapping_justification for c in calls],
        "qualifying_mutation": [c.qualifying for c in calls],
    }, index=t.index)
    hgvsc = t["HGVSc"] if "HGVSc" in t.columns else pd.Series("", index=t.index)
    ann["splice_position_class"] = [
        _nf1_splice_position_class(h)
        if gene == "NF1" and call.rule_id == "NF1_SPLICE_SITE" else ""
        for gene, call, h in zip(t["Hugo_Symbol"], calls, hgvsc)
    ]
    # The +5 to +8 deletion is not a canonical +/-1/2 splice-junction variant.
    # Preserve the potential classification, but describe its location accurately.
    near = ann["splice_position_class"].eq("NONCANONICAL_NEAR_SPLICE_REGION")
    if near.any():
        ann.loc[near, "mapping_justification"] = (
            "Intronic splice-region variant outside canonical +/-1/2 junction positions; "
            "possible splicing effect requires transcript-specific prediction or RNA evidence. "
            "Not treated as confirmed NF1 loss of function."
        )
    out = pd.concat([t.drop(columns=["selected"]).rename(columns={"patient_id": "Patient_ID", "exclusion_reason": "sample_exclusion_reason"}), ann], axis=1)
    out = out.rename(columns={"Tumor_Sample_Barcode": "Sample_ID"})
    # exact duplicate records (same sample, locus, alleles, protein change) are flagged, never removed.
    # Only evaluated when positional columns exist; otherwise nothing is called a duplicate.
    pos = ["Chromosome", "Start_Position", "Reference_Allele", "Tumor_Seq_Allele2"]
    if all(c in out.columns for c in pos):
        out["duplicate_record"] = out.duplicated(["Sample_ID", "gene", "protein_change", "Variant_Classification"] + pos, keep="first")
    else:
        out["duplicate_record"] = False
    return out
