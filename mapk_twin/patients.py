"""Turn cBioPortal / TCGA mutation calls into virtual-patient profiles.

Input  : a cBioPortal MAF (``data_mutations.txt``) from the study
         "Lung Adenocarcinoma (TCGA, PanCancer Atlas)".
Output : a table with one row per patient and a ``tags`` column holding model
         mutation tags (see model.MUTATION_TAGS).

LEGACY PATH. ``profiles_from_maf`` builds the cohort from mutation records only, so samples with
no qualifying record are absent and gene status cannot be unknown. The complete-cohort workflow is
``samples`` -> ``variants`` -> ``profiles`` (see scripts/ and README). Kept for the app's quick-upload mode.

CLI:
    python -m mapk_twin.patients --maf data_mutations.txt --out data/tcga_luad_cohort.csv --per-class 6
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

GENES = {"EGFR", "KRAS", "BRAF", "NF1"}
SILENT_CLASSES = {"Silent"}
TRUNCATING = {
    "Nonsense_Mutation",
    "Frame_Shift_Del",
    "Frame_Shift_Ins",
    "Splice_Site",
    "Translation_Start_Site",
}
NONE_LABEL = "none_detected"
COLUMNS = ["patient_id", "sample_id", "source", "tags", "genotype", "notes"]


def _first_codon(p: str) -> int | None:
    m = re.search(r"(\d+)", p)
    return int(m.group(1)) if m else None


def _infer_class(p: str) -> str:
    if "fs" in p:
        return "Frame_Shift_Del"
    if "*" in p or "Ter" in p:
        return "Nonsense_Mutation"
    if "ins" in p or "dup" in p:
        return "In_Frame_Ins"
    if "del" in p:
        return "In_Frame_Del"
    return "Missense_Mutation"


def mutation_to_tag(gene: str, hgvsp: str, variant_class: str = "", policy=None) -> tuple[str | None, str | None]:
    """Map one mutation to a model tag. Returns (tag or None, optional note).

    Delegates to ``classify.classify_variant`` (the rule catalog is the single source of truth).
    Variants without a supported Boolean mapping return ``None`` here, but the full annotation
    (class, confidence, evidence) is produced by ``variants.annotate_variants`` and never discarded.
    """
    from . import classify
    p = classify.normalise_protein(hgvsp)
    vc = (variant_class or "").strip() or _infer_class(p)
    call = classify.classify_variant(gene, p, vc, policy or classify.DEFAULT_POLICY)
    if not call.qualifying:
        return None, None
    note = None
    if (not call.feature) or call.confidence != "high":
        note = f"{p or vc}: {call.functional_interpretation} [{call.rule_id}, confidence {call.confidence}]"
    return (call.feature or None), note


def genotype_label(tags) -> str:
    tags = sorted(set(tags))
    return "+".join(tags) if tags else NONE_LABEL


def _patient_id(barcode: str) -> str:
    return barcode[:12] if barcode.startswith("TCGA-") else barcode


def profiles_from_maf(maf: pd.DataFrame, source: str = "TCGA") -> pd.DataFrame:
    """LEGACY: one profile per patient from a MAF only (omits mutation-free samples; no unknown state)."""
    need = {"Hugo_Symbol", "Tumor_Sample_Barcode", "Variant_Classification"}
    missing = need - set(maf.columns)
    if missing:
        raise KeyError(f"MAF is missing required column(s): {sorted(missing)}")
    if "HGVSp_Short" not in maf.columns:
        raise KeyError("MAF has no HGVSp_Short column (needed to read protein changes).")

    maf = maf[~maf["Variant_Classification"].isin(SILENT_CLASSES)]
    samples = sorted(maf["Tumor_Sample_Barcode"].astype(str).unique())
    tags: dict[str, set[str]] = {s: set() for s in samples}
    notes: dict[str, list[str]] = {s: [] for s in samples}

    sub = maf[maf["Hugo_Symbol"].isin(GENES)]
    for row in sub.itertuples(index=False):
        s = str(row.Tumor_Sample_Barcode)
        tag, note = mutation_to_tag(row.Hugo_Symbol, str(row.HGVSp_Short), str(row.Variant_Classification))
        if tag:
            tags[s].add(tag)
        if tag and note:
            notes[s].append(note)

    out = pd.DataFrame(
        {
            "patient_id": [_patient_id(s) for s in samples],
            "sample_id": samples,
            "source": source,
            "tags": [";".join(sorted(tags[s])) for s in samples],
            "genotype": [genotype_label(tags[s]) for s in samples],
            "notes": [" | ".join(notes[s]) for s in samples],
        }
    )
    # One sample per patient (first in sorted order, i.e. deterministic).
    out = out.drop_duplicates("patient_id", keep="first").reset_index(drop=True)
    return out[COLUMNS]


def select_cohort(profiles: pd.DataFrame, per_class: int = 5, seed: int = 0) -> pd.DataFrame:
    """REPRESENTATIVE SUBSET for display: up to ``per_class`` patients per genotype class.

    Not a cohort: never compute frequencies or summaries from this output."""
    rng = np.random.default_rng(seed)
    parts = []
    for _, grp in profiles.groupby("genotype", sort=True):
        n = min(per_class, len(grp))
        idx = sorted(rng.choice(len(grp), size=n, replace=False))
        parts.append(grp.iloc[idx])
    return pd.concat(parts).reset_index(drop=True) if parts else profiles.iloc[0:0]


def class_counts(profiles: pd.DataFrame) -> pd.Series:
    return profiles["genotype"].value_counts()


def parse_tags(value) -> frozenset[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return frozenset()
    return frozenset(t for t in str(value).split(";") if t)


def synthetic_cohort() -> pd.DataFrame:
    """Clearly-labelled SYNTHETIC profiles for software testing / offline demo.

    These are NOT real patients.
    """
    spec = [
        [], [],
        ["EGFR_act"], ["EGFR_act"],
        ["KRAS_G12C"], ["KRAS_G12C"],
        ["KRAS_act"], ["KRAS_act"],
        ["BRAF_V600E"],
        ["NF1_loss"],
    ]
    rows = []
    for i, t in enumerate(spec, start=1):
        pid = f"SYN-{i:02d}"
        rows.append(
            {
                "patient_id": pid,
                "sample_id": pid,
                "source": "SYNTHETIC",
                "tags": ";".join(sorted(t)),
                "genotype": genotype_label(t),
                "notes": "synthetic test profile, not a real patient",
            }
        )
    return pd.DataFrame(rows, columns=COLUMNS)


def save_cohort(df: pd.DataFrame, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def load_cohort(path) -> pd.DataFrame:
    """Load a cohort CSV. The six legacy columns are required; extra columns (three-state status,
    feature states, variants, quality flags) are preserved. ``unknown_tags`` defaults to empty."""
    df = pd.read_csv(path, dtype=str).fillna("")
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise KeyError(f"Cohort file is missing column(s): {sorted(missing)}")
    if "unknown_tags" not in df.columns:
        df["unknown_tags"] = ""
    extra = [c for c in df.columns if c not in COLUMNS]
    return df[COLUMNS + extra]


def read_maf(path_or_buffer) -> pd.DataFrame:
    return pd.read_csv(
        path_or_buffer,
        sep="\t",
        comment="#",
        usecols=lambda c: c
        in {"Hugo_Symbol", "Tumor_Sample_Barcode", "Variant_Classification", "HGVSp_Short"},
        dtype=str,
        low_memory=False,
    )


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maf", required=True, help="cBioPortal data_mutations.txt")
    ap.add_argument("--out", default="data/tcga_luad_cohort.csv")
    ap.add_argument("--per-class", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    profiles = profiles_from_maf(read_maf(args.maf))
    print("Genotype classes in full file:")
    print(class_counts(profiles).to_string())
    cohort = select_cohort(profiles, per_class=args.per_class, seed=args.seed)
    save_cohort(cohort, args.out)
    print(f"\nWrote {len(cohort)} patients -> {args.out}")


if __name__ == "__main__":
    main()
