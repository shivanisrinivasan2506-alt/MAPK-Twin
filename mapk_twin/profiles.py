"""Patient-level profiles with three-state gene status and Boolean features.

Gene status
-----------
MUTATED               >=1 qualifying (protein-altering) variant in the selected sample.
NO_DETECTED_MUTATION  sample is covered for that gene (sequenced list, and panel genes when panels
                      exist) and no qualifying variant was found.
UNKNOWN               no evidence the sample/gene was profiled. Never treated as wild type.

Feature state (EGFR_act, KRAS_G12C, ...)
----------------------------------------
ON       a variant mapped to this feature is present.
UNKNOWN  not ON, and the gene status is UNKNOWN (so OFF cannot be claimed).
OFF      not ON, and no unresolved feature-specific uncertainty applies. NOTE: OFF means "no supported
         alteration"; variants that exist but are not mapped are listed in ``Unmapped_Variants``.
"""
from __future__ import annotations

import pandas as pd

from . import classify, model
from .classify import GENE_FEATURES, TARGET_GENES
from .patients import NONE_LABEL, genotype_label

MUTATED, NO_DET, UNKNOWN = "MUTATED", "NO_DETECTED_MUTATION", "UNKNOWN"
ON, OFF = "ON", "OFF"
FEATURES = [f for g in TARGET_GENES for f in GENE_FEATURES[g]]
POTENTIAL_NF1_RULE_REASONS = {
    "NF1_SPLICE_SITE": "POTENTIAL_NF1_SPLICE_EFFECT",
    "NF1_TSS": "POTENTIAL_NF1_START_LOSS_EFFECT",
}
CNA_LABELS = {"-2": "DEEP_DELETION", "-1": "SHALLOW_DELETION", "0": "DIPLOID", "1": "GAIN", "2": "AMPLIFICATION"}


def gene_coverage(sample_ids, sequenced_ids: set[str] | None, sample_panel: dict[str, str] | None = None,
                  panel_genes: dict[str, set[str]] | None = None, genes=TARGET_GENES) -> dict[str, set[str]]:
    """Which samples are covered for which gene. No sequenced list -> nothing is covered."""
    ids = set(sample_ids)
    seq = ids & set(sequenced_ids or ())
    cov = {}
    for g in genes:
        if sample_panel is None:
            cov[g] = set(seq)
        else:
            cov[g] = {s for s in seq if g in (panel_genes or {}).get(sample_panel.get(s, ""), set())}
    return cov


def read_cna_gene(path, gene: str) -> dict[str, str]:
    """Pull one gene's row from a wide cBioPortal CNA matrix -> {sample_id: value string}.

    Values must be GISTIC-style discrete (-2..2); anything else raises (so log2/linear matrices are
    not misread as discrete calls)."""
    from .samples import _skip_comment_lines
    skip = _skip_comment_lines(path)
    for chunk in pd.read_csv(path, sep="\t", skiprows=skip, dtype=str, keep_default_na=False, chunksize=2000):
        hit = chunk[chunk["Hugo_Symbol"] == gene]
        if len(hit):
            row = hit.iloc[0].drop([c for c in ("Hugo_Symbol", "Entrez_Gene_Id") if c in hit.columns])
            bad = {v for v in row.values if v not in CNA_LABELS and v not in ("", "NA")}
            if bad:
                raise ValueError(f"{path}: values {sorted(bad)[:5]} are not discrete GISTIC calls (-2..2)")
            return {k: v for k, v in row.items() if v in CNA_LABELS}
    raise KeyError(f"{gene} not found in {path}")


def genotype_label_tri(on, unknown) -> str:
    base = genotype_label(on)
    return base + (" | unknown:" + ",".join(sorted(unknown)) if unknown else "")


def build_profiles(master: pd.DataFrame, variants: pd.DataFrame, coverage: dict[str, set[str]],
                   cna_nf1: dict[str, str] | None = None, nf1_cna_as_loss: bool = False,
                   source: str = "TCGA", cna_covered: set[str] | None = None,
                   nf1_potential_as_loss: bool = False) -> pd.DataFrame:
    """One row per SELECTED sample (mutation-negative samples included).

    ``cna_covered`` is the CNA-profiled sample set (case_lists/cases_cna.txt): CNA coverage is separate from mutation
    coverage. A sample outside it is NOT_PROFILED for copy number even if it has mutation data."""
    sel = master[master["selected"]].sort_values("sample_id")
    v = variants[variants["in_selected_cohort"] & variants["linked"] & ~variants["duplicate_record"]]
    by = {k: g for k, g in v.groupby(["Sample_ID", "gene"])}
    rows = []
    for r in sel.itertuples(index=False):
        row = {"patient_id": r.patient_id, "sample_id": r.sample_id, "source": source,
               "sample_type_code": r.sample_type_code, "sample_type": r.sample_type}
        flags, unmapped, on, unk, notes = [], [], set(), set(), []
        feature_unknown_reasons = {}
        if r.n_samples_for_patient > 1:
            flags.append(f"MULTI_SAMPLE_PATIENT(n={r.n_samples_for_patient})")
        sel_reason = getattr(r, "selection_reason", "") or ""
        if sel_reason.startswith(("PROFILED_OVER_UNPROFILED", "TYPE_FIRST_POLICY")):
            flags.append(f"SELECTION:{sel_reason}")
        if r.sample_type_code != "01":
            flags.append(f"NON_PRIMARY_TYPE_{r.sample_type_code}")
        for g in TARGET_GENES:
            gv = by.get((r.sample_id, g))
            q = gv[gv["qualifying_mutation"]] if gv is not None else pd.DataFrame()
            covered = r.sample_id in coverage.get(g, set())
            if len(q):
                status = MUTATED
                if not covered:
                    flags.append(f"MUTATION_RECORD_WITHOUT_COVERAGE:{g}")
            else:
                status = NO_DET if covered else UNKNOWN
            row[f"{g}_Status"] = status
            row[f"{g}_Variants"] = ";".join(q["protein_change"]) if len(q) else ""
            row[f"{g}_Classes"] = ";".join(dict.fromkeys(q["functional_interpretation"])) if len(q) else ""
            if len(q) > 1:
                flags.append(f"MULTIPLE_VARIANTS:{g}(n={len(q)})")
            if gv is not None and len(gv) > len(q):
                flags.append(f"NONQUALIFYING_RECORDS:{g}(n={len(gv) - len(q)})")
            feats_on = set(q["boolean_feature"]) - {""} if len(q) else set()
            potential_nf1 = q[q["rule_id"].isin(POTENTIAL_NF1_RULE_REASONS)] if g == "NF1" and len(q) else pd.DataFrame()
            potential_nf1_rules = set(potential_nf1["rule_id"]) if len(potential_nf1) else set()
            if g == "NF1" and potential_nf1_rules:
                if nf1_potential_as_loss:
                    feats_on.add("NF1_loss")
                    notes.append("Potential NF1 splice/start-loss variant provisionally treated as NF1_loss in sensitivity scenario")
                elif "NF1_loss" not in feats_on:
                    # Gene status remains MUTATED; only the functional NF1_loss feature is uncertain.
                    for rule_id in sorted(potential_nf1_rules):
                        feature_unknown_reasons["NF1_loss"] = POTENTIAL_NF1_RULE_REASONS[rule_id]
            if g == "NF1":
                if cna_nf1 is None:
                    status_cna = "NOT_ASSESSED"
                elif cna_covered is not None and r.sample_id not in cna_covered:
                    status_cna = "NOT_PROFILED"
                else:
                    status_cna = CNA_LABELS.get(cna_nf1.get(r.sample_id, ""), "NOT_PROFILED")
                row["NF1_CNA_Status"] = status_cna
                if status_cna == "DEEP_DELETION":
                    if nf1_cna_as_loss:
                        feats_on.add("NF1_loss")
                        notes.append("NF1_loss from deep deletion (policy nf1_cna_as_loss)")
                    else:
                        flags.append("NF1_DEEP_DELETION_NOT_MODELLED")
            for f in GENE_FEATURES[g]:
                if f in feats_on:
                    row[f] = ON
                    on.add(f)
                elif f in feature_unknown_reasons:
                    row[f] = UNKNOWN
                    unk.add(f)
                elif status == UNKNOWN:
                    row[f] = UNKNOWN
                    unk.add(f)
                    feature_unknown_reasons[f] = f"GENE_NOT_PROFILED:{g}"
                else:
                    row[f] = OFF
            if len(q):
                for p, fe in zip(q["protein_change"], q["boolean_feature"]):
                    if not fe:
                        unmapped.append(f"{g}:{p}")
        if unmapped:
            flags.append("UNMAPPED_VARIANTS_PRESENT")
        if unk:
            flags.append("UNKNOWN_FEATURE_STATE")
        active_unknown_reasons = {f: reason for f, reason in feature_unknown_reasons.items() if row.get(f) == UNKNOWN}
        if "NF1_loss" in active_unknown_reasons and active_unknown_reasons["NF1_loss"].startswith("POTENTIAL_NF1"):
            flags.append(active_unknown_reasons["NF1_loss"])
        row["Feature_Unknown_Reasons"] = ";".join(f"{f}={reason}" for f, reason in sorted(active_unknown_reasons.items()))
        # Preserve potential NF1 variants explicitly for review in both scenarios.
        nf1_group = by.get((r.sample_id, "NF1"), pd.DataFrame())
        nf1_potential_rows = nf1_group[nf1_group["rule_id"].isin(POTENTIAL_NF1_RULE_REASONS)] if len(nf1_group) else pd.DataFrame()
        row["NF1_Potential_LOF_Variants"] = ";".join(nf1_potential_rows["protein_change"].astype(str)) if len(nf1_potential_rows) else ""
        row["model_scenario"] = "POTENTIAL_NF1_LOF_AS_ON_SENSITIVITY" if nf1_potential_as_loss else "CONSERVATIVE_PRIMARY"
        row["selection_reason"] = sel_reason
        row["Unmapped_Variants"] = ";".join(unmapped)
        row["tags"] = ";".join(sorted(on))
        row["unknown_tags"] = ";".join(sorted(unk))
        row["genotype"] = genotype_label_tri(on, unk)
        row["notes"] = " | ".join(notes)
        row["Data_Quality_Flag"] = ";".join(flags) if flags else "OK"
        rows.append(row)
    cols = (["patient_id", "sample_id", "source", "tags", "unknown_tags", "genotype", "notes"]
            + [f"{g}_Status" for g in TARGET_GENES] + FEATURES + ["NF1_CNA_Status"]
            + [f"{g}_Variants" for g in TARGET_GENES] + [f"{g}_Classes" for g in TARGET_GENES]
            + ["Unmapped_Variants", "Feature_Unknown_Reasons", "NF1_Potential_LOF_Variants", "model_scenario",
               "sample_type_code", "sample_type", "selection_reason", "Data_Quality_Flag"])
    return pd.DataFrame(rows, columns=cols)


BOOLEAN_INPUT_COLUMNS = (["patient_id", "sample_id", "source", "tags", "unknown_tags", "genotype", "notes"]
                         + [f"{g}_Status" for g in TARGET_GENES] + FEATURES + ["NF1_CNA_Status"]
                         + [f"{g}_Variants" for g in TARGET_GENES] + [f"{g}_Classes" for g in TARGET_GENES]
                         + ["Unmapped_Variants", "Feature_Unknown_Reasons", "NF1_Potential_LOF_Variants", "model_scenario", "Data_Quality_Flag"])


def boolean_inputs(profiles: pd.DataFrame) -> pd.DataFrame:
    """Application-facing file: legacy 6 columns first (app-compatible) + three-state extras."""
    return profiles[BOOLEAN_INPUT_COLUMNS].copy()


def patient_profile_table(profiles: pd.DataFrame) -> pd.DataFrame:
    """Detailed table using the column names requested in the project brief."""
    out = profiles.rename(columns={"patient_id": "Patient_ID", "sample_id": "Sample_ID", "tags": "Boolean_Features"})
    first = ["Patient_ID", "Sample_ID"] + [f"{g}_Status" for g in TARGET_GENES] + [f"{g}_Variants" for g in TARGET_GENES] + ["Boolean_Features", "Data_Quality_Flag"]
    return out[first + [c for c in out.columns if c not in first]]


# ------------------------------------------------------------------ statistics (full cohort)
def mutation_summary(profiles: pd.DataFrame) -> pd.DataFrame:
    """Per gene; frequency denominator = profiled samples (status != UNKNOWN)."""
    rows = []
    for g in TARGET_GENES:
        s = profiles[f"{g}_Status"]
        n_prof = int((s != UNKNOWN).sum())
        n_mut = int((s == MUTATED).sum())
        rows.append({"gene": g, "n_samples": len(s), "n_profiled": n_prof, "n_mutated": n_mut,
                     "n_no_detected_mutation": int((s == NO_DET).sum()), "n_unknown": int((s == UNKNOWN).sum()),
                     "mutated_fraction_of_profiled": (n_mut / n_prof) if n_prof else float("nan")})
    return pd.DataFrame(rows)


def feature_summary(profiles: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for f in FEATURES:
        s = profiles[f]
        n_on, n_off = int((s == ON).sum()), int((s == OFF).sum())
        rows.append({"feature": f, "n_ON": n_on, "n_OFF": n_off, "n_UNKNOWN": int((s == UNKNOWN).sum()),
                     "fraction_ON_of_determinate": n_on / (n_on + n_off) if (n_on + n_off) else float("nan")})
    return pd.DataFrame(rows)


def variant_summary(variants: pd.DataFrame, selected_only: bool = True) -> pd.DataFrame:
    v = variants[variants["qualifying_mutation"] & ~variants["duplicate_record"]]
    if selected_only:
        v = v[v["in_selected_cohort"]]
    g = (v.groupby(["gene", "protein_change", "rule_id", "functional_interpretation", "boolean_feature", "confidence"], dropna=False)
         ["Sample_ID"].nunique().rename("n_samples").reset_index())
    return g.sort_values(["gene", "n_samples"], ascending=[True, False]).reset_index(drop=True)


def genotype_classes(profiles: pd.DataFrame) -> pd.DataFrame:
    """Distinct (ON-tags, UNKNOWN-tags) combinations with patient counts; covers the whole cohort."""
    g = profiles.groupby(["genotype", "tags", "unknown_tags"], dropna=False).size().rename("n_patients").reset_index()
    return g.sort_values("n_patients", ascending=False).reset_index(drop=True)


def representative_patients(profiles: pd.DataFrame, per_class: int = 5, seed: int = 0) -> pd.DataFrame:
    """DISPLAY subset only (<= per_class per genotype class). Never use for statistics."""
    from .patients import select_cohort
    return select_cohort(profiles, per_class=per_class, seed=seed)
