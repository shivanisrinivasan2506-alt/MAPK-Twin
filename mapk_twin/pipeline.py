"""Pipeline steps (each is called by a thin script in scripts/).

    01 download      -> 01_Raw_Source_Data/<study>/ + source_manifest
    02 sample master -> 02_Processed_Data/{sample_master_all,eligible_sample_master,excluded_samples,sample_metadata}.csv
    03 variants      -> 02_Processed_Data/cleaned_mutation_data.csv.gz, 03_Mutation_Annotation/*
    04 profiles      -> 04_Boolean_Model_Inputs/* (+ Excel workbooks)
    05 qc            -> 06_Quality_Control/*
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import classify, model, profiles, samples, schema, variants
from . import coverage as coverage_mod
from .paths import Layout

SYNTHETIC_MARKER = "SYNTHETIC_FIXTURE.txt"
BOOL_COLS = ["selected", "eligible_type", "barcode_valid", "profile_status_available"]


def is_synthetic(study_dir: Path) -> bool:
    return (Path(study_dir) / SYNTHETIC_MARKER).exists()


def verify_study_identity(study_dir: Path, study: str) -> str:
    meta = Path(study_dir) / "meta_study.txt"
    if not meta.exists():
        raise FileNotFoundError(f"{meta} missing: cannot verify study identity")
    for line in meta.read_text(encoding="utf-8").splitlines():
        if line.startswith("cancer_study_identifier:"):
            got = line.split(":", 1)[1].strip()
            if got != study:
                raise ValueError(f"meta_study.txt identifies study '{got}', expected '{study}'")
            return got
    raise ValueError("meta_study.txt has no cancer_study_identifier")


def _read_bool_csv(path, bool_cols) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    for c in bool_cols:
        if c in df.columns:
            df[c] = df[c] == "True"
    return df


def load_master(layout: Layout) -> pd.DataFrame:
    m = _read_bool_csv(layout.processed / "sample_master_all.csv", BOOL_COLS)
    m["n_samples_for_patient"] = m["n_samples_for_patient"].astype(int)
    return m


# ------------------------------------------------------------------ 02
def run_sample_master(layout: Layout, study: str, allowed_types=("01", "05"), profiled_first: bool = True) -> pd.DataFrame:
    layout.ensure()
    d = layout.study_dir(study)
    verify_study_identity(d, study)
    cs = samples.read_cbio_table(d / "data_clinical_sample.txt")
    cp_path = d / "data_clinical_patient.txt"
    cp = samples.read_cbio_table(cp_path) if cp_path.exists() else None
    seq_path = d / "case_lists" / "cases_sequenced.txt"
    seq = samples.read_case_list(seq_path) if seq_path.exists() else None
    policy = samples.SelectionPolicy(tuple(allowed_types), profiled_first)
    master = samples.build_sample_master(cs, seq, policy, cp)
    master.to_csv(layout.processed / "sample_master_all.csv", index=False)
    master[master["selected"]].to_csv(layout.processed / "eligible_sample_master.csv", index=False)
    master[~master["selected"]].to_csv(layout.processed / "excluded_samples.csv", index=False)
    cs.to_csv(layout.processed / "sample_metadata.csv", index=False)
    layout.qc.mkdir(parents=True, exist_ok=True)
    samples.cohort_counts(master).to_csv(layout.qc / "cohort_counts.csv", index=False)
    samples.selection_report(master).to_csv(layout.qc / "sample_selection_report.csv", index=False)
    (layout.processed / "selection_policy.txt").write_text(policy.describe() + "\n")
    return master


# ------------------------------------------------------------------ 03
def run_variants(layout: Layout, study: str, policy: classify.Policy = classify.DEFAULT_POLICY,
                 write_clean: bool = True) -> pd.DataFrame:
    layout.ensure()
    d = layout.study_dir(study)
    master = load_master(layout)
    clean = layout.processed / "cleaned_mutation_data.csv.gz" if write_clean else None
    scan = variants.scan_maf(d / "data_mutations.txt", clean_out=clean)
    ann = variants.annotate_variants(scan.target, master, policy)
    first = ["Patient_ID", "Sample_ID", "gene", "protein_change", "Variant_Classification", "functional_interpretation",
             "boolean_feature", "evidence_source", "confidence", "mapping_justification", "rule_id", "evidence_status",
             "qualifying_mutation", "linked", "in_selected_cohort", "duplicate_record"]
    ann = ann[first + [c for c in ann.columns if c not in first]]
    ann.to_csv(layout.annotation / "curated_mutation_table.csv", index=False)
    nf1_potential = ann[(ann["gene"] == "NF1") & ann["rule_id"].isin(profiles.POTENTIAL_NF1_RULE_REASONS)]
    review_cols = [c for c in [
        "Patient_ID", "Sample_ID", "HGVSc", "HGVSp_Short", "Transcript_ID", "splice_position_class",
        "Variant_Classification", "functional_interpretation", "boolean_feature", "confidence",
        "evidence_source", "mapping_justification", "evidence_status", "rule_id"
    ] if c in nf1_potential.columns]
    layout.qc.mkdir(parents=True, exist_ok=True)
    nf1_potential[review_cols].to_csv(layout.qc / "nf1_potential_variant_review.csv", index=False)
    pd.DataFrame(classify.mapping_table(policy)).to_csv(layout.annotation / "mutation_to_boolean_mapping.csv", index=False)
    used = ann[ann["qualifying_mutation"]].groupby("rule_id")["Sample_ID"].nunique().rename("n_samples_observed")
    ev = pd.DataFrame(classify.mapping_table(policy)).join(used, on="rule_id")
    ev["n_samples_observed"] = ev["n_samples_observed"].fillna(0).astype(int)
    ev.to_csv(layout.annotation / "mutation_evidence_table.csv", index=False)
    unlinked = sorted(scan.samples_with_any_record - set(master["sample_id"]))
    summary = {"n_maf_rows": scan.n_rows, "maf_columns": scan.columns, "variant_classification_counts": scan.class_counts,
               "n_barcodes_with_any_record": len(scan.samples_with_any_record), "unlinked_barcodes": unlinked,
               "n_target_rows": int(len(ann)),
               "barcodes_with_record_in_selected": int(len(scan.samples_with_any_record & set(master.loc[master['selected'], 'sample_id'])))}
    layout.qc.mkdir(parents=True, exist_ok=True)
    (layout.qc / "maf_scan_summary.json").write_text(json.dumps(summary, indent=2))
    return ann


def load_annotated(layout: Layout) -> pd.DataFrame:
    return _read_bool_csv(layout.annotation / "curated_mutation_table.csv",
                          ["qualifying_mutation", "linked", "in_selected_cohort", "duplicate_record"])


# ------------------------------------------------------------------ 04
def _coverage(layout: Layout, study: str, master: pd.DataFrame):
    """Mutation coverage (never mixed with CNA coverage). Returns ({gene: samples}, CoverageDecision)."""
    d = layout.study_dir(study)
    seq_path = d / "case_lists" / "cases_sequenced.txt"
    seq = samples.read_case_list(seq_path) if seq_path.exists() else None
    meta_path = d / "meta_mutations.txt"
    meta = samples.read_meta(meta_path) if meta_path.exists() else None
    mpath = d / "data_gene_panel_matrix.txt"
    matrix = samples.read_gene_panel_matrix(mpath) if mpath.exists() else None
    panel_dir = layout.raw / "reference_data" / "gene_panels"   # shared definitions live at the repo root, not under the study
    return coverage_mod.build_coverage(master["sample_id"], seq, meta, matrix, panel_dir)


def prepare_cna(layout: Layout, study: str, mode: str = "auto"):
    """-> (nf1_calls | None, cna_profiled_ids | None, info dict). Modes: off | auto | required.

    auto: use CNA only if data_cna.txt is present, and then it MUST validate (DISCRETE metadata, discrete NF1 row,
          case list). required: every CNA file must be present and valid. off: never read CNA."""
    d = layout.study_dir(study)
    info = {"mode": mode, "used": False, "reason": ""}
    if mode not in ("off", "auto", "required"):
        raise ValueError(f"cna mode must be off/auto/required, got {mode}")
    if mode == "off":
        info["reason"] = "CNA disabled (--cna off)"
        return None, None, info
    data, meta, cases = d / "data_cna.txt", d / "meta_cna.txt", d / "case_lists" / "cases_cna.txt"
    if not data.exists():
        if mode == "required":
            raise FileNotFoundError(f"{data} is required (--cna required) but was not retrieved")
        info["reason"] = "data_cna.txt not present; NF1 copy number NOT assessed"
        return None, None, info
    missing = [p.name for p in (meta, cases) if not p.exists()]
    if missing:
        raise FileNotFoundError(f"data_cna.txt present but {missing} missing: CNA cannot be validated or its coverage established")
    m = samples.read_meta(meta)
    if m.get("datatype") != "DISCRETE" or m.get("genetic_alteration_type") != "COPY_NUMBER_ALTERATION":
        raise ValueError(f"{meta.name}: expected COPY_NUMBER_ALTERATION / DISCRETE, got {m.get('genetic_alteration_type')} / {m.get('datatype')}")
    calls = profiles.read_cna_gene(data, "NF1")            # raises unless values are discrete GISTIC calls
    ids = samples.read_case_list(cases)
    info.update(used=True, reason="validated discrete GISTIC", n_cna_profiled=len(ids), stable_id=m.get("stable_id", ""))
    return calls, ids, info


def run_profiles(layout: Layout, study: str, cna_mode: str = "auto", nf1_cna_as_loss: bool = False,
                 use_cna: bool | None = None) -> pd.DataFrame:
    layout.ensure()
    d = layout.study_dir(study)
    if use_cna is not None:       # backwards-compatible switch
        cna_mode = "required" if use_cna else "off"
    master = load_master(layout)
    ann = load_annotated(layout)
    cov, dec = _coverage(layout, study, master)
    cna, cna_ids, cna_info = prepare_cna(layout, study, cna_mode)
    layout.qc.mkdir(parents=True, exist_ok=True)
    (layout.qc / "coverage_decision.json").write_text(json.dumps({"mutation_coverage": dec.as_dict(), "cna": cna_info}, indent=2))
    source = "SYNTHETIC" if is_synthetic(d) else "TCGA"
    # Primary, conservative interpretation: potential NF1 splice/start-loss variants do not
    # force NF1_loss ON; if no supported NF1 loss is present, the feature is UNKNOWN.
    prof = profiles.build_profiles(
        master, ann, cov, cna, nf1_cna_as_loss, source,
        cna_covered=cna_ids, nf1_potential_as_loss=False,
    )
    profiles.patient_profile_table(prof).to_csv(layout.inputs / "patient_mutation_profiles.csv", index=False)
    profiles.boolean_inputs(prof).to_csv(layout.inputs / "tcga_luad_boolean_inputs.csv", index=False)

    # Separate sensitivity scenario: provisionally treat potential NF1 splice/start-loss
    # variants as NF1_loss=ON. The curated variant table remains unchanged/conservative.
    sens = profiles.build_profiles(
        master, ann, cov, cna, nf1_cna_as_loss, source,
        cna_covered=cna_ids, nf1_potential_as_loss=True,
    )
    profiles.patient_profile_table(sens).to_csv(
        layout.inputs / "patient_mutation_profiles_sensitivity_nf1_potential_on.csv", index=False
    )
    profiles.boolean_inputs(sens).to_csv(
        layout.inputs / "tcga_luad_boolean_inputs_sensitivity_nf1_potential_on.csv", index=False
    )
    potential_rules = set(profiles.POTENTIAL_NF1_RULE_REASONS)
    qnf1 = ann[(ann["gene"] == "NF1") & ann["qualifying_mutation"] & ann["in_selected_cohort"] & ann["linked"] & ~ann["duplicate_record"]]
    potential_ids = set(qnf1.loc[qnf1["rule_id"].isin(potential_rules), "Sample_ID"])
    supported_ids = set(qnf1.loc[(qnf1["boolean_feature"] == "NF1_loss") & ~qnf1["rule_id"].isin(potential_rules), "Sample_ID"])
    potential_only_ids = potential_ids - supported_ids
    overlap_ids = potential_ids & supported_ids
    pd.DataFrame([
        {"metric": "potential_nf1_records", "value": int(qnf1["rule_id"].isin(potential_rules).sum())},
        {"metric": "patients_with_potential_nf1_variant", "value": len(potential_ids)},
        {"metric": "potential_only_patients", "value": len(potential_only_ids)},
        {"metric": "patients_with_supported_and_potential_nf1", "value": len(overlap_ids)},
        {"metric": "primary_potential_only_nf1_loss_unknown", "value": int(prof[prof["sample_id"].isin(potential_only_ids)]["NF1_loss"].eq(profiles.UNKNOWN).sum())},
        {"metric": "sensitivity_potential_carriers_nf1_loss_on", "value": int(sens[sens["sample_id"].isin(potential_ids)]["NF1_loss"].eq(profiles.ON).sum())},
    ]).to_csv(layout.qc / "nf1_sensitivity_summary.csv", index=False)
    with pd.ExcelWriter(layout.inputs / "boolean_feature_dictionary.xlsx") as xw:
        pd.DataFrame(schema.feature_dictionary_rows()).to_excel(xw, sheet_name="features", index=False)
        pd.DataFrame([{"state": k, "meaning": v} for k, v in schema.FEATURE_STATE_DOC.items()]).to_excel(xw, sheet_name="feature_states", index=False)
        pd.DataFrame([{"status": k, "meaning": v} for k, v in schema.STATUS_DOC.items()]).to_excel(xw, sheet_name="gene_status", index=False)
        pd.DataFrame(classify.mapping_table()).to_excel(xw, sheet_name="mapping_rules", index=False)
    layout.docs.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(layout.docs / "data_dictionary.xlsx") as xw:
        pd.DataFrame(schema.dictionary_rows()).to_excel(xw, sheet_name="columns", index=False)
        pd.DataFrame([{"status": k, "meaning": v} for k, v in schema.STATUS_DOC.items()]).to_excel(xw, sheet_name="gene_status", index=False)
    return prof


# ------------------------------------------------------------------ 05
def _check(name, ok, detail, warn=False):
    return {"check": name, "status": "PASS" if ok else ("WARN" if warn else "FAIL"), "detail": detail}


def _status(name, status, detail):
    return {"check": name, "status": status, "detail": detail}


def sample_preservation_checks(master: pd.DataFrame, ann: pd.DataFrame, prof: pd.DataFrame, decision: dict | None) -> list[dict]:
    """Sample-preservation QC. Independent of how build_profiles computed statuses: expectations come from the sample
    master, the variant table and the coverage decision."""
    out = []
    genes = [f"{g}_Status" for g in classify.TARGET_GENES]
    sel = master[master["selected"]]
    counts = prof["sample_id"].value_counts()
    exactly_once = set(prof["sample_id"]) == set(sel["sample_id"]) and bool((counts == 1).all())
    out.append(_check("SELECTED_SAMPLES_REPRESENTED_EXACTLY_ONCE", exactly_once,
                      f"{len(sel)} selected samples, {len(prof)} profile rows, {int((counts > 1).sum())} duplicated, "
                      f"{len(set(sel['sample_id']) - set(prof['sample_id']))} missing, {len(set(prof['sample_id']) - set(sel['sample_id']))} unexpected"))
    all_no_det = (prof[genes] == profiles.NO_DET).all(axis=1)
    any_unknown = (prof[genes] == profiles.UNKNOWN).any(axis=1)
    any_mut = (prof[genes] == profiles.MUTATED).any(axis=1)
    out.append(_status("COHORT_STATUS_BREAKDOWN", "PASS",
                       f"all four genes NO_DETECTED_MUTATION: {int(all_no_det.sum())}; >=1 gene UNKNOWN: {int(any_unknown.sum())}; "
                       f"patients with >=1 qualifying mutation: {int(any_mut.sum())}; total {len(prof)}"))
    mode = (decision or {}).get("mutation_coverage", {}).get("mode")
    q = set(ann.loc[ann["qualifying_mutation"] & ann["in_selected_cohort"] & ann["linked"] & ~ann["duplicate_record"], "Sample_ID"])
    profiled = master["in_sequenced_list"].astype(str).eq("True")
    expected = sel[sel["sample_id"].map(lambda s: s not in q) & sel["sample_id"].isin(set(master.loc[profiled, "sample_id"]))]
    exp_ids = set(expected["sample_id"])
    if mode not in ("WES_SEQUENCED_LIST", "WES_METADATA_ONLY"):
        out.append(_status("MUTATION_NEGATIVE_PROFILED_RETAINED", "WARN",
                           f"cannot be established: coverage mode is {mode!r} (per-gene coverage is not uniform or undetermined); "
                           f"{len(exp_ids)} selected profiled samples have no qualifying variant"))
    else:
        got = prof[prof["sample_id"].isin(exp_ids)]
        lost = exp_ids - set(got["sample_id"])
        wrong = got[~(got[genes] == profiles.NO_DET).all(axis=1)]
        if lost or len(wrong):
            out.append(_status("MUTATION_NEGATIVE_PROFILED_RETAINED", "FAIL",
                               f"{len(lost)} mutation-negative profiled samples missing from the profile table; {len(wrong)} not NO_DETECTED_MUTATION in all four genes"))
        elif not exp_ids:
            out.append(_status("MUTATION_NEGATIVE_PROFILED_RETAINED", "WARN", "no mutation-negative profiled sample found: unexpected for a full cohort, verify the inputs"))
        else:
            out.append(_status("MUTATION_NEGATIVE_PROFILED_RETAINED", "PASS", f"{len(exp_ids)} mutation-negative profiled samples present, each NO_DETECTED_MUTATION in all four genes"))
    return out


def _declared_vs_parsed(d: Path) -> list[dict]:
    out = []
    for name in ("cases_all", "cases_sequenced", "cases_cna"):
        p = d / "case_lists" / f"{name}.txt"
        if not p.exists():
            continue
        n = len(samples.read_case_list(p))
        dec = samples.declared_count(samples.read_case_list_description(p))
        if dec is None:
            out.append(_status(f"CASE_LIST_COUNT:{name}", "WARN", f"{n} ids parsed; no declared count in the description"))
        else:
            out.append(_check(f"CASE_LIST_COUNT:{name}", n == dec, f"{n} ids parsed vs {dec} declared in the same file"))
    return out


def reference_checks(d: Path, study: str, master: pd.DataFrame) -> list[dict]:
    """Compare retrieved data to values a reviewer observed on the inspected version. WARN only: these are not invariants."""
    ref_path = Path(__file__).with_name("reference_checks.json")
    if not ref_path.exists():
        return []
    ref = json.loads(ref_path.read_text()).get(study)
    if not ref:
        return []
    out = []
    p = d / "case_lists" / "cases_sequenced.txt"
    if p.exists():
        n = len(samples.read_case_list(p))
        out.append(_status("REFERENCE_MUTATION_SAMPLE_COUNT", "PASS" if n == ref["mutation_sample_list"] else "WARN",
                           f"{n} retrieved vs {ref['mutation_sample_list']} noted by a reviewer for the version inspected (not an invariant; may reflect a different pinned version)"))
    p = d / "case_lists" / "cases_cna.txt"
    if p.exists():
        n = len(samples.read_case_list(p))
        out.append(_status("REFERENCE_CNA_SAMPLE_COUNT", "PASS" if n == ref["cna_case_list"] else "WARN",
                           f"{n} retrieved vs {ref['cna_case_list']} noted by a reviewer (not an invariant)"))
    m = d / "meta_mutations.txt"
    if m.exists():
        out.append(_status("REFERENCE_MUTATION_ASSAY", "PASS" if coverage_mod.meta_says_wes(samples.read_meta(m)) else "WARN",
                           "meta_mutations describes whole-exome sequencing" if coverage_mod.meta_says_wes(samples.read_meta(m)) else "meta_mutations does not mention whole-exome sequencing"))
    return out


def nf1_potential_sensitivity_checks(layout: Layout, ann: pd.DataFrame, primary: pd.DataFrame) -> list[dict]:
    """Verify conservative and sensitivity handling of potential NF1 loss variants."""
    potential_rules = set(profiles.POTENTIAL_NF1_RULE_REASONS)
    q = ann[(ann["gene"] == "NF1") & ann["qualifying_mutation"] & ann["in_selected_cohort"] & ann["linked"] & ~ann["duplicate_record"]]
    potential_ids = set(q.loc[q["rule_id"].isin(potential_rules), "Sample_ID"])
    supported_ids = set(q.loc[(q["boolean_feature"] == "NF1_loss") & ~q["rule_id"].isin(potential_rules), "Sample_ID"])
    potential_only = potential_ids - supported_ids
    overlap = potential_ids & supported_ids
    pidx = primary.set_index("sample_id")
    missing_primary = potential_ids - set(pidx.index)
    bad_primary = 0
    bad_overlap = 0
    if not missing_primary:
        if potential_only:
            bad_primary = int((pidx.loc[sorted(potential_only), "NF1_loss"] != profiles.UNKNOWN).sum())
        if overlap:
            bad_overlap = int((pidx.loc[sorted(overlap), "NF1_loss"] != profiles.ON).sum())
    out = [
        _check("NF1_POTENTIAL_ONLY_PRIMARY_UNKNOWN", not missing_primary and bad_primary == 0,
               f"{len(potential_only)} potential-only patients; {bad_primary} should be UNKNOWN; {len(missing_primary)} missing profiles"),
        _check("NF1_SUPPORTED_OVERLAP_REMAINS_ON", not missing_primary and bad_overlap == 0,
               f"{len(overlap)} patients with supported + potential variants; {bad_overlap} should remain ON"),
    ]
    sens_path = layout.inputs / "tcga_luad_boolean_inputs_sensitivity_nf1_potential_on.csv"
    if not sens_path.exists():
        out.append(_status("NF1_POTENTIAL_SENSITIVITY_OUTPUT", "FAIL", "sensitivity scenario CSV missing"))
    else:
        sens = pd.read_csv(sens_path, dtype=str, keep_default_na=False)
        sens_idx = sens.set_index("sample_id")
        missing_sens = potential_ids - set(sens_idx.index)
        bad_sens = int((sens_idx.loc[sorted(potential_ids - missing_sens), "NF1_loss"] != profiles.ON).sum()) if potential_ids - missing_sens else 0
        same_samples = set(sens["sample_id"]) == set(primary["sample_id"]) and sens["sample_id"].is_unique
        out.append(_check("NF1_POTENTIAL_SENSITIVITY_OUTPUT", same_samples and not missing_sens and bad_sens == 0,
                          f"{len(potential_ids)} potential carriers; {bad_sens} not ON in sensitivity; {len(missing_sens)} missing; same complete cohort={same_samples}"))
    return out


def run_checks(layout: Layout, study: str, master, ann, prof, allow_synthetic: bool = False) -> list[dict]:
    d = layout.study_dir(study)
    out = []
    try:
        verify_study_identity(d, study)
        out.append(_check("STUDY_ID_MATCHES_META", True, study))
    except (ValueError, FileNotFoundError) as e:
        out.append(_check("STUDY_ID_MATCHES_META", False, str(e)))
    out.append(_check("SAMPLE_IDS_UNIQUE", master["sample_id"].is_unique, f"{len(master)} samples"))
    sel = master[master["selected"]]
    out.append(_check("ONE_SELECTED_SAMPLE_PER_PATIENT", sel["patient_id"].is_unique, f"{len(sel)} selected samples / {sel['patient_id'].nunique()} patients"))
    out.append(_check("EVERY_EXCLUDED_SAMPLE_HAS_REASON", bool((master.loc[~master['selected'], 'exclusion_reason'] != '').all()), f"{int((~master['selected']).sum())} excluded"))
    dec_path = layout.qc / "coverage_decision.json"
    decision = json.loads(dec_path.read_text()) if dec_path.exists() else None
    out += sample_preservation_checks(master, ann, prof, decision)
    out += nf1_potential_sensitivity_checks(layout, ann, prof)
    # coverage decision
    if decision is None:
        out.append(_status("MUTATION_COVERAGE_DECISION", "WARN", "coverage_decision.json missing: run step 4"))
    else:
        mc = decision["mutation_coverage"]
        if mc["mode"] in ("WES_SEQUENCED_LIST", "PANEL") and not mc["missing_panel_definitions"]:
            out.append(_status("MUTATION_COVERAGE_DECISION", "PASS", f"{mc['mode']}: {mc['explanation']}"))
        elif mc["mode"] == "WES_METADATA_ONLY":
            out.append(_status("MUTATION_COVERAGE_DECISION", "WARN", f"{mc['mode']}: {mc['explanation']}"))
        else:
            out.append(_status("MUTATION_COVERAGE_DECISION", "FAIL", f"{mc['mode']}: {mc['explanation']}"))
        cn = decision["cna"]
        out.append(_status("NF1_CNA_STATUS", "PASS" if cn["used"] else "WARN", f"mode={cn['mode']}; used={cn['used']}; {cn.get('reason', '')}"))
    out += _declared_vs_parsed(d)
    out += reference_checks(d, study, master)
    # selection policy
    rp = layout.qc / "sample_selection_report.csv"
    if rp.exists():
        r = pd.read_csv(rp, dtype=str, keep_default_na=False)
        flagged = r[r["issue"].str.contains("SELECTED_SAMPLE_NOT_MUTATION_PROFILED|PROFILED_OVER_UNPROFILED|TYPE_FIRST_POLICY")] if len(r) else r
        out.append(_status("SAMPLE_SELECTION_REPORT", "PASS" if len(flagged) == 0 else "WARN",
                           f"{len(r)} patients listed (multiple eligible samples or review needed); {len(flagged)} with a non-default choice or an unprofiled selected sample: see sample_selection_report.csv"))
    bad = 0
    for g in classify.TARGET_GENES:
        u = prof[prof[f"{g}_Status"] == profiles.UNKNOWN]
        for f in classify.GENE_FEATURES[g]:
            bad += int((u[f] == profiles.OFF).sum())
    out.append(_check("UNKNOWN_NOT_CONVERTED_TO_OFF", bad == 0, f"{bad} OFF features on UNKNOWN genes"))
    valid = all(prof[f].isin([profiles.ON, profiles.OFF, profiles.UNKNOWN]).all() for f in profiles.FEATURES)
    out.append(_check("FEATURE_VALUES_VALID", valid, "ON/OFF/UNKNOWN only"))
    out.append(_check("FEATURE_VOCABULARY_MATCHES_MODEL", set(prof.columns) >= set(profiles.FEATURES) and set(profiles.FEATURES) <= set(model.MUTATION_TAGS), ",".join(profiles.FEATURES)))
    out.append(_check("TARGET_GENES_ONLY_IN_CURATED_TABLE", set(ann["gene"]) <= set(classify.TARGET_GENES), ",".join(sorted(set(ann['gene'])))))
    potential_mask = ann["gene"].eq("NF1") & ann["rule_id"].isin(profiles.POTENTIAL_NF1_RULE_REASONS)
    potential_unmapped = ann.loc[potential_mask, "boolean_feature"].fillna("").astype(str).eq("").all()
    out.append(_check("NF1_POTENTIAL_VARIANTS_UNMAPPED_IN_PRIMARY", potential_unmapped,
                      f"{int(potential_mask.sum())} potential NF1 records; none mapped in conservative annotation"))
    feats = set(ann["boolean_feature"]) - {""}
    out.append(_check("MAPPED_FEATURES_IN_MODEL_VOCABULARY", feats <= set(model.MUTATION_TAGS), ",".join(sorted(feats))))
    on_supported = True
    for f in profiles.FEATURES:
        if f == "NF1_loss":
            continue  # may also come from CNA under an explicit policy
        on_ids = set(prof.loc[prof[f] == profiles.ON, "sample_id"])
        have = set(ann.loc[(ann["boolean_feature"] == f) & ann["in_selected_cohort"], "Sample_ID"])
        on_supported &= on_ids <= have
    out.append(_check("EVERY_ON_FEATURE_HAS_VARIANT_EVIDENCE", on_supported, "ON features trace to variant rows"))
    summ_path = layout.qc / "maf_scan_summary.json"
    if summ_path.exists():
        s = json.loads(summ_path.read_text())
        out.append(_check("UNLINKED_MUTATION_BARCODES", len(s["unlinked_barcodes"]) == 0,
                          f"{len(s['unlinked_barcodes'])} MAF barcodes not found in the sample master (never prefix-matched)", warn=True))
    out.append(_check("DUPLICATE_MUTATION_RECORDS_FLAGGED", True, f"{int(ann['duplicate_record'].sum())} flagged (kept)"))
    from .download import looks_like_html, parse_lfs_pointer
    bad_files = []
    for p in d.rglob("*"):
        if p.is_file() and p.suffix == ".txt":
            with open(p, "rb") as fh:
                head = fh.read(300)
            if parse_lfs_pointer(head) or looks_like_html(head):
                bad_files.append(p.name)
    out.append(_check("RAW_FILES_ARE_NOT_LFS_POINTERS_OR_HTML", not bad_files, ",".join(bad_files) or "ok"))
    man = layout.raw / "source_manifest.json"
    if man.exists():
        mj = json.loads(man.read_text())
        failed = [r["file"] for r in mj["files"] if r["required"] and r["status"] != "OK"]
        out.append(_check("MANIFEST_REQUIRED_FILES_OK", not failed, ",".join(failed) or "all required files OK"))
        out.append(_status("MANIFEST_REF_PINNED", "PASS" if mj.get("ref_pinned") else "WARN",
                           f"ref {mj.get('ref_used')} ({'pinned commit' if mj.get('ref_pinned') else 'moving ref: not reproducible'}); "
                           f"LFS endpoint: {(mj.get('lfs_endpoint') or {}).get('batch_url')} [{(mj.get('lfs_endpoint') or {}).get('source')}]"))
    else:
        out.append(_check("MANIFEST_REQUIRED_FILES_OK", False, "source_manifest.json missing", warn=allow_synthetic))
    syn = is_synthetic(d)
    out.append(_check("DATA_IS_NOT_SYNTHETIC", not syn,
                      "SYNTHETIC TEST FIXTURE: outputs are NOT TCGA data" if syn else "no synthetic marker", warn=syn and allow_synthetic))
    return out


def run_qc(layout: Layout, study: str, allow_synthetic: bool = False) -> list[dict]:
    layout.ensure()
    master = load_master(layout)
    ann = load_annotated(layout)
    prof = pd.read_csv(layout.inputs / "tcga_luad_boolean_inputs.csv", dtype=str, keep_default_na=False)
    checks = run_checks(layout, study, master, ann, prof, allow_synthetic)
    pd.DataFrame(checks).to_csv(layout.qc / "quality_control_log.csv", index=False)
    counts = pd.read_csv(layout.qc / "cohort_counts.csv")
    genes = [f"{g}_Status" for g in classify.TARGET_GENES]
    extra = pd.DataFrame([
        ("selected_samples_all_four_genes_NO_DETECTED_MUTATION", int((prof[genes] == profiles.NO_DET).all(axis=1).sum())),
        ("selected_samples_with_at_least_one_UNKNOWN_gene", int((prof[genes] == profiles.UNKNOWN).any(axis=1).sum())),
        ("patients_with_at_least_one_qualifying_mutation", int((prof[genes] == profiles.MUTATED).any(axis=1).sum()))],
        columns=["metric", "value"])
    pd.concat([counts, extra]).to_csv(layout.qc / "cohort_summary.csv", index=False)
    profiles.mutation_summary(prof).to_csv(layout.qc / "mutation_summary.csv", index=False)
    profiles.feature_summary(prof).to_csv(layout.qc / "feature_summary.csv", index=False)
    profiles.variant_summary(ann).to_csv(layout.qc / "variant_summary.csv", index=False)
    n_fail = sum(c["status"] == "FAIL" for c in checks)
    lines = [f"# Validation report: {study}", "",
             "**Scope.** These checks verify data handling and internal consistency. They do **not** establish biological "
             "validity of the variant classifications or the Boolean model, and this pipeline has **not** been validated "
             "against real TCGA samples unless a run on real retrieved data is documented here.", "",
             f"Result: {sum(c['status']=='PASS' for c in checks)} PASS, {sum(c['status']=='WARN' for c in checks)} WARN, {n_fail} FAIL", "",
             "| Check | Status | Detail |", "|---|---|---|"]
    lines += [f"| {c['check']} | {c['status']} | {c['detail']} |" for c in checks]
    lines += ["", "## Cohort counts", "", "```\n" + pd.concat([counts, extra]).to_string(index=False) + "\n```"]
    (layout.qc / "validation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return checks
