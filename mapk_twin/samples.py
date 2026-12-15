"""Sample master: the complete, documented foundation of the cohort.

The cohort starts from the study's *sample list* (data_clinical_sample.txt), never
from the mutation file. Every sample is kept in the master with either
``selected=True`` or an explicit ``exclusion_reason``.

TCGA barcode anatomy (cBioPortal uses the 15-character sample form):
    TCGA-05-4244-01     project-TSS-participant-sampleType(2 digits)[vial letter]
    patient_id  = first 12 chars  (TCGA-05-4244)
    sample type = digits 14-15    (01 primary solid tumour, 06 metastatic, 11 normal ...)
Patient IDs and sample IDs are different identifiers and are stored separately.
Barcodes are parsed, not blindly truncated: a barcode that does not follow the
pattern is flagged and excluded.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

SAMPLE_TYPES = {
    "01": "Primary Solid Tumor", "02": "Recurrent Solid Tumor",
    "03": "Primary Blood Derived Cancer - Peripheral Blood", "04": "Recurrent Blood Derived Cancer - Bone Marrow",
    "05": "Additional - New Primary", "06": "Metastatic", "07": "Additional Metastatic",
    "08": "Human Tumor Original Cells", "09": "Primary Blood Derived Cancer - Bone Marrow",
    "10": "Blood Derived Normal", "11": "Solid Tissue Normal", "12": "Buccal Cell Normal",
    "13": "EBV Immortalized Normal", "14": "Bone Marrow Normal", "20": "Control Analyte",
    "40": "Recurrent Blood Derived Cancer - Peripheral Blood", "50": "Cell Lines",
    "60": "Primary Xenograft Tissue", "61": "Cell Line Derived Xenograft Tissue",
}
_BARCODE = re.compile(r"^(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})-(\d{2})([A-Z]?)(?:-.*)?$")


@dataclass(frozen=True)
class SelectionPolicy:
    """Explicit sample-selection policy (documented in docs/TECHNICAL_REPORT.md).

    1. ELIGIBLE TYPES (``allowed_types``, default 01 primary solid tumour and 05 additional new primary).
       Metastatic (06/07), recurrent (02) and normal samples are NOT eligible: they are different biology and would
       change what 'primary LUAD cohort' means. Widening this is an explicit, documented decision, never a default.
    2. One sample per patient, ranked by (applied in this order):
         profiled_first=True  (default): mutation-profiled > unprofiled, then type priority (01 > 05), then vial, then ID.
         profiled_first=False (legacy):  type priority first, then mutation-profiled, then vial, then ID.
       Rationale for the default: an unprofiled sample can only yield UNKNOWN status, so a profiled eligible sample of the
       same patient is preferred. This can pick a type-05 tumour over an unprofiled type-01 tumour; every such case is
       recorded (``selection_reason``) and listed in the selection report for review.
    3. If the sequenced list is unavailable the profiled criterion is skipped and the report says so.
    """
    allowed_types: tuple[str, ...] = ("01", "05")
    profiled_first: bool = True

    def describe(self) -> str:
        order = ("mutation-profiled, then type priority" if self.profiled_first else "type priority, then mutation-profiled")
        return ("Eligible sample types in priority order: "
                + ", ".join(f"{c} ({SAMPLE_TYPES.get(c, '?')})" for c in self.allowed_types)
                + f". One sample per patient, ranked by {order}, then vial letter, then sample ID. "
                  "Metastatic/recurrent/normal samples are excluded by default.")


def parse_barcode(barcode: str) -> dict:
    """Parse a TCGA barcode into patient id, sample-type code and vial."""
    b = (barcode or "").strip()
    m = _BARCODE.match(b)
    if not m:
        return {"valid": False, "patient_id": "", "sample_type_code": "", "vial": ""}
    return {"valid": True, "patient_id": m.group(1), "sample_type_code": m.group(2), "vial": m.group(3)}


# ------------------------------------------------------------------ readers
def _skip_comment_lines(path) -> int:
    """Count leading '#' lines (cBioPortal metadata rows). We skip by line count, not by
    pandas ``comment='#'``, which would truncate any data line containing '#'."""
    n = 0
    opener = open
    if str(path).endswith(".gz"):
        import gzip
        opener = gzip.open
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("#"):
                n += 1
            else:
                break
    return n


def read_cbio_table(path) -> pd.DataFrame:
    """Read a cBioPortal tab-separated data file as strings."""
    return pd.read_csv(path, sep="\t", skiprows=_skip_comment_lines(path), dtype=str,
                       keep_default_na=False, low_memory=False)


def read_case_list(path) -> set[str]:
    """Parse a cBioPortal case list (``case_list_ids: A<TAB>B ...``)."""
    ids: set[str] = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("case_list_ids:"):
            ids |= {t for t in re.split(r"[\t ]+", line.split(":", 1)[1].strip()) if t}
    if not ids:
        raise ValueError(f"No 'case_list_ids:' entries found in {path}")
    return ids


def read_meta(path) -> dict[str, str]:
    """cBioPortal meta file ('key: value' lines)."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if ":" in line and not line.startswith("#"):
            k, v = line.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def read_case_list_description(path) -> str:
    return read_meta(path).get("case_list_description", "")


def declared_count(description: str) -> int | None:
    """'... (566 samples)' -> 566 (taken from the retrieved file itself, never hardcoded)."""
    m = re.search(r"\((\d+) samples?\)", description or "")
    return int(m.group(1)) if m else None


NO_PANEL = {"", "NA", "N/A", "NONE"}
# Assay designations cBioPortal writes in the gene panel matrix for whole-exome studies. They are NOT gene panel IDs:
# there is no reference_data/gene_panels/WXS.txt (DataHub curation docs: WES/WGS studies skip the panel definition).
WES_DESIGNATIONS = {"WXS", "WES"}


def is_wes_designation(value: str) -> bool:
    return str(value).strip().upper() in WES_DESIGNATIONS


def read_gene_panel_matrix(path) -> pd.DataFrame:
    """data_gene_panel_matrix.txt as a table (SAMPLE_ID + one column per profile, e.g. 'mutations')."""
    df = read_cbio_table(path)
    if "SAMPLE_ID" not in df.columns:
        raise ValueError(f"{path}: gene panel matrix has no SAMPLE_ID column (columns: {list(df.columns)})")
    return df


def mutation_panel_map(matrix: pd.DataFrame, column: str = "mutations") -> dict[str, str]:
    if column not in matrix.columns:
        raise ValueError(f"gene panel matrix has no '{column}' column (columns: {list(matrix.columns)})")
    return {s: (p if p.strip().upper() not in NO_PANEL and not is_wes_designation(p) else "")
            for s, p in zip(matrix["SAMPLE_ID"], matrix[column])}


def mutation_assay_counts(matrix: pd.DataFrame, sample_ids=None, column: str = "mutations") -> dict:
    """Raw per-profile entries of the matrix -> {"wes": {sample ids marked WXS/WES}, "panel": {sample: id},
    "na": {sample ids with no entry}}. Lets coverage tell a whole-exome designation from a real panel ID."""
    if column not in matrix.columns:
        raise ValueError(f"gene panel matrix has no '{column}' column (columns: {list(matrix.columns)})")
    keep = None if sample_ids is None else set(sample_ids)
    out = {"wes": set(), "panel": {}, "na": set()}
    for sid, v in zip(matrix["SAMPLE_ID"], matrix[column]):
        if keep is not None and sid not in keep:
            continue
        v = str(v).strip()
        if is_wes_designation(v):
            out["wes"].add(sid)
        elif v.upper() in NO_PANEL:
            out["na"].add(sid)
        else:
            out["panel"][sid] = v
    return out


def panels_in_matrix(path, column: str = "mutations") -> set[str]:
    """Panel IDs actually assigned for the mutation profile (empty set = no panel assigned to any sample)."""
    return {p for p in mutation_panel_map(read_gene_panel_matrix(path), column).values() if p}


def read_gene_panel(path) -> set[str]:
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("gene_list:"):
            return {g for g in re.split(r"[\t ]+", line.split(":", 1)[1].strip()) if g}
    raise ValueError(f"No 'gene_list:' in {path}")


# ------------------------------------------------------------------ master
def build_sample_master(clinical_sample: pd.DataFrame, sequenced_ids: set[str] | None = None,
                        policy: SelectionPolicy = SelectionPolicy(), clinical_patient: pd.DataFrame | None = None,
                        extra_cols=("CANCER_TYPE", "CANCER_TYPE_DETAILED", "ONCOTREE_CODE", "SAMPLE_TYPE")) -> pd.DataFrame:
    """One row per sample in the clinical sample file, with selection outcome.

    Columns: sample_id, patient_id, patient_id_clinical, sample_type_code, sample_type,
    vial, in_sequenced_list, eligible_type, type_rank, selected, exclusion_reason,
    selected_sample_for_patient, n_samples_for_patient, + passthrough metadata.
    """
    need = {"SAMPLE_ID", "PATIENT_ID"}
    if need - set(clinical_sample.columns):
        raise KeyError(f"clinical sample table missing {sorted(need - set(clinical_sample.columns))}")
    cs = clinical_sample.copy()
    dups = cs["SAMPLE_ID"][cs["SAMPLE_ID"].duplicated()].unique().tolist()
    if dups:
        raise ValueError(f"Duplicate SAMPLE_ID in clinical sample file: {dups[:5]}")

    parsed = cs["SAMPLE_ID"].map(parse_barcode)
    m = pd.DataFrame({
        "sample_id": cs["SAMPLE_ID"].values,
        "patient_id_clinical": cs["PATIENT_ID"].values,
        "patient_id": [p["patient_id"] for p in parsed],
        "sample_type_code": [p["sample_type_code"] for p in parsed],
        "vial": [p["vial"] for p in parsed],
        "barcode_valid": [p["valid"] for p in parsed],
    })
    m["sample_type"] = m["sample_type_code"].map(SAMPLE_TYPES).fillna("")
    for c in extra_cols:
        if c in cs.columns:  # clinical passthrough; never overwrite barcode-derived columns
            m["clinical_" + c.lower()] = cs[c].values
    m["in_sequenced_list"] = (m["sample_id"].isin(sequenced_ids) if sequenced_ids is not None else pd.NA)
    rank = {c: i for i, c in enumerate(policy.allowed_types)}
    m["type_rank"] = m["sample_type_code"].map(rank)
    m["eligible_type"] = m["type_rank"].notna()

    reason = pd.Series("", index=m.index, dtype=object)
    reason[~m["barcode_valid"]] = "UNPARSEABLE_BARCODE"
    mismatch = m["barcode_valid"] & (m["patient_id"] != m["patient_id_clinical"])
    reason[mismatch] = "PATIENT_ID_MISMATCH_BARCODE_VS_CLINICAL"
    ineligible = m["barcode_valid"] & ~mismatch & ~m["eligible_type"]
    reason[ineligible] = ("SAMPLE_TYPE_NOT_ELIGIBLE:" + m["sample_type_code"] + " " + m["sample_type"])[ineligible]
    m["exclusion_reason"] = reason
    m["selected"] = False
    m["selected_sample_for_patient"] = ""

    cand = m[m["exclusion_reason"] == ""].copy()
    cand["_type_rank"] = cand["sample_type_code"].map(rank)
    have_seq = sequenced_ids is not None
    cand["_unprofiled"] = (~cand["in_sequenced_list"].astype(bool)).astype(int) if have_seq else 0
    cand["_vial"] = cand["vial"]
    keys_profiled = ["patient_id", "_unprofiled", "_type_rank", "_vial", "sample_id"]
    keys_type = ["patient_id", "_type_rank", "_unprofiled", "_vial", "sample_id"]
    chosen_keys = keys_profiled if policy.profiled_first else keys_type
    winners = cand.sort_values(chosen_keys, kind="mergesort").drop_duplicates("patient_id", keep="first")
    type_first = cand.sort_values(keys_type, kind="mergesort").drop_duplicates("patient_id", keep="first")
    win_map = dict(zip(winners["patient_id"], winners["sample_id"]))
    tf_map = dict(zip(type_first["patient_id"], type_first["sample_id"]))
    n_cand = cand.groupby("patient_id")["sample_id"].count().to_dict()
    n_types = cand.groupby("patient_id")["sample_type_code"].nunique().to_dict()
    m.loc[m["sample_id"].isin(winners["sample_id"]), "selected"] = True
    losers = (m["exclusion_reason"] == "") & ~m["selected"]
    m.loc[losers, "exclusion_reason"] = ["NOT_SELECTED_OTHER_SAMPLE_PREFERRED:" + win_map[p] for p in m.loc[losers, "patient_id"]]
    m["selected_sample_for_patient"] = m["patient_id"].map(win_map).fillna("")
    reasons = {}
    for pid, sid in win_map.items():
        if n_cand[pid] == 1:
            reasons[sid] = "ONLY_ELIGIBLE_SAMPLE"
        elif sid != tf_map[pid]:
            reasons[sid] = "PROFILED_OVER_UNPROFILED_PREFERRED_TYPE"
        elif (not policy.profiled_first) and have_seq and bool(
                (cand.loc[cand["sample_id"] == sid, "_unprofiled"].iloc[0] == 1)
                and (cand.loc[cand["patient_id"] == pid, "_unprofiled"] == 0).any()):
            reasons[sid] = "TYPE_FIRST_POLICY_UNPROFILED_OVER_PROFILED"
        elif n_types[pid] > 1:
            reasons[sid] = "PREFERRED_TYPE"
        else:
            reasons[sid] = "TIEBREAK_VIAL_OR_ID"
    m["selection_reason"] = m["sample_id"].map(reasons).fillna("")
    m["profile_status_available"] = have_seq
    m["n_samples_for_patient"] = m.groupby("patient_id")["sample_id"].transform("count")
    m["n_eligible_candidates"] = m["patient_id"].map(n_cand).fillna(0).astype(int)
    if clinical_patient is not None and "PATIENT_ID" in clinical_patient.columns:
        m.attrs["patients_without_sample"] = sorted(set(clinical_patient["PATIENT_ID"]) - set(m["patient_id_clinical"]))
    return m.drop(columns=["type_rank"]).reset_index(drop=True)


def selection_report(master: pd.DataFrame) -> pd.DataFrame:
    """Patients whose selection needs review: several eligible samples, a non-default choice, or a selected sample that is
    not mutation-profiled. One row per patient with an ``issue``."""
    rows = []
    prof_known = bool(master["profile_status_available"].any())
    for pid, g in master[master["patient_id"] != ""].groupby("patient_id"):
        elig = g[g["selected"] | g["exclusion_reason"].str.startswith("NOT_SELECTED_OTHER_SAMPLE_PREFERRED")]
        sel = g[g["selected"]]
        if sel.empty:
            continue
        s0 = sel.iloc[0]
        issues = []
        if len(elig) > 1:
            issues.append("MULTIPLE_ELIGIBLE_SAMPLES")
        if s0["selection_reason"].startswith(("PROFILED_OVER_UNPROFILED", "TYPE_FIRST_POLICY")):
            issues.append(s0["selection_reason"])
        if prof_known and not bool(s0["in_sequenced_list"]):
            issues.append("SELECTED_SAMPLE_NOT_MUTATION_PROFILED")
        if not issues:
            continue
        others = [f"{r.sample_id}(type {r.sample_type_code}, profiled={r.in_sequenced_list})" for r in elig.itertuples() if r.sample_id != s0["sample_id"]]
        rows.append({"patient_id": pid, "selected_sample": s0["sample_id"], "selected_type": s0["sample_type_code"],
                     "selected_profiled": s0["in_sequenced_list"], "selection_reason": s0["selection_reason"],
                     "other_eligible_samples": "; ".join(others), "issue": ";".join(issues)})
    return pd.DataFrame(rows, columns=["patient_id", "selected_sample", "selected_type", "selected_profiled", "selection_reason", "other_eligible_samples", "issue"])


def cohort_counts(master: pd.DataFrame) -> pd.DataFrame:
    """Counts computed from the data (never hardcoded)."""
    sel = master[master["selected"]]
    seq = master["in_sequenced_list"]
    rows = [
        ("samples_in_clinical_sample_file", len(master)),
        ("unique_patients_in_sample_file", master["patient_id_clinical"].nunique()),
        ("samples_excluded", int((~master["selected"]).sum())),
        ("eligible_selected_samples", len(sel)),
        ("eligible_selected_patients", sel["patient_id"].nunique()),
        ("patients_with_multiple_samples", int((master.groupby("patient_id")["sample_id"].count() > 1).sum())),
    ]
    if not seq.isna().all():
        rows += [("selected_samples_in_sequenced_list", int(sel["in_sequenced_list"].astype(bool).sum())),
                 ("selected_samples_not_in_sequenced_list", int((~sel["in_sequenced_list"].astype(bool)).sum()))]
    else:
        rows.append(("sequenced_list_available", 0))
    for code, n in master["exclusion_reason"].str.split(":").str[0].value_counts().items():
        if code:
            rows.append((f"excluded_{code}", int(n)))
    return pd.DataFrame(rows, columns=["metric", "value"])
