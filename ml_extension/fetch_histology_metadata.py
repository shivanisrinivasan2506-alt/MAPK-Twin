"""Fetch official Cell Model Passports sample/model histology for NSCLC models.

Run from project root:
    python -m ml_extension.fetch_histology_metadata

The script is intentionally explicit: only a source field that names lung
adenocarcinoma can produce LUAD_CONFIRMED. Broad NSCLC labels remain unresolved.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

API_BASE = "https://api.cellmodelpassports.sanger.ac.uk"
DEFAULT_FEATURES = Path(__file__).resolve().parent / "data" / "processed" / "cell_line_mutation_features.csv"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "data" / "processed" / "cell_line_histology_metadata.csv"
DEFAULT_PROVENANCE = Path(__file__).resolve().parent / "data" / "processed" / "cell_line_histology_provenance.json"

# Explicit fields only. cancer_type itself is not histology; cancer_type_detail is
# retained because the model annotation can contain a more detailed pathology term.
HISTOLOGY_KEYS = {
    "histology", "histopathology", "histologytype", "histologicaltype",
    "histopathologictype", "histopathologicdiagnosis", "histologicaldiagnosis",
    "tumourhistology", "tumorhistology", "tumourhistopathology", "tumorhistopathology",
    "histologydetail", "histopathologydetail", "morphology", "morphologydescription",
    "cancertypedetail", "cancertypedescription",
}


def _key_norm(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).casefold())


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value).strip()


def _get_related(included: list[dict[str, Any]], node: dict[str, Any], rel_name: str) -> dict[str, Any]:
    relationship = (node.get("relationships") or {}).get(rel_name, {})
    data = relationship.get("data")
    if isinstance(data, list):
        data = data[0] if data else None
    if not isinstance(data, dict):
        return {}
    wanted = (data.get("type"), str(data.get("id")))
    for item in included:
        if (item.get("type"), str(item.get("id"))) == wanted:
            return item
    return {}


def _candidate_histology_fields(attributes: dict[str, Any], source_prefix: str) -> list[tuple[str, str]]:
    found = []
    for key, value in attributes.items():
        norm = _key_norm(key)
        if (norm in HISTOLOGY_KEYS or "histolog" in norm or "histopatholog" in norm or norm.startswith("morpholog")):
            text = _as_text(value)
            if text and text.casefold() not in {"na", "n/a", "unknown", "not known", "none", "null"}:
                found.append((f"{source_prefix}.{key}", text))
    return found


def classify_histology(
    candidates: list[tuple[str, str]],
    cancer_type: str,
    tissue: str,
) -> tuple[str, str, str, str]:
    """Return raw text, field provenance, class and confidence.

    LUAD_CONFIRMED requires (1) Lung tissue, (2) CMP NSCLC cancer type and
    (3) an explicit upstream histology/detail value containing adenocarcinoma.
    Mixed adenosquamous labels are not silently classed as pure adenocarcinoma.
    """
    if not candidates:
        return "", "", "NSCLC_HISTOLOGY_UNRESOLVED", "not_reported_by_api"
    raw = " | ".join(value for _, value in candidates)
    fields = " | ".join(field for field, _ in candidates)
    text = raw.casefold()
    is_lung = str(tissue).strip().casefold() == "lung"
    is_nsclc = str(cancer_type).strip() == "Non-Small Cell Lung Carcinoma"

    if any(term in text for term in ("adenosquamous", "mixed histology", "mixed carcinoma")):
        return raw, fields, "NSCLC_HISTOLOGY_UNRESOLVED", "mixed_histology_requires_review"
    if is_lung and is_nsclc and "adenocarcinoma" in text:
        return raw, fields, "LUAD_CONFIRMED", "explicit_cmp_histology_label"
    if "small cell" in text:
        return raw, fields, "SMALL_CELL_LUNG_CARCINOMA", "explicit_cmp_histology_label"
    if "squamous" in text:
        return raw, fields, "SQUAMOUS_CELL_LUNG_CARCINOMA", "explicit_cmp_histology_label"
    if "large cell" in text:
        return raw, fields, "OTHER_NSCLC_HISTOLOGY_CONFIRMED", "explicit_cmp_histology_label"
    return raw, fields, "NSCLC_HISTOLOGY_UNRESOLVED", "explicit_label_not_specific_enough"


def build_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=4, connect=4, read=4, status=4,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.headers.update({
        "Accept": "application/vnd.api+json, application/json",
        "User-Agent": "MAPK-Twin-educational-histology-curation/0.2.5",
    })
    return session


def fetch_one(session: requests.Session, model_row: pd.Series, timeout: int = 40) -> dict[str, Any]:
    model_id = str(model_row["model_id"])
    url = f"{API_BASE}/models/{model_id}"
    params = {"include": "sample,sample.tissue,sample.cancer_type,sample.patient"}
    retrieved_at = datetime.now(timezone.utc).isoformat()
    response = session.get(url, params=params, timeout=timeout)
    response.raise_for_status()
    body = response.json()
    model_obj = body.get("data") or {}
    if not model_obj:
        return {
            "model_id": model_id, "sample_id": "", "histology_raw": "",
            "histology_field": "", "histology_class": "NSCLC_HISTOLOGY_UNRESOLVED",
            "histology_source": "Cell Model Passports API /models/{model_id}",
            "histology_confidence": "model_not_found_or_no_data", "histology_api_status": "NO_DATA",
            "retrieved_at_utc": retrieved_at,
        }
    included = body.get("included") or []
    sample_obj = _get_related(included, model_obj, "sample")
    sample_attrs = sample_obj.get("attributes") or {}
    model_attrs = model_obj.get("attributes") or {}
    sample_id = sample_obj.get("id", "")

    candidates = (
        _candidate_histology_fields(sample_attrs, "sample.attributes")
        + _candidate_histology_fields(model_attrs, "model.attributes")
    )
    sample_tissue = _get_related(included, sample_obj, "tissue").get("attributes", {}).get("name", "")
    sample_cancer = _get_related(included, sample_obj, "cancer_type").get("attributes", {}).get("name", "")
    tissue = _as_text(sample_tissue) or str(model_row.get("tissue", ""))
    cancer_type = _as_text(sample_cancer) or str(model_row.get("cancer_type", ""))
    raw, field, histology_class, confidence = classify_histology(candidates, cancer_type, tissue)

    return {
        "model_id": model_id,
        "sample_id": _as_text(sample_id),
        "histology_raw": raw,
        "histology_field": field,
        "histology_class": histology_class,
        "histology_source": "Cell Model Passports API: " + (field or "sample/model annotation fields not reported"),
        "histology_confidence": confidence,
        "histology_api_status": "OK",
        "api_tissue": tissue,
        "api_cancer_type": cancer_type,
        "retrieved_at_utc": retrieved_at,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch Cell Model Passports histology metadata for NSCLC models.")
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--provenance", type=Path, default=DEFAULT_PROVENANCE)
    parser.add_argument("--delay", type=float, default=0.25, help="Seconds between requests (default 0.25; <=4 requests/s).")
    parser.add_argument("--timeout", type=int, default=40)
    parser.add_argument("--resume", action="store_true", help="Reuse successful rows already present in output.")
    args = parser.parse_args()

    if not args.features.exists():
        raise SystemExit(f"Cell-line features not found: {args.features}")
    features = pd.read_csv(args.features, dtype={"model_id": str})
    required = {"model_id", "cancer_type", "tissue"}
    if required - set(features.columns):
        raise SystemExit(f"Feature table missing columns: {sorted(required - set(features.columns))}")
    features["model_id"] = features["model_id"].astype(str).str.strip()
    if features["model_id"].duplicated().any():
        raise SystemExit("Duplicate model_id values in cell-line feature table.")
    nsclc = features[features["cancer_type"].astype(str).eq("Non-Small Cell Lung Carcinoma")].copy()
    if nsclc.empty:
        raise SystemExit("No NSCLC models found in the feature table.")

    existing: dict[str, dict[str, Any]] = {}
    if args.resume and args.output.exists():
        old = pd.read_csv(args.output, dtype=str, keep_default_na=False)
        for row in old.to_dict(orient="records"):
            if row.get("histology_api_status") == "OK":
                existing[str(row["model_id"])] = row

    session = build_session()
    records: list[dict[str, Any]] = []
    failures = 0
    print(f"Fetching official Cell Model Passports histology for {len(nsclc)} NSCLC models...")
    for i, (_, row) in enumerate(nsclc.iterrows(), start=1):
        model_id = str(row["model_id"])
        if model_id in existing:
            records.append(existing[model_id])
            print(f"[{i}/{len(nsclc)}] {model_id}: reused cached API result")
            continue
        try:
            result = fetch_one(session, row, timeout=args.timeout)
        except Exception as exc:  # preserve a traceable unresolved row rather than inventing histology
            failures += 1
            result = {
                "model_id": model_id, "sample_id": "", "histology_raw": "",
                "histology_field": "", "histology_class": "NSCLC_HISTOLOGY_UNRESOLVED",
                "histology_source": "Cell Model Passports API request failed",
                "histology_confidence": "api_error_unresolved",
                "histology_api_status": f"ERROR: {type(exc).__name__}: {exc}",
                "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            }
        records.append(result)
        print(f"[{i}/{len(nsclc)}] {model_id}: {result['histology_class']} ({result['histology_api_status']})")
        if args.delay > 0 and i < len(nsclc):
            time.sleep(args.delay)

    output = pd.DataFrame(records).sort_values("model_id")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)

    provenance = {
        "source": "Wellcome Sanger Cell Model Passports REST API",
        "api_base": API_BASE,
        "endpoint_pattern": "/models/{model_id}?include=sample,sample.tissue,sample.cancer_type,sample.patient",
        "documentation": "https://depmap.sanger.ac.uk/documentation/api/endpoints/",
        "retrieval_date_utc": datetime.now(timezone.utc).isoformat(),
        "input_feature_table": str(args.features),
        "n_input_nsclc_models": int(len(nsclc)),
        "n_api_success": int(output["histology_api_status"].eq("OK").sum()),
        "n_api_failures": int(output["histology_api_status"].astype(str).str.startswith("ERROR").sum()),
        "n_confirmed_luad": int(output["histology_class"].eq("LUAD_CONFIRMED").sum()),
        "n_histology_unresolved": int(output["histology_class"].eq("NSCLC_HISTOLOGY_UNRESOLVED").sum()),
        "classification_rule": "LUAD_CONFIRMED only when explicit CMP histology/detail text contains adenocarcinoma, model tissue is Lung, and broad cancer_type is Non-Small Cell Lung Carcinoma; mixed adenosquamous labels are not treated as pure LUAD.",
        "note": "No histology is inferred from cell-line names. Missing/ambiguous metadata remain unresolved.",
    }
    args.provenance.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print("\nSummary:")
    print(json.dumps(provenance, indent=2))
    return 0 if failures == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
