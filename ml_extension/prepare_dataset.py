"""Prepare a leakage-aware MAPK-inhibitor ML table from Cell Model Passports + GDSC2.

Important: mutation-positive records are joined to GDSC2 by SANGER_MODEL_ID/model_id.
Models are only assigned zero mutation flags when mutation profiling is marked as
available. Missing mutation data are never silently treated as wild type.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(__file__).resolve().parent / "data" / "raw"
PROCESSED = Path(__file__).resolve().parent / "data" / "processed"

# A focused, biologically motivated driver panel covering RTK/RAS/MAPK and common
# cooperating pathways. Presence means a reported driver mutation in the summary,
# not that the gene is necessarily functionally activated in every context.
GENE_PANEL = [
    "EGFR", "KRAS", "NRAS", "HRAS", "BRAF", "ARAF", "RAF1", "MAP2K1", "MAP2K2",
    "NF1", "NF2", "RASA1", "PTPN11", "SOS1", "ERBB2", "ERBB3", "MET", "ALK",
    "RET", "ROS1", "FGFR1", "FGFR2", "FGFR3", "KIT", "PDGFRA", "PIK3CA",
    "PIK3CB", "AKT1", "PTEN", "STK11", "TP53", "KEAP1",
]

MAPK_DRUG_HINTS = [
    "trametinib", "dabrafenib", "erlotinib", "gefitinib", "afatinib", "lapatinib",
    "selumetinib", "binimetinib", "vemurafenib", "encorafenib", "osimertinib",
    "pd-0325901", "pd0325901", "plx-4720", "plx4720", "sb590885", "azd6244",
    "azd8330", "rdea119", "refametinib",
]


def norm_col(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def find_col(df: pd.DataFrame, candidates: Iterable[str], required: bool = True) -> str | None:
    lookup = {norm_col(c): c for c in df.columns}
    for candidate in candidates:
        key = norm_col(candidate)
        if key in lookup:
            return lookup[key]
    if required:
        raise KeyError(
            f"Could not find any of columns {list(candidates)}. Available columns: {list(df.columns)}"
        )
    return None


def read_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run: python -m ml_extension.download_data"
        )
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path, compression="infer", low_memory=False)


def truthy(value: object) -> bool:
    if pd.isna(value):
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    text = str(value).strip().lower()
    return text in {"1", "1.0", "true", "yes", "y", "available", "available_data", "present"}


def get_mutation_available_ids(models: pd.DataFrame, availability: pd.DataFrame | None) -> set[str]:
    model_id_col = find_col(models, ["model_id", "sanger_model_id", "sidm"])
    mut_flag_col = find_col(models, ["mutation_data", "mutations_data", "mutation_available"], required=False)
    if mut_flag_col:
        mask = models[mut_flag_col].map(truthy)
        return set(models.loc[mask, model_id_col].astype(str).str.strip())

    if availability is not None:
        avail_id_col = find_col(availability, ["model_id", "sanger_model_id", "sidm"], required=False)
        if avail_id_col:
            # Wide availability matrix: a mutation-related column has true/yes values.
            mutation_cols = [c for c in availability.columns if "mutat" in norm_col(c)]
            if mutation_cols:
                flags = availability[mutation_cols].apply(lambda col: col.map(truthy)).any(axis=1)
                return set(availability.loc[flags, avail_id_col].astype(str).str.strip())
            # Long availability matrix: dataset name + availability indicator.
            dataset_col = find_col(availability, ["dataset", "dataset_name", "data_type", "omics_type"], required=False)
            available_col = find_col(availability, ["available", "is_available", "availability", "status"], required=False)
            if dataset_col:
                subset = availability[availability[dataset_col].astype(str).str.contains("mutat", case=False, na=False)]
                if available_col:
                    subset = subset[subset[available_col].map(truthy)]
                if not subset.empty:
                    return set(subset[avail_id_col].astype(str).str.strip())

    raise ValueError(
        "Cannot establish which models were mutation-profiled. The model list did not expose a usable mutation_data flag, "
        "and the availability matrix could not be interpreted. Refusing to treat missing mutation rows as wild type. "
        "Inspect the headers of model_list_latest.csv.gz and model_dataset_availability_latest.csv.gz."
    )


def build_mutation_matrix(mutations: pd.DataFrame, valid_ids: set[str]) -> pd.DataFrame:
    mid = find_col(mutations, ["model_id", "sanger_model_id", "sidm"])
    gene = find_col(mutations, ["gene_symbol", "hugo_symbol", "gene"])
    protein_col = find_col(mutations, ["protein_mutation", "aa_mutation", "hgvsp_short"], required=False)
    columns = [mid, gene] + ([protein_col] if protein_col else [])
    mut = mutations[columns].copy()
    mut[mid] = mut[mid].astype(str).str.strip()
    mut[gene] = mut[gene].astype(str).str.strip().str.upper()
    mut = mut[mut[mid].isin(valid_ids) & mut[gene].isin(GENE_PANEL)].copy()
    mut = mut.drop_duplicates([mid, gene] + ([protein_col] if protein_col else []))

    matrix = pd.crosstab(mut[mid], mut[gene])
    matrix = matrix.reindex(columns=GENE_PANEL, fill_value=0)
    matrix = (matrix > 0).astype(int)
    matrix.columns = [f"mut_{g}" for g in matrix.columns]
    matrix.index.name = "model_id"
    matrix["n_panel_mutated_genes"] = matrix.sum(axis=1)

    # A few variant-level flags are useful because the Boolean twin distinguishes,
    # for example, KRAS G12C from other KRAS drivers. These are additive features;
    # gene-level flags remain available for the rest of the panel.
    variant_specs = {
        "EGFR_L858R": ("EGFR", r"L858R"),
        "EGFR_T790M": ("EGFR", r"T790M"),
        "EGFR_G719X": ("EGFR", r"G719[ASC]"),
        "EGFR_EX19DEL": ("EGFR", r"(?:E746|L747|A750).*DEL|DEL.*(?:746|747|750)"),
        "EGFR_EX20INS": ("EGFR", r"INS.*(?:763|764|770|771|772|773)|(?:763|764|770|771|772|773).*INS"),
        "KRAS_G12C": ("KRAS", r"G12C"),
        "KRAS_G12D": ("KRAS", r"G12D"),
        "KRAS_G12V": ("KRAS", r"G12V"),
        "KRAS_G12A": ("KRAS", r"G12A"),
        "KRAS_G13D": ("KRAS", r"G13D"),
        "KRAS_Q61": ("KRAS", r"Q61[HKLR]"),
        "BRAF_V600E": ("BRAF", r"V600E"),
    }
    variant_rows = []
    if protein_col:
        mut["_protein_norm"] = mut[protein_col].fillna("").astype(str).str.upper().str.replace("P.", "", regex=False)
        for feature, (required_gene, pattern) in variant_specs.items():
            matched = mut[(mut[gene] == required_gene) & mut["_protein_norm"].str.contains(pattern, regex=True, na=False)]
            variant_rows.append(pd.Series(1, index=matched[mid].drop_duplicates(), name=f"variant_{feature}"))
    if variant_rows:
        variant_matrix = pd.concat(variant_rows, axis=1).fillna(0).astype(int)
        matrix = matrix.join(variant_matrix, how="outer").fillna(0)
        for feature in variant_specs:
            col = f"variant_{feature}"
            if col not in matrix.columns:
                matrix[col] = 0
    else:
        for feature in variant_specs:
            matrix[f"variant_{feature}"] = 0
    matrix.index.name = "model_id"
    return matrix.reset_index()


def select_mapk_drugs(gdsc: pd.DataFrame) -> pd.Series:
    names = gdsc["drug_name"].fillna("").astype(str)
    target = gdsc.get("putative_target", pd.Series("", index=gdsc.index)).fillna("").astype(str)
    pathway = gdsc.get("pathway_name", pd.Series("", index=gdsc.index)).fillna("").astype(str)
    text = (names + " " + target + " " + pathway).str.lower()
    hint_mask = names.str.lower().apply(lambda name: any(hint in name for hint in MAPK_DRUG_HINTS))
    target_mask = text.str.contains(r"mapk|mek|raf|braf|egfr|erk|ras pathway", regex=True, na=False)
    return hint_mask | target_mask


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=RAW)
    parser.add_argument("--out-dir", type=Path, default=PROCESSED)
    parser.add_argument("--cancer-type", default=None,
                        help="Optional case-insensitive substring filter, e.g. 'lung adenocarcinoma'. Default: pan-cancer.")
    parser.add_argument("--max-rmse", type=float, default=0.30,
                        help="Keep fitted curves with RMSE <= this value. Use a higher value only with justification.")
    args = parser.parse_args()

    model_list = read_table(args.raw_dir / "model_list_latest.csv.gz")
    mutation_summary = read_table(args.raw_dir / "mutations_summary_latest.csv.gz")
    gdsc = read_table(args.raw_dir / "GDSC2_fitted_dose_response_27Oct23.xlsx")
    availability_path = args.raw_dir / "model_dataset_availability_latest.csv.gz"
    availability = read_table(availability_path) if availability_path.exists() else None

    model_id_col = find_col(model_list, ["model_id", "sanger_model_id", "sidm"])
    model_name_col = find_col(model_list, ["model_name", "cell_line_name", "name"], required=False)
    model_type_col = find_col(model_list, ["model_type", "modeltype"], required=False)
    cancer_col = find_col(model_list, ["cancer_type", "cancer_type_detail", "tcga_desc"], required=False)
    tissue_col = find_col(model_list, ["tissue", "tissue_type"], required=False)
    patient_col = find_col(model_list, ["patient_id", "sidp"], required=False)
    parent_col = find_col(model_list, ["parent_id"], required=False)

    models = model_list.copy()
    models[model_id_col] = models[model_id_col].astype(str).str.strip()
    if model_type_col:
        kind = models[model_type_col].astype(str).str.lower()
        cell_line_mask = kind.str.contains("cell", na=False) & ~kind.str.contains("organoid", na=False)
        if cell_line_mask.any():
            models = models[cell_line_mask].copy()
        else:
            print("WARNING: model_type column found, but no rows matched 'cell'; not filtering model types.")

    mutation_available_ids = get_mutation_available_ids(models, availability)
    cell_model_ids = set(models[model_id_col].astype(str))
    valid_ids = mutation_available_ids & cell_model_ids
    print(f"Cell line models in annotation table: {len(cell_model_ids):,}")
    print(f"Models with mutation data available: {len(valid_ids):,}")

    mutation_features = build_mutation_matrix(mutation_summary, valid_ids)
    # Preserve genuinely mutation-profiled models with no reported driver mutation in the panel.
    eligible_models = models[models[model_id_col].isin(valid_ids)].copy()
    rename = {model_id_col: "model_id"}
    if model_name_col:
        rename[model_name_col] = "cell_line_name"
    if cancer_col:
        rename[cancer_col] = "cancer_type"
    if tissue_col:
        rename[tissue_col] = "tissue"
    if patient_col:
        rename[patient_col] = "patient_id"
    if parent_col:
        rename[parent_col] = "parent_id"
    eligible_models = eligible_models.rename(columns=rename)
    keep = [c for c in ["model_id", "cell_line_name", "cancer_type", "tissue", "patient_id", "parent_id"] if c in eligible_models.columns]
    eligible_models = eligible_models[keep].drop_duplicates("model_id")
    # Related models from the same donor/patient should stay together during ML splitting.
    patient_values = eligible_models.get("patient_id", pd.Series("", index=eligible_models.index)).fillna("").astype(str).str.strip()
    parent_values = eligible_models.get("parent_id", pd.Series("", index=eligible_models.index)).fillna("").astype(str).str.strip()
    model_values = eligible_models["model_id"].astype(str).str.strip()
    listed_as_parent = set(parent_values[parent_values.ne("")])
    fallback_groups = []
    for model_id, parent_id in zip(model_values, parent_values):
        if parent_id:
            fallback_groups.append("FAMILY:" + parent_id)
        elif model_id in listed_as_parent:
            fallback_groups.append("FAMILY:" + model_id)
        else:
            fallback_groups.append("MODEL:" + model_id)
    eligible_models["split_group"] = [
        "PATIENT:" + patient if patient else fallback
        for patient, fallback in zip(patient_values, fallback_groups)
    ]
    feature_table = eligible_models.merge(mutation_features, on="model_id", how="left", validate="one_to_one")
    mut_cols = [c for c in feature_table.columns if c.startswith(("mut_", "variant_"))] + ["n_panel_mutated_genes"]
    feature_table[mut_cols] = feature_table[mut_cols].fillna(0).astype(int)

    gdsc_id = find_col(gdsc, ["SANGER_MODEL_ID", "model_id", "sidm"])
    drug_col = find_col(gdsc, ["DRUG_NAME", "drug_name"])
    target_col = find_col(gdsc, ["PUTATIVE_TARGET", "putative_target"], required=False)
    pathway_col = find_col(gdsc, ["PATHWAY_NAME", "pathway_name"], required=False)
    gdsc_cancer_col = find_col(gdsc, ["CANCER_TYPE", "TCGA_DESC", "cancer_type"], required=False)
    ln_col = find_col(gdsc, ["LN_IC50", "ln_ic50"])
    auc_col = find_col(gdsc, ["AUC", "auc"], required=False)
    rmse_col = find_col(gdsc, ["RMSE", "rmse"], required=False)

    response = pd.DataFrame({
        "model_id": gdsc[gdsc_id].astype(str).str.strip(),
        "drug_name": gdsc[drug_col].astype(str).str.strip(),
        "ln_ic50": pd.to_numeric(gdsc[ln_col], errors="coerce"),
    })
    if auc_col:
        response["auc"] = pd.to_numeric(gdsc[auc_col], errors="coerce")
    if rmse_col:
        response["rmse"] = pd.to_numeric(gdsc[rmse_col], errors="coerce")
    if target_col:
        response["putative_target"] = gdsc[target_col].astype(str)
    if pathway_col:
        response["pathway_name"] = gdsc[pathway_col].astype(str)
    if gdsc_cancer_col:
        response["gdsc_cancer_type"] = gdsc[gdsc_cancer_col].astype(str)
    response = response.dropna(subset=["ln_ic50"])
    if "rmse" in response.columns:
        response = response[response["rmse"].isna() | (response["rmse"] <= args.max_rmse)]

    merged = response.merge(feature_table, on="model_id", how="inner", validate="many_to_one")
    if "gdsc_cancer_type" in merged.columns:
        if "cancer_type" in merged.columns:
            merged["cancer_type"] = merged["cancer_type"].replace({"nan": np.nan, "None": np.nan, "": np.nan})
            merged["cancer_type"] = merged["cancer_type"].fillna(merged["gdsc_cancer_type"])
        else:
            merged = merged.rename(columns={"gdsc_cancer_type": "cancer_type"})
        if "gdsc_cancer_type" in merged.columns and "cancer_type" in merged.columns:
            merged = merged.drop(columns=["gdsc_cancer_type"])
    if args.cancer_type:
        if "cancer_type" not in merged.columns:
            raise ValueError("No cancer_type column is available for the requested filter.")
        before = len(merged)
        merged = merged[merged["cancer_type"].astype(str).str.contains(args.cancer_type, case=False, na=False)].copy()
        print(f"Cancer type filter '{args.cancer_type}': {before:,} -> {len(merged):,} drug-response rows")

    if merged.empty:
        raise RuntimeError("No GDSC2 response rows matched mutation-profiled cell lines. Check model ID columns and data versions.")

    # GDSC2 can list the same compound more than once for internal tracking. Collapse
    # repeated model-drug pairs rather than treating them as independent observations.
    agg = {"ln_ic50": "median"}
    if "auc" in merged.columns:
        agg["auc"] = "median"
    if "rmse" in merged.columns:
        agg["rmse"] = "median"
    for col in ["cell_line_name", "cancer_type", "tissue", "patient_id", "parent_id", "split_group", "putative_target", "pathway_name"]:
        if col in merged.columns:
            agg[col] = "first"
    for col in [c for c in merged.columns if c.startswith(("mut_", "variant_"))] + ["n_panel_mutated_genes"]:
        agg[col] = "first"
    merged = merged.groupby(["model_id", "drug_name"], as_index=False, dropna=False).agg(agg)

    mut_features = [c for c in merged.columns if c.startswith("mut_")] + ["n_panel_mutated_genes"]
    if not any(merged[c].sum() > 0 for c in mut_features if c.startswith("mut_")):
        raise RuntimeError("The selected mutation panel contains no positive driver flags after joining. Inspect mutation-summary fields/coverage.")

    mapk_mask = select_mapk_drugs(merged)
    mapk = merged[mapk_mask].copy()
    if mapk.empty:
        print("WARNING: no candidate drugs matched curated MAPK/EGFR/RAF/MEK names or target annotations.")
        print("Available GDSC2 drugs (top 30 by matched models):")
        print(merged.groupby("drug_name")["model_id"].nunique().sort_values(ascending=False).head(30).to_string())
        raise RuntimeError("No MAPK-related compounds found. Check drug annotations or specify an updated candidate list.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    feature_table.to_csv(args.out_dir / "cell_line_mutation_features.csv", index=False)
    merged.to_csv(args.out_dir / "all_matched_drug_response_rows.csv.gz", index=False, compression="gzip")
    mapk.to_csv(args.out_dir / "mapk_training_table.csv", index=False)
    counts = (mapk.groupby(["drug_name", "putative_target", "pathway_name"], dropna=False)
              .agg(n_cell_lines=("model_id", "nunique"), n_rows=("model_id", "size"))
              .reset_index().sort_values("n_cell_lines", ascending=False))
    counts.to_csv(args.out_dir / "mapk_drug_availability.csv", index=False)

    print("\nCandidate MAPK/EGFR/RAF/MEK compounds by matched, mutation-profiled cell lines:")
    print(counts.to_string(index=False))
    print("\nFiles written:")
    for name in ["cell_line_mutation_features.csv", "all_matched_drug_response_rows.csv.gz", "mapk_training_table.csv", "mapk_drug_availability.csv"]:
        path = args.out_dir / name
        print(f" - {path} ({path.stat().st_size:,} bytes)")
    print("\nInterpretation: zero in a mut_* column means no driver mutation in that gene was listed in the driver-mutation summary for a model marked as mutation-profiled; it does not prove biological wild type.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
