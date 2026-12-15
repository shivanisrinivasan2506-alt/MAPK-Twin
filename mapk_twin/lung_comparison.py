"""Lung-cancer subgrouping and held-out GDSC2 prediction comparison.

Histology is only marked LUAD when an explicit Cell Model Passports sample/model
annotation says adenocarcinoma for a lung/NSCLC model. Broad NSCLC classification
alone is never promoted to LUAD.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from . import ml_response

HISTOLOGY_FILENAME = "cell_line_histology_metadata.csv"
PREDICTION_COLUMNS = {
    "model_id", "cell_line_name", "drug_name",
    "observed_ln_ic50", "predicted_ln_ic50", "absolute_error",
}

CATEGORY_ALL = "All cell lines"
CATEGORY_LUNG = "Lung tissue — all histologies"
CATEGORY_NSCLC = "Non-Small Cell Lung Carcinoma"
CATEGORY_LUAD = "Confirmed LUAD only"


def default_histology_metadata(features: pd.DataFrame) -> pd.DataFrame:
    """Create non-inferential fallbacks from the existing broad annotations."""
    rows = []
    for row in features[["model_id", "cancer_type", "tissue"]].itertuples(index=False):
        cancer_type = str(row.cancer_type)
        tissue = str(row.tissue)
        is_lung_tissue = tissue.strip().casefold() == "lung"
        if not is_lung_tissue:
            histology_class = "NOT_LUNG"
            confidence = "not_applicable"
        elif cancer_type == CATEGORY_NSCLC:
            histology_class = "NSCLC_HISTOLOGY_UNRESOLVED"
            confidence = "not_established_from_broad_classification"
        elif cancer_type == "Small Cell Lung Carcinoma":
            histology_class = "SMALL_CELL_LUNG_CARCINOMA"
            confidence = "broad_cmp_cancer_type_only"
        elif cancer_type == "Squamous Cell Lung Carcinoma":
            histology_class = "SQUAMOUS_CELL_LUNG_CARCINOMA"
            confidence = "broad_cmp_cancer_type_only"
        elif cancer_type == "Mesothelioma":
            histology_class = "MESOTHELIOMA"
            confidence = "broad_cmp_cancer_type_only"
        else:
            histology_class = "OTHER_LUNG_HISTOLOGY_UNRESOLVED"
            confidence = "not_established_from_broad_classification"
        rows.append({
            "model_id": str(row.model_id),
            "histology_raw": "",
            "histology_field": "",
            "histology_class": histology_class,
            "histology_source": "Cell Model Passports processed feature table: tissue/cancer_type only",
            "histology_confidence": confidence,
            "histology_api_status": "NOT_FETCHED",
        })
    return pd.DataFrame(rows)


def load_histology_metadata(
    features: pd.DataFrame,
    path: Path | None = None,
) -> pd.DataFrame:
    """Attach official histology annotations when the API refresh file exists.

    A missing metadata file is not treated as evidence of LUAD. In that case,
    all NSCLC models remain NSCLC_HISTOLOGY_UNRESOLVED.
    """
    if path is None:
        path = ml_response.DEFAULT_ML_ROOT / "data" / "processed" / HISTOLOGY_FILENAME
    base = default_histology_metadata(features)
    if not path.exists():
        return base

    annotation = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {"model_id", "histology_class"}
    missing = required - set(annotation.columns)
    if missing:
        raise ValueError(f"Histology annotation file lacks columns: {sorted(missing)}")
    annotation["model_id"] = annotation["model_id"].astype(str).str.strip()
    if annotation["model_id"].eq("").any() or annotation["model_id"].duplicated().any():
        raise ValueError("Histology annotation must have one unique non-empty model_id per row.")
    merged = base.drop(columns=[c for c in base.columns if c != "model_id"]).merge(
        annotation, on="model_id", how="left", validate="one_to_one"
    )
    merged = base.merge(
        merged,
        on="model_id",
        how="left",
        suffixes=("_fallback", ""),
        validate="one_to_one",
    )
    for column in [
        "histology_raw", "histology_field", "histology_class", "histology_source",
        "histology_confidence", "histology_api_status",
    ]:
        fallback = f"{column}_fallback"
        if column not in merged.columns:
            merged[column] = ""
        if fallback in merged.columns:
            values = merged[column].astype(str).str.strip()
            empty = values.eq("") | values.str.casefold().isin({"nan", "none"})
            merged.loc[empty, column] = merged.loc[empty, fallback]
            merged.drop(columns=fallback, inplace=True)
        merged[column] = merged[column].fillna("").astype(str)

    # Never let a metadata file classify a non-lung model as confirmed LUAD.
    tissue_lookup = features.set_index("model_id")["tissue"].astype(str)
    is_lung = merged["model_id"].map(tissue_lookup).str.casefold().eq("lung")
    invalid_luad = merged["histology_class"].eq("LUAD_CONFIRMED") & ~is_lung
    merged.loc[invalid_luad, "histology_class"] = "HISTOLOGY_CONFLICT_REQUIRES_REVIEW"
    return merged


def add_histology_to_features(
    features: pd.DataFrame,
    histology: pd.DataFrame,
) -> pd.DataFrame:
    if features["model_id"].astype(str).duplicated().any():
        raise ValueError("Cell-line feature table contains duplicate Sanger model IDs.")
    cols = [
        "model_id", "histology_raw", "histology_field", "histology_class",
        "histology_source", "histology_confidence", "histology_api_status",
    ]
    out = features.merge(histology[cols], on="model_id", how="left", validate="one_to_one")
    out["histology_class"] = out["histology_class"].fillna("NOT_ASSESSED")
    for column in cols[1:]:
        out[column] = out[column].fillna("")
    return out


def category_counts(frame: pd.DataFrame) -> pd.DataFrame:
    tissue_lung = frame["tissue"].astype(str).str.strip().str.casefold().eq("lung")
    nsclc = frame["cancer_type"].astype(str).eq(CATEGORY_NSCLC)
    luad = frame["histology_class"].astype(str).eq("LUAD_CONFIRMED")
    categories = [
        (CATEGORY_ALL, pd.Series(True, index=frame.index)),
        (CATEGORY_LUNG, tissue_lung),
        (CATEGORY_NSCLC, nsclc),
    ]
    # LUAD is exposed as a category only when at least one source-verified model exists.
    if int(luad.sum()) > 0:
        categories.append((CATEGORY_LUAD, luad))
    return pd.DataFrame([
        {"category": name, "n_cell_lines": int(frame.loc[mask, "model_id"].nunique())}
        for name, mask in categories
    ])


def filter_cell_lines(frame: pd.DataFrame, category: str) -> pd.DataFrame:
    if category == CATEGORY_ALL:
        filtered = frame
    elif category == CATEGORY_LUNG:
        filtered = frame[frame["tissue"].astype(str).str.strip().str.casefold().eq("lung")]
    elif category == CATEGORY_NSCLC:
        filtered = frame[frame["cancer_type"].astype(str).eq(CATEGORY_NSCLC)]
    elif category == CATEGORY_LUAD:
        filtered = frame[frame["histology_class"].astype(str).eq("LUAD_CONFIRMED")]
        if filtered.empty:
            raise ValueError("Confirmed LUAD filter requested but no explicit source-verified LUAD histology is available.")
    else:
        raise ValueError(f"Unknown cell-line category: {category}")
    return filtered.sort_values(["cell_line_name", "model_id"], kind="stable").reset_index(drop=True)


def load_heldout_predictions(results_dir: Path | None = None) -> pd.DataFrame:
    if results_dir is None:
        results_dir = ml_response.RESULTS_DIR
    pieces = []
    for drug, stem in [
        ("Gefitinib", "gefitinib_test_predictions.csv"),
        ("Dabrafenib", "dabrafenib_test_predictions.csv"),
        ("Trametinib", "trametinib_test_predictions.csv"),
    ]:
        path = results_dir / stem
        if not path.exists():
            raise FileNotFoundError(f"Held-out prediction file is missing: {path}")
        part = pd.read_csv(path, dtype={"model_id": str})
        missing = PREDICTION_COLUMNS - set(part.columns)
        if missing:
            raise ValueError(f"{stem} lacks columns: {sorted(missing)}")
        part["model_id"] = part["model_id"].astype(str).str.strip()
        if part["model_id"].eq("").any() or part["model_id"].duplicated().any():
            raise ValueError(f"{stem} must contain one held-out row per unique Sanger model_id.")
        for column in ["observed_ln_ic50", "predicted_ln_ic50"]:
            part[column] = pd.to_numeric(part[column], errors="coerce")
        part = part.dropna(subset=["observed_ln_ic50", "predicted_ln_ic50"]).copy()
        part["drug_name"] = drug
        part["absolute_error"] = (part["observed_ln_ic50"] - part["predicted_ln_ic50"]).abs()
        pieces.append(part)
    return pd.concat(pieces, ignore_index=True)


def join_heldout_to_metadata(
    heldout: pd.DataFrame,
    features_with_histology: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    metadata_columns = [
        "model_id", "cell_line_name", "cancer_type", "tissue", "histology_raw",
        "histology_class", "histology_source", "histology_confidence",
    ]
    right = features_with_histology[metadata_columns].copy()
    if right["model_id"].duplicated().any():
        raise ValueError("Cell-line metadata contains duplicate model_id values; cannot join predictions safely.")
    joined = heldout.merge(
        right,
        on="model_id",
        how="left",
        suffixes=("_prediction", "_metadata"),
        validate="many_to_one",
        indicator=True,
    )
    unmatched = sorted(joined.loc[joined["_merge"].ne("both"), "model_id"].astype(str).unique())
    joined = joined.loc[joined["_merge"].eq("both")].drop(columns="_merge")
    if "cell_line_name_metadata" in joined.columns:
        joined["cell_line_name"] = joined["cell_line_name_metadata"].fillna(joined["cell_line_name_prediction"])
        joined.drop(columns=["cell_line_name_metadata", "cell_line_name_prediction"], inplace=True)
    return joined, unmatched


def filter_heldout_comparisons(joined: pd.DataFrame, category: str) -> pd.DataFrame:
    if category == CATEGORY_ALL:
        return joined.copy()
    if category == CATEGORY_LUNG:
        return joined[joined["tissue"].astype(str).str.strip().str.casefold().eq("lung")].copy()
    if category == CATEGORY_NSCLC:
        return joined[joined["cancer_type"].astype(str).eq(CATEGORY_NSCLC)].copy()
    if category == CATEGORY_LUAD:
        return joined[joined["histology_class"].astype(str).eq("LUAD_CONFIRMED")].copy()
    raise ValueError(f"Unknown cell-line category: {category}")


def _metric_summary(group: pd.DataFrame, small_n_threshold: int = 30) -> dict[str, Any]:
    n = int(group["model_id"].nunique())
    observed = group["observed_ln_ic50"].astype(float).to_numpy()
    predicted = group["predicted_ln_ic50"].astype(float).to_numpy()
    if n == 0:
        mae = rmse = r2 = rho = np.nan
    else:
        mae = float(mean_absolute_error(observed, predicted))
        rmse = float(np.sqrt(mean_squared_error(observed, predicted)))
        r2 = float(r2_score(observed, predicted)) if n >= 2 else np.nan
        rho_value = spearmanr(observed, predicted).statistic if n >= 2 else np.nan
        rho = float(rho_value) if np.isfinite(rho_value) else np.nan
    return {
        "n_heldout_cell_lines": n,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Spearman_rho": rho,
        "sample_size_flag": "SMALL_SUBGROUP_INTERPRET_EXPLORATORILY" if n < small_n_threshold else "OK",
    }


def summarize_heldout_by_drug(joined_filtered: pd.DataFrame, small_n_threshold: int = 30) -> pd.DataFrame:
    rows = []
    for drug in ml_response.DRUG_MODEL_FILES:
        group = joined_filtered[joined_filtered["drug_name"].eq(drug)]
        rows.append({"Drug": drug, **_metric_summary(group, small_n_threshold)})
    return pd.DataFrame(rows)


def scatter_axis_range(joined_filtered: pd.DataFrame) -> tuple[float, float]:
    values = pd.concat([
        joined_filtered.get("observed_ln_ic50", pd.Series(dtype=float)),
        joined_filtered.get("predicted_ln_ic50", pd.Series(dtype=float)),
    ], ignore_index=True).dropna().astype(float)
    if values.empty:
        return (-1.0, 1.0)
    low, high = float(values.min()), float(values.max())
    if low == high:
        pad = max(abs(low) * 0.05, 0.5)
    else:
        pad = (high - low) * 0.05
    return low - pad, high + pad


def make_observed_predicted_figure(
    group: pd.DataFrame,
    drug: str,
    axis_range: tuple[float, float] | None = None,
):
    import plotly.graph_objects as go

    subset = group[group["drug_name"].eq(drug)].copy()
    if axis_range is None:
        axis_range = scatter_axis_range(group)
    fig = go.Figure()
    if not subset.empty:
        fig.add_trace(go.Scatter(
            x=subset["observed_ln_ic50"],
            y=subset["predicted_ln_ic50"],
            mode="markers",
            marker={"size": 10, "opacity": 0.8, "color": "#1F7A8C", "line": {"width": 1, "color": "#FFFFFF"}},
            text=subset["cell_line_name"],
            customdata=np.column_stack([
                subset["model_id"].astype(str),
                subset["absolute_error"].astype(float).round(4).astype(str),
            ]),
            hovertemplate=(
                "Cell line: %{text}<br>Sanger model ID: %{customdata[0]}"
                "<br>Observed LN_IC50: %{x:.3f}<br>Predicted LN_IC50: %{y:.3f}"
                "<br>Absolute error: %{customdata[1]}<extra></extra>"
            ),
            name="Held-out cell lines",
        ))
    fig.add_trace(go.Scatter(
        x=[axis_range[0], axis_range[1]],
        y=[axis_range[0], axis_range[1]],
        mode="lines",
        line={"dash": "dash", "color": "#9FB1B8", "width": 1.5},
        name="Perfect prediction (y = x)",
        hoverinfo="skip",
    ))
    fig.update_layout(
        title=f"{drug}: held-out observed vs predicted LN_IC50",
        xaxis_title="Observed GDSC2 LN_IC50",
        yaxis_title="Predicted LN_IC50",
        xaxis={"range": list(axis_range), "zeroline": False},
        yaxis={"range": list(axis_range), "zeroline": False, "scaleanchor": "x", "scaleratio": 1},
        legend={"orientation": "h", "y": -0.22},
        margin={"l": 20, "r": 20, "t": 55, "b": 75},
    )
    from .viz import style_figure
    style_figure(fig)
    return fig


def default_comparison_category(counts: pd.DataFrame) -> str:
    categories = set(counts["category"].astype(str))
    if CATEGORY_NSCLC in categories and int(counts.loc[counts["category"].eq(CATEGORY_NSCLC), "n_cell_lines"].iloc[0]) > 0:
        return CATEGORY_NSCLC
    return CATEGORY_ALL
