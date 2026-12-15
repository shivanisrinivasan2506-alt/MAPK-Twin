"""MAPK-Twin: Virtual Cancer Patient Simulator (Streamlit).

Run:  streamlit run app.py
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st

from mapk_twin import model, patients, sweep, viz, ml_response, lung_comparison

# Real cohort outputs. Override paths with environment variables when needed.
DATA_PATH = Path(os.environ.get("MAPK_TWIN_COHORT") or Path(__file__).parent / "data" / "tcga_luad_cohort.csv")
SENSITIVITY_DATA_PATH = Path(
    os.environ.get("MAPK_TWIN_SENSITIVITY_COHORT")
    or Path(__file__).parent / "data" / "tcga_luad_cohort_sensitivity_nf1_potential_on.csv"
)

st.set_page_config(page_title="MAPK-Twin", page_icon=":material/hub:", layout="wide")

# Follows Streamlit's own Settings > Theme choice (Light / Dark / Use system).
try:
    UI_MODE = st.context.theme.type or "light"
except Exception:  # noqa: BLE001  (older Streamlit / bare mode)
    UI_MODE = "light"
viz.set_theme(UI_MODE)
_ui_dir = Path(__file__).parent
_css = "".join(
    (_ui_dir / f).read_text(encoding="utf-8")
    for f in (["ui_style.css", "ui_dark.css"] if UI_MODE == "dark" else ["ui_style.css"])
    if (_ui_dir / f).exists()
)
if _css:
    st.markdown(f"<style>{_css}</style>", unsafe_allow_html=True)


class Notes:
    """Collects warnings so they render in a 'Notes & caveats' block at the bottom, not mid-page."""

    def __init__(self):
        self.items: list[tuple[str, str]] = []

    def add(self, text: str, icon: str = ":material/warning:"):
        self.items.append((text, icon))

    def render(self, title: str = "Notes & caveats"):
        if not self.items:
            return
        st.markdown(f'<div class="mt-notes-title">{title}<span>{len(self.items)} to be aware of</span></div>',
                    unsafe_allow_html=True)
        for text, icon in self.items:
            st.warning(text, icon=icon)


page_notes, notes_sim, notes_heat, notes_ml = Notes(), Notes(), Notes(), Notes()


@st.cache_data(show_spinner=False)
def _load_default(path: str, mtime: float) -> pd.DataFrame:  # mtime in the key: replacing the CSV refreshes the cache
    return patients.load_cohort(path) if mtime >= 0 else patients.synthetic_cohort()


def default_cohort(path: Path = DATA_PATH) -> pd.DataFrame:
    return _load_default(str(path), path.stat().st_mtime if path.exists() else -1.0)


@st.cache_data(show_spinner="Loading cell-line mutation profiles ...")
def _load_ml_features(path: str, mtime: float, manifest_path: str, manifest_mtime: float) -> pd.DataFrame:
    manifest = ml_response.read_model_manifest(Path(manifest_path))
    frame = ml_response.load_cell_line_features(Path(path))
    ml_response.validate_feature_table(frame, manifest)
    return frame


@st.cache_data(show_spinner=False)
def _load_ml_availability(path: str, mtime: float) -> dict[str, set[str]]:
    return ml_response.load_training_availability(Path(path))


@st.cache_resource(show_spinner="Loading fitted drug-response models ...")
def _load_ml_bundles(model_dir: str, version_key: str) -> dict:
    # Model artifacts are joblib pickles; ml_response enforces the exact sklearn
    # version recorded during training before deserializing them.
    return ml_response.load_model_bundles(Path(model_dir))


@st.cache_data(show_spinner="Reading MAF ...")
def cohort_from_upload(raw: bytes, per_class: int, seed: int) -> pd.DataFrame:
    """LEGACY quick-upload: mutation-bearing samples only, representative subset. Not a cohort."""
    import io

    profiles = patients.profiles_from_maf(patients.read_maf(io.BytesIO(raw)))
    return patients.select_cohort(profiles, per_class=per_class, seed=seed)


def tag_chips(tags: frozenset[str]) -> str:
    if not tags:
        return "no supported EGFR/KRAS/BRAF/NF1 alteration (ON)"
    return " · ".join(model.MUTATION_LABELS[t] for t in sorted(tags))


GENES = ["EGFR", "KRAS", "BRAF", "NF1"]
STATUS_ICON = {"MUTATED": "MUTATED", "NO_DETECTED_MUTATION": "no detected mutation", "UNKNOWN": "UNKNOWN (coverage unavailable)"}


# ---------------------------------------------------------------- sidebar
st.sidebar.markdown('<div class="mt-brand">MAPK-Twin<span>Virtual patient simulator</span></div>', unsafe_allow_html=True)
st.sidebar.markdown('<div class="mt-side-label">Cohort</div>', unsafe_allow_html=True)
mode = st.sidebar.radio("Source", ["Default cohort", "Upload cBioPortal MAF (legacy, subset)"])
legacy_subset = mode.startswith("Upload")
scenario = "Conservative primary"
cohort_path = DATA_PATH
if not legacy_subset and SENSITIVITY_DATA_PATH.exists():
    scenario = st.sidebar.radio(
        "NF1 interpretation scenario",
        ["Conservative primary", "Sensitivity: potential NF1 loss ON"],
        index=0,
        help=("Primary: potential-only NF1 splice/start-loss variants remain UNKNOWN. "
              "Sensitivity: provisionally treats those variants as NF1_loss=ON; this is not a pathogenicity claim."),
    )
    if scenario.startswith("Sensitivity"):
        cohort_path = SENSITIVITY_DATA_PATH
if legacy_subset:
    up = st.sidebar.file_uploader("data_mutations.txt", type=["txt", "tsv", "maf"])
    per_class = st.sidebar.slider("Patients per genotype class", 1, 15, 6)
    seed = st.sidebar.number_input("Random seed", 0, 9999, 0)
    if up is None:
        st.sidebar.info("Upload a MAF to build a cohort; showing the selected default cohort for now.")
        cohort = default_cohort(cohort_path)
    else:
        try:
            cohort = cohort_from_upload(up.getvalue(), per_class, int(seed))
        except Exception as exc:  # noqa: BLE001
            st.sidebar.error(f"Could not read file: {exc}")
            cohort = default_cohort(cohort_path)
else:
    cohort = default_cohort(cohort_path)

st.sidebar.markdown('<div class="mt-side-label">Simulation</div>', unsafe_allow_html=True)
ligand = st.sidebar.toggle("Growth-factor ligand present (GF = ON)", value=True)
st.sidebar.caption("The cohort, NF1 scenario and GF controls apply to the TCGA Boolean tabs. The ML tab uses a separately selected cancer cell line.")
full_format = "EGFR_Status" in cohort.columns   # three-state columns present (pipeline output)

# ---------------------------------------------------------------- header
st.markdown(
    '<div class="mt-hero"><h1>MAPK-Twin</h1>'
    "<p>A mutation-informed Boolean model of EGFR-RAS-MAPK signalling. "
    "Outputs are hypothetical pathway dependencies, <b>not</b> clinical predictions or treatment advice.</p></div>",
    unsafe_allow_html=True,
)
if (cohort["source"] == "SYNTHETIC").any():
    page_notes.add(
        "Showing SYNTHETIC test profiles (no real TCGA cohort loaded). These are not real patients. "
        "See README for how to build the TCGA LUAD cohort.")

_chips = []
if full_format and not legacy_subset:
    _chips.append(f"NF1 scenario: <b>{scenario}</b>")
    if scenario.startswith("Sensitivity"):
        page_notes.add(
            "Sensitivity scenario: potential NF1 splice/start-loss variants are provisionally represented as NF1_loss=ON. "
            "This is an assumption for comparison, not evidence that those variants cause NF1 loss.")
if legacy_subset:
    page_notes.add(
        f"LEGACY MODE: {len(cohort)} patients = a REPRESENTATIVE SUBSET built from a mutation file only "
        "(samples without mutation records are absent; no UNKNOWN state). Do not read frequencies from it. "
        "Use the pipeline output for the full cohort.")
    _chips.append(f"Legacy subset: <b>{len(cohort)} patients</b>")
elif full_format:
    _chips.append(f"Cohort: <b>{len(cohort)} patients</b> (one tumour sample each)")
_chips.append(f"Growth factor: <b>{'ON' if ligand else 'OFF'}</b>")
st.markdown('<div class="mt-chips">' + "".join(f'<span class="mt-chip">{c}</span>' for c in _chips) + "</div>",
            unsafe_allow_html=True)

tab_sim, tab_heat, tab_sum, tab_model, tab_ml = st.tabs(
    ["Virtual patient", "Cohort outcomes", "Mutation summary", "Model & assumptions", "Drug response (ML)"])

# ---------------------------------------------------------------- tab 1
with tab_sim:
    ids = cohort["patient_id"].tolist()
    info = cohort.set_index("patient_id")
    pid = st.selectbox(
        "Select virtual patient",
        ids,
        format_func=lambda p: f"{p}  ·  {info.loc[p, 'genotype']}  ·  {info.loc[p, 'source']}",
    )
    muts = patients.parse_tags(info.loc[pid, "tags"])
    unk = patients.parse_tags(info.loc[pid, "unknown_tags"]) if "unknown_tags" in info.columns else frozenset()
    st.markdown(f"**Alterations driving the model (ON):** {tag_chips(muts)}")
    if full_format:
        row = info.loc[pid]
    else:
        row = None
    if unk:
        reasons = str(row.get("Feature_Unknown_Reasons", "")) if row is not None else ""
        if reasons:
            notes_sim.add(
                "Unresolved Boolean feature state(s): " + reasons +
                ". UNKNOWN is not treated as OFF; dependent simulation outputs may be INDETERMINATE.", ":material/help:")
        else:
            notes_sim.add(
                "UNKNOWN feature state(s) (coverage or functional effect unresolved; not assumed OFF): " +
                ", ".join(sorted(unk)) + ". Dependent outputs may be INDETERMINATE.", ":material/help:")
    if full_format:
        st.dataframe(pd.DataFrame([{
            "Gene": g, "Status": STATUS_ICON.get(row[f"{g}_Status"], row[f"{g}_Status"]),
            "Observed variants": row[f"{g}_Variants"] or "-", "Curated class": row[f"{g}_Classes"] or "-",
            "Boolean features": ", ".join(f"{f}={row[f]}" for f in model.MUTATION_TAGS if f in info.columns and f.split("_")[0] == g)}
            for g in GENES]), hide_index=True, width="stretch")
        if row["Unmapped_Variants"]:
            st.caption(f"Observed but NOT in the Boolean model (not confirmed drivers): {row['Unmapped_Variants']}")
        if row["NF1_Potential_LOF_Variants"]:
            st.caption(f"Potential NF1 splice/start-loss variants (effect unresolved): {row['NF1_Potential_LOF_Variants']}")
        if row["NF1_CNA_Status"] not in ("NOT_ASSESSED", ""):
            st.caption(f"NF1 copy number (separate evidence): {row['NF1_CNA_Status']}")
        st.caption(f"Data quality: {row['Data_Quality_Flag']}")
    if info.loc[pid, "notes"]:
        st.caption(f"Notes: {info.loc[pid, 'notes']}")

    chosen = st.multiselect(
        "Simulate an intervention (hypothetical node inhibition)",
        model.INHIBITOR_TAGS,
        default=["EGFRi"],
        format_func=lambda t: f"{t} — {model.INHIBITOR_LABELS[t]}",
    )

    def tri_state(inh):
        st_ = model.simulate_tri(muts, unk, inh, ligand)
        return {n: (None if v == "?" else v == "ON") for n, v in st_.items()}, model.prolif_tri(muts, unk, inh, ligand)

    before, p_before = tri_state(())
    after, p_after = tri_state(chosen)

    c1, c2 = st.columns(2)
    with c1, st.container(border=True, key="card-before"):
        st.markdown('<div class="mt-card-h">Before intervention</div>', unsafe_allow_html=True)
        st.plotly_chart(viz.network_figure(before, muts, (), None, unknown=unk), width="stretch")
        st.metric("Proliferation output (before)", p_before)
    with c2, st.container(border=True, key="card-after"):
        st.markdown('<div class="mt-card-h">After intervention</div>', unsafe_allow_html=True)
        st.plotly_chart(viz.network_figure(after, muts, chosen, None, unknown=unk), width="stretch")
        st.metric("Proliferation output (after)", p_after,
                  delta=None if p_before == p_after else f"{p_before} → {p_after}", delta_color="off")
    changed = [n for n in model.NODES if before[n] != after[n]]
    st.caption("Nodes that changed: " + (", ".join(changed) if changed else "none"))
    if unk:
        st.info("Explanation unavailable as a single sentence because the result depends on UNKNOWN features.")
    else:
        st.info(model.explain(muts, chosen, ligand))
    notes_sim.render()

# ---------------------------------------------------------------- tab 2
with tab_heat:
    st.markdown(
        "Same intervention, every patient in the loaded cohort. "
        "**ON** = proliferation signal persists (predicted resistant); **OFF** = suppressed; "
        "**INDETERMINATE** = depends on an UNKNOWN (unprofiled) feature."
    )
    cc1, cc2 = st.columns([3, 1])
    panel = cc1.multiselect(
        "Interventions", model.INHIBITOR_TAGS, default=sweep.DEFAULT_PANEL,
        format_func=lambda t: f"{t} — {model.INHIBITOR_LABELS[t]}",
    )
    pairs = cc2.checkbox("Include pairwise combinations", value=False)
    if not panel:
        st.info("Select at least one intervention.")
    else:
        outc = sweep.cohort_outcomes(cohort, panel, ligand=ligand, max_combo=2 if pairs else 1)
        st.caption(f"Computed for all {len(outc)} patients. Rows below are genotype CLASSES (each class's outcome applies to all its n patients).")
        cls = sweep.class_outcomes(cohort, outc)
        cols = [c for c in outc.columns if c != "baseline"]
        with st.container(border=True, key="card-heatmap"):
            st.markdown('<div class="mt-card-h">Proliferation outcome by genotype class</div>', unsafe_allow_html=True)
            st.plotly_chart(viz.heatmap_tri(cls, cols), width="stretch")
        summ = sweep.outcome_summary(outc)
        uni = [r.intervention for r in summ.itertuples()
               if r.intervention != "baseline" and r.INDETERMINATE == 0 and (outc.loc[outc["baseline"] == "ON", r.intervention] == "OFF").all()
               and (outc["baseline"] == "ON").any()]
        if uni:
            notes_heat.add(f"{', '.join(uni)} suppress every baseline-active patient here. In this linear model that is a structural "
                           "artefact (no feedback or bypass), not a clinical prediction.")
        st.subheader("Outcome counts over all patients")
        st.dataframe(summ, hide_index=True, width="stretch")
        st.download_button("Download per-patient outcomes as CSV", outc.to_csv().encode(), "cohort_outcomes.csv", "text/csv")
    notes_heat.render()

# ---------------------------------------------------------------- tab 3 (new)
with tab_sum:
    if not full_format:
        st.info("Mutation summaries need the pipeline output (three-state columns). Load data/tcga_luad_cohort.csv built by scripts/run_pipeline.sh.")
    else:
        from mapk_twin import profiles as prof_mod
        st.markdown("Frequencies use the **profiled** samples as denominator (UNKNOWN excluded); counts include every patient.")
        ms = prof_mod.mutation_summary(cohort)
        st.dataframe(ms.style.format({"mutated_fraction_of_profiled": "{:.1%}"}), hide_index=True, width="stretch")
        st.subheader("Boolean features")
        fs = prof_mod.feature_summary(cohort)
        st.dataframe(fs.style.format({"fraction_ON_of_determinate": "{:.1%}"}), hide_index=True, width="stretch")
        st.subheader("Genotype classes (all patients)")
        gc = prof_mod.genotype_classes(cohort)
        st.dataframe(gc, hide_index=True, width="stretch")
        st.caption(f"Total across classes: {int(gc['n_patients'].sum())} = {len(cohort)} patients.")

# ---------------------------------------------------------------- tab 4
with tab_model:
    st.subheader("Boolean rules (these are the rules that run)")
    rules = pd.DataFrame(
        [
            {"Node": n, "Rule": ("input" if n in model.INPUT_NODES else model.RULES[n]),
             "Why": model.RULE_JUSTIFICATION[n]}
            for n in model.NODES
        ]
    )
    st.dataframe(rules, hide_index=True, width="stretch")
    st.caption("Update scheme: synchronous, from all-OFF, run to steady state.")

    st.subheader("Mutation → model tag")
    st.markdown(
        "- **EGFR_act**: L858R, exon-19 deletions, G719X, L861Q, S768I (TKI-sensitising)\n"
        "- **EGFR_ex20ins**: exon-20 insertions/duplications (active, conventional-TKI-insensitive); A763_Y764ins-type is preserved but not mapped by default\n"
        "- **KRAS_G12C** / **KRAS_act**: G12C / other G12, G13, Q61, A146, K117N\n"
        "- **BRAF_V600E**: exact V600E only (other V600, G469, G466 ... preserved, not mapped)\n"
        "- **NF1_loss (primary)**: supported truncating variants only; potential splice/start-loss variants remain UNKNOWN unless a separate supported NF1 loss is present.\n"
        "- **NF1 sensitivity scenario**: potential NF1 splice/start-loss variants are provisionally treated as NF1_loss=ON for comparison only.\n"
        "- T790M and other resistance alleles, VUS and unmapped variants are kept in the annotation table and listed per patient; "
        "they are **not** treated as confirmed drivers. Rule evidence is PENDING external verification."
    )

    st.subheader("Self-check against known pathway behaviour")
    rows = []
    for name, m, i, expected, why in model.KNOWN_BIOLOGY:
        got = model.proliferating(m, i)
        rows.append({"Case": name, "Expected PROLIF": "ON" if expected else "OFF",
                     "Model": "ON" if got else "OFF", "Pass": "Pass" if got == expected else "Fail", "Rationale": why})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.subheader("Limitations")
    for item in model.LIMITATIONS:
        st.markdown(f"- {item}")

# ---------------------------------------------------------------- tab 5: cell-line ML drug response + lung subgroup comparison
with tab_ml:
    st.subheader("Cell-line drug-response estimates")
    st.markdown(
        "This is a **separate preclinical ML module** trained on Cell Model Passports "
        "mutation profiles and GDSC2 in-vitro drug-response measurements. It does not use "
        "the selected TCGA patient and does not receive Boolean pathway states as model inputs."
    )
    notes_ml.add(
        "These are cell-line LN_IC50 estimates, not TCGA patient predictions, clinical outcomes, "
        "or treatment recommendations. Lower LN_IC50 generally indicates greater measured "
        "in-vitro sensitivity in the GDSC2 assay.")

    ml_root = Path(__file__).parent / "ml_extension"
    ml_features_path = ml_root / "data" / "processed" / "cell_line_mutation_features.csv"
    ml_training_path = ml_root / "data" / "processed" / "mapk_training_table.csv"
    ml_manifest_path = ml_root / "model_manifest.json"
    ml_model_dir = ml_root / "models"
    histology_path = ml_root / "data" / "processed" / lung_comparison.HISTOLOGY_FILENAME

    required_ml_files = [ml_features_path, ml_training_path, ml_manifest_path] + [
        ml_model_dir / filename for filename in ml_response.DRUG_MODEL_FILES.values()
    ]
    missing_ml_files = [str(path.relative_to(Path(__file__).parent)) for path in required_ml_files if not path.exists()]
    if missing_ml_files:
        st.error("The ML component is incomplete. Missing files:")
        st.code("\n".join(missing_ml_files))
    else:
        try:
            ml_manifest = ml_response.read_model_manifest(ml_manifest_path)
            base_ml_features = _load_ml_features(
                str(ml_features_path), ml_features_path.stat().st_mtime,
                str(ml_manifest_path), ml_manifest_path.stat().st_mtime,
            )
            histology_metadata = lung_comparison.load_histology_metadata(
                base_ml_features, histology_path
            )
            ml_features = lung_comparison.add_histology_to_features(
                base_ml_features, histology_metadata
            )
            ml_availability = _load_ml_availability(
                str(ml_training_path), ml_training_path.stat().st_mtime,
            )
            ml_training_summary = ml_response.load_training_table_summary(ml_training_path)
            heldout_predictions = lung_comparison.load_heldout_predictions(ml_root / "results")
            heldout_joined, unmatched_test_ids = lung_comparison.join_heldout_to_metadata(
                heldout_predictions, ml_features
            )
            model_key = tuple(
                (p.name, p.stat().st_mtime, p.stat().st_size)
                for p in sorted(ml_model_dir.glob("*.joblib"))
            )
        except Exception as exc:  # Keep Boolean tabs usable when the ML runtime is not ready.
            st.error("The ML component could not be loaded.")
            st.code(str(exc))
            st.info(
                "The supplied ML bundles were serialized with scikit-learn "
                f"{ml_response.EXPECTED_SKLEARN_VERSION}. From this project folder, run "
                "`python -m pip install -r requirements.txt`, then restart Streamlit."
            )
        else:
            st.subheader("Lung cancer cell-line comparison")
            st.markdown(
                "Filter the Cell Model Passports models and compare the **original held-out test predictions** "
                "with their matched experimental GDSC2 LN_IC50 measurements. Joins use Sanger `model_id`, "
                "not cell-line names."
            )
            counts = lung_comparison.category_counts(ml_features)
            category_options = counts["category"].astype(str).tolist()
            default_category = lung_comparison.CATEGORY_NSCLC if lung_comparison.CATEGORY_NSCLC in category_options else lung_comparison.CATEGORY_ALL
            selected_category = st.selectbox(
                "Cancer-cell-line comparison group",
                options=category_options,
                index=category_options.index(default_category),
                key="ml_lung_comparison_category",
            )
            st.dataframe(counts.rename(columns={"category": "Category", "n_cell_lines": "Available cell lines"}),
                         hide_index=True, width="stretch")
            confirmed_luad_n = int(counts.loc[counts["category"].eq(lung_comparison.CATEGORY_LUAD), "n_cell_lines"].sum()) if lung_comparison.CATEGORY_LUAD in category_options else 0
            if confirmed_luad_n == 0:
                st.info(
                    "Confirmed LUAD is not offered as a selectable group because the current bundled metadata "
                    "does not yet contain an explicit source-verified adenocarcinoma histology label. The 91 broad "
                    "NSCLC models remain labelled NSCLC_HISTOLOGY_UNRESOLVED until Cell Model Passports sample "
                    "histology metadata are fetched."
                )
                st.code("python -m ml_extension.fetch_histology_metadata")
            if selected_category == lung_comparison.CATEGORY_NSCLC:
                st.caption("NSCLC-focused comparison. NSCLC is not assumed to mean LUAD; histology subtype may be unresolved.")
            elif selected_category == lung_comparison.CATEGORY_LUAD:
                st.caption("Only cell lines with an explicit Cell Model Passports adenocarcinoma histology label are included.")
            elif selected_category == lung_comparison.CATEGORY_LUNG:
                st.caption("Includes lung-tissue models across histologies, including small-cell, squamous, mesothelioma and unresolved categories where present.")
            else:
                st.caption("Pan-cancer cell-line comparison across the prepared mutation-profiled model table.")

            comparison_group = lung_comparison.filter_heldout_comparisons(heldout_joined, selected_category)
            subgroup_metrics = lung_comparison.summarize_heldout_by_drug(comparison_group)
            st.subheader("Held-out performance in the selected group")
            metric_display = subgroup_metrics.copy()
            for col in ["MAE", "RMSE", "R2", "Spearman_rho"]:
                metric_display[col] = metric_display[col].map(lambda x: round(x, 4) if pd.notna(x) else float("nan"))
            st.dataframe(metric_display.rename(columns={
                "n_heldout_cell_lines": "Held-out cell lines",
                "Spearman_rho": "Spearman correlation",
                "sample_size_flag": "Sample-size assessment",
            }), hide_index=True, width="stretch")
            for metric_row in subgroup_metrics.itertuples(index=False):
                if metric_row.n_heldout_cell_lines < 30:
                    notes_ml.add(
                        f"{metric_row.Drug}: only {metric_row.n_heldout_cell_lines} held-out cell lines in this subgroup. "
                        "Treat subgroup metrics as exploratory; they are not a LUAD-specific validation claim.")
            if comparison_group.empty:
                st.info("No matched held-out test predictions are available for this group.")
            else:
                common_axis = lung_comparison.scatter_axis_range(comparison_group)
                pcols = st.columns(2)
                for idx, drug in enumerate(ml_response.DRUG_MODEL_FILES):
                    figure = lung_comparison.make_observed_predicted_figure(
                        comparison_group, drug, axis_range=common_axis
                    )
                    target_col = pcols[idx % 2]
                    with target_col.container(border=True, key=f"card-ml-{drug}"):
                        st.plotly_chart(figure, width="stretch", key=f"lung_heldout_scatter_{drug}")
                heldout_table_columns = [
                    "drug_name", "cell_line_name", "model_id", "cancer_type", "tissue",
                    "histology_raw", "histology_class", "observed_ln_ic50",
                    "predicted_ln_ic50", "absolute_error",
                ]
                display_heldout = comparison_group[heldout_table_columns].rename(columns={
                    "drug_name": "Drug", "cell_line_name": "Cell line", "model_id": "Sanger model ID",
                    "cancer_type": "Cancer type", "tissue": "Tissue", "histology_raw": "Source histology",
                    "histology_class": "Histology classification", "observed_ln_ic50": "Observed LN_IC50",
                    "predicted_ln_ic50": "Predicted LN_IC50", "absolute_error": "Absolute error",
                }).sort_values(["Drug", "Cell line", "Sanger model ID"])
                st.subheader("Matched held-out cell-line observations")
                st.dataframe(display_heldout, hide_index=True, width="stretch")
                st.download_button(
                    "Download filtered held-out comparison CSV",
                    display_heldout.to_csv(index=False).encode("utf-8"),
                    f"heldout_{selected_category.lower().replace(' ', '_').replace('—', '-')}_comparison.csv",
                    "text/csv",
                )
            if unmatched_test_ids:
                st.caption(f"{len(unmatched_test_ids)} held-out model IDs were not present in the current feature table and were excluded from subgroup plots.")

            st.divider()
            st.subheader("Individual cell-line prediction")
            st.caption(
                "This prediction uses the final model bundle refit on all matched training rows. It is distinct from "
                "the held-out comparison above: a line present in that drug's fitted table receives an in-sample "
                "estimate; otherwise the estimate is an extrapolation."
            )
            filtered_models = lung_comparison.filter_cell_lines(ml_features, selected_category)
            if filtered_models.empty:
                st.info("No cell lines are available in this category.")
            else:
                ml_index = filtered_models.set_index("model_id", drop=False)
                all_ids = filtered_models["model_id"].astype(str).tolist()
                default_id = ml_response.default_lung_cell_line(filtered_models, ml_availability)
                selected_model_id = st.selectbox(
                    "Select a cancer cell line (Cell Model Passports)",
                    options=all_ids,
                    index=all_ids.index(default_id) if default_id in all_ids else 0,
                    format_func=lambda mid: ml_response.cell_line_display(ml_index.loc[mid]),
                    key=f"ml_cell_line_select_{selected_category}",
                )
                cell = ml_index.loc[selected_model_id]

                m1, m2, m3 = st.columns(3)
                m1.metric("Sanger model ID", str(cell["model_id"]))
                m2.metric("Cancer type", str(cell["cancer_type"]))
                m3.metric("Tissue", str(cell["tissue"]))
                st.caption(
                    f"Histology: {cell.get('histology_raw') or cell.get('histology_class', 'not reported')} · "
                    f"Source: {cell.get('histology_source', 'not available')} · "
                    f"Confidence: {cell.get('histology_confidence', 'not assessed')}"
                )

                gene_flags = [c for c in ml_manifest["numeric_columns"] if c.startswith("mut_")]
                variant_flags = [c for c in ml_manifest["numeric_columns"] if c.startswith("variant_")]
                mutated_genes = [c.removeprefix("mut_") for c in gene_flags if int(cell[c]) == 1]
                observed_variant_flags = [c.removeprefix("variant_") for c in variant_flags if int(cell[c]) == 1]
                c1, c2, c3 = st.columns(3)
                c1.metric("Panel genes with mutation flag", int(cell["n_panel_mutated_genes"]))
                c2.metric("Mutation genes flagged", len(mutated_genes))
                c3.metric("Specific variant flags", len(observed_variant_flags))
                st.markdown("**Mutation-profile features recorded for this cell line**")
                st.write(", ".join(mutated_genes) if mutated_genes else "No listed driver mutation flags in the 32-gene panel.")
                st.markdown("**Specific variant flags**")
                st.write(", ".join(observed_variant_flags) if observed_variant_flags else "No listed specific-variant flags.")

                if st.button("Predict drug response for this cell line", type="primary", key="run_ml_prediction"):
                    try:
                        ml_bundles = _load_ml_bundles(str(ml_model_dir), repr(model_key))
                        predictions = ml_response.predict_all_drugs(cell, ml_bundles)
                    except Exception as exc:  # noqa: BLE001
                        st.error(f"Could not generate ML predictions: {exc}")
                        st.info(
                            "The provided joblib bundles require scikit-learn "
                            f"{ml_response.EXPECTED_SKLEARN_VERSION}. Install the pinned requirements and restart Streamlit."
                        )
                    else:
                        st.subheader("Predicted GDSC2 LN_IC50")
                        st.caption("The estimates are continuous regression outputs; the app does not impose a sensitive/resistant cutoff.")
                        pred_cols = st.columns(3)
                        performance_rows = []
                        for col, drug in zip(pred_cols, ml_response.DRUG_MODEL_FILES):
                            bundle = ml_bundles[drug]
                            metrics = ml_manifest["drugs"][drug]["heldout_test"]
                            col.metric(drug, f"{predictions[drug]:.3f}", help="Predicted natural-log IC50; lower generally indicates greater in-vitro sensitivity.")
                            col.caption(f"Target: {ml_response.DRUG_DETAILS[drug]['target']}")
                            if selected_model_id in ml_availability[drug]:
                                col.warning("This cell line has a GDSC2 response row in the fitted model data. Its displayed output is in-sample, not an independent prediction.")
                            else:
                                col.info("No matched GDSC2 response row for this cell line/drug in the fitted table; this estimate is an extrapolation beyond that drug's observed training rows.")
                            performance_rows.append({
                                "Drug": drug,
                                "Target": ml_response.DRUG_DETAILS[drug]["target"],
                                "Predicted LN_IC50": round(predictions[drug], 4),
                                "Training cell lines": int(bundle["training_n"]),
                                "Held-out test MAE": round(metrics["mae"], 4),
                                "Held-out test R²": round(metrics["r2"], 4),
                                "Held-out Spearman": round(metrics["spearman_rho"], 4),
                            })
                        st.dataframe(pd.DataFrame(performance_rows), hide_index=True, width="stretch")

                st.subheader("How these drugs relate to the Boolean pathway")
                relation_rows = []
                for drug in ml_response.DRUG_MODEL_FILES:
                    detail = ml_response.DRUG_DETAILS[drug]
                    relation_rows.append({
                        "ML drug": drug,
                        "Drug target": detail["target"],
                        "Boolean-model relationship": detail["boolean_proxy"],
                    })
                st.dataframe(pd.DataFrame(relation_rows), hide_index=True, width="stretch")
                st.caption(
                    "The ML models and Boolean model run independently. The ML model receives the selected cell line's "
                    "47 mutation/context features; it does not receive the Boolean simulation output. Dabrafenib is BRAF-focused, "
                    "whereas the current Boolean model only has a generic RAF inhibitor abstraction."
                )

                with st.expander("Inspect all 47 model input features"):
                    feature_values = pd.DataFrame({
                        "Feature": ml_manifest["feature_columns"],
                        "Value": [cell[c] for c in ml_manifest["feature_columns"]],
                        "Type": ["categorical" if c in ml_manifest["categorical_columns"] else "numeric" for c in ml_manifest["feature_columns"]],
                    })
                    st.dataframe(feature_values, hide_index=True, width="stretch")

            with st.expander("Held-out model evaluation and limitations"):
                eval_rows = []
                for drug in ml_response.DRUG_MODEL_FILES:
                    metrics = ml_manifest["drugs"][drug]["heldout_test"]
                    eval_rows.append({
                        "Drug": drug,
                        "Model": ml_manifest["drugs"][drug]["model_type"],
                        "Training n": ml_manifest["drugs"][drug]["training_n"],
                        "Test MAE": metrics["mae"],
                        "Test RMSE": metrics["rmse"],
                        "Test R²": metrics["r2"],
                        "Test Spearman": metrics["spearman_rho"],
                        "Baseline test MAE": metrics["baseline_test_mae"],
                    })
                st.dataframe(pd.DataFrame(eval_rows), hide_index=True, width="stretch")
                st.markdown(
                    "- The ML training data are pan-cancer cell-line observations from Cell Model Passports and GDSC2, not TCGA patients.\n"
                    "- The final saved pipelines were refit on all matched rows after held-out evaluation. For cell lines whose response rows are present in that fitted dataset, displayed values are in-sample fitted outputs.\n"
                    "- The saved test predictions are the original held-out predictions; the handoff found that the split was effectively cell-line-level, not an independent patient/parent-level holdout.\n"
                    "- NSCLC is not synonymous with LUAD. Confirmed LUAD appears only after an explicit upstream histology/detail annotation is available.\n"
                    "- Lung-subgroup test sets are small and their metrics are exploratory; negative R² values are shown rather than hidden.\n"
                    "- Feature importance is predictive association, not evidence of biological causation. GDSC2 results are in-vitro measurements, not patient outcomes."
                )

    notes_ml.render()

# ---------------------------------------------------------------- page-level notes (bottom of page)
page_notes.render("Cohort notes")
