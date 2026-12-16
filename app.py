"""MAPK-Twin: Virtual Cancer Patient Simulator (Streamlit).

Run:  streamlit run app.py
"""
from __future__ import annotations

import html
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

PAGES = ["Virtual patient", "Cohort outcomes", "Mutation summary", "Model & assumptions", "Drug response (ML)"]
PAGE_BLURB = {
    "Virtual patient": "Switch inhibitors and alterations on or off and watch the pathway respond.",
    "Cohort outcomes": "Apply the same interventions to every patient in the cohort.",
    "Mutation summary": "How often each gene, feature and genotype class occurs.",
    "Model & assumptions": "The rules the simulation runs, and what it cannot tell you.",
    "Drug response (ML)": "Separate cell-line model: compare predictions with lab measurements.",
}
# Widget state is dropped when its page is not shown; re-assigning keeps each page's choices while you navigate.
for _k, _v in {"nav": PAGES[0], "gf_on": True, "inh_EGFRi": True, "sim_view": "After", "sum_view": "Mutations",
               "model_view": "Boolean rules", "ml_view": "Held-out comparison", "ml_metric": "Spearman_rho",
               "ml_color_err": False}.items():
    st.session_state.setdefault(_k, _v)
for _k in list(st.session_state.keys()):
    if _k in ("nav", "gf_on", "pid", "sim_view", "sum_view", "model_view", "ml_view", "ml_metric", "ml_color_err",
              "show_geno", "show_explain", "show_counts", "show_obs", "sw_pairs", "ml_lung_comparison_category") \
            or _k.startswith(("inh_", "sw_", "ml_drug_", "mut_")):
        st.session_state[_k] = st.session_state[_k]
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
st.sidebar.markdown(
    '<div class="mt-brand">'
    '<svg width="38" height="38" viewBox="0 0 34 34" aria-hidden="true">'
    '<circle cx="6" cy="17" r="4" fill="#fff"/><circle cx="17" cy="8" r="4" fill="#fff" opacity=".85"/>'
    '<circle cx="28" cy="17" r="4" fill="#fff" opacity=".7"/><circle cx="17" cy="26" r="4" fill="#fff" opacity=".55"/>'
    '<path d="M9.4 14.6 13.6 10.8M20.4 10.8 24.6 14.6M24.6 19.4 20.4 23.2M13.6 23.2 9.4 19.4" stroke="#fff" '
    'stroke-width="1.6" stroke-linecap="round"/></svg>'
    '<div><b>MAPK-Twin</b><small>Virtual patient simulator</small></div></div>',
    unsafe_allow_html=True)
page = st.sidebar.radio("Navigate", PAGES, key="nav", label_visibility="collapsed")
ctrl_box = st.sidebar.container()          # page-specific controls are drawn here
st.sidebar.markdown('<div class="mt-side-label">Data &amp; scenario</div>', unsafe_allow_html=True)
side = st.sidebar.expander("Cohort, NF1 scenario", expanded=False)
mode = side.radio("Source", ["Default cohort", "Upload cBioPortal MAF (legacy, subset)"])
legacy_subset = mode.startswith("Upload")
scenario = "Conservative primary"
cohort_path = DATA_PATH
if not legacy_subset and SENSITIVITY_DATA_PATH.exists():
    scenario = side.radio(
        "NF1 interpretation scenario",
        ["Conservative primary", "Sensitivity: potential NF1 loss ON"],
        index=0,
        help=("Primary: potential-only NF1 splice/start-loss variants remain UNKNOWN. "
              "Sensitivity: provisionally treats those variants as NF1_loss=ON; this is not a pathogenicity claim."),
    )
    if scenario.startswith("Sensitivity"):
        cohort_path = SENSITIVITY_DATA_PATH
if legacy_subset:
    up = side.file_uploader("data_mutations.txt", type=["txt", "tsv", "maf"])
    per_class = side.slider("Patients per genotype class", 1, 15, 6)
    seed = side.number_input("Random seed", 0, 9999, 0)
    if up is None:
        side.info("Upload a MAF to build a cohort; showing the selected default cohort for now.")
        cohort = default_cohort(cohort_path)
    else:
        try:
            cohort = cohort_from_upload(up.getvalue(), per_class, int(seed))
        except Exception as exc:  # noqa: BLE001
            side.error(f"Could not read file: {exc}")
            cohort = default_cohort(cohort_path)
else:
    cohort = default_cohort(cohort_path)

ligand = st.sidebar.toggle(
    "Growth-factor ligand present", key="gf_on",
    help="GF = ON. Applies to the four Boolean pages; the ML page uses a separately selected cancer cell line.")
full_format = "EGFR_Status" in cohort.columns   # three-state columns present (pipeline output)

# ---------------------------------------------------------------- header
_hero, _help = st.columns([4, 1], vertical_alignment="top")
_hero.markdown(
    '<div class="mt-hero"><h1>MAPK-Twin</h1>'
    "<p>EGFR-RAS-MAPK signalling model. Hypothetical pathway dependencies, <b>not</b> clinical advice.</p></div>",
    unsafe_allow_html=True,
)
with _help.popover("How to use", icon=":material/help:", width="stretch"):
    st.markdown("#### How to use this dashboard")
    st.markdown(
        "**Navigate** with the menu at the top of the left sidebar. The sidebar also holds the patient / cell-line selectors "
        "and the growth-factor switch.\n\n"
        "**Virtual patient.** Pick a patient, then flip the **inhibitor** switches (EGFRi, MEKi ...) above the pathway, or open "
        "**what-if alterations** to change the genotype. Choose **Before, After or Together** (Before stacked above After); "
        "the strip under the diagram shows each node's ON/OFF change.\n\n"
        "**Cohort outcomes.** Switch interventions on or off above the heatmap to test them on every patient at once. "
        "Peach = proliferation persists, green = suppressed, yellow = depends on missing data.\n\n"
        "**Mutation summary / Model & assumptions.** Use the section buttons at the top of the page.\n\n"
        "**Drug response (ML).** Choose a cell-line group in the sidebar, then use the **Plot controls** above the graphs "
        "(drug switches, Colour by error). *Cell-line prediction* gives live estimates for one cell line; "
        "*Model evaluation* shows overall performance.\n\n"
        "**Tips:** hover the **?** icons for explanations. Warnings are collected under **Notes & caveats** at the bottom of each page. "
        "Light/dark mode: top-right **⋮ → Settings → Theme**."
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

st.markdown(
    f'<div class="mt-page-h">{page}<span>{PAGE_BLURB[page]}</span></div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- page 1
if page == "Virtual patient":
    ids = cohort["patient_id"].tolist()
    info = cohort.set_index("patient_id")
    _mut_tags = list(model.MUTATION_TAGS)

    with ctrl_box:
        st.markdown('<div class="mt-side-label">Patient</div>', unsafe_allow_html=True)
        pid = st.selectbox(
            "Virtual patient", ids, key="pid", label_visibility="collapsed",
            format_func=lambda p: f"{p}  ·  {info.loc[p, 'genotype']}  ·  {info.loc[p, 'source']}",
        )
    muts_patient = patients.parse_tags(info.loc[pid, "tags"])
    unk = patients.parse_tags(info.loc[pid, "unknown_tags"]) if "unknown_tags" in info.columns else frozenset()
    _mut_tags += [t for t in muts_patient if t not in _mut_tags]

    with st.container(border=True, key="card-controls"):
        st.markdown('<div class="mt-card-h">Interventions</div>', unsafe_allow_html=True)
        st.caption("Switch an inhibitor on to block that node. The pathway below updates instantly.")
        for col, t in zip(st.columns(len(model.INHIBITOR_TAGS)), model.INHIBITOR_TAGS):
            col.toggle(t, key=f"inh_{t}", help=model.INHIBITOR_LABELS[t])
        o1, o2, o3 = st.columns([2, 1, 1], gap="medium", vertical_alignment="top")
        with o1.expander("Edit patient alterations (what-if)"):
            st.caption("Switch alterations on or off to test a hypothetical genotype.")
            for t in _mut_tags:
                st.session_state.setdefault(f"mut_{pid}_{t}", t in muts_patient)
                st.toggle(model.MUTATION_SHORT.get(t, t), key=f"mut_{pid}_{t}", help=model.MUTATION_LABELS.get(t, t))
        show_geno = o2.toggle("Genotype details", key="show_geno",
                              help="Per-gene mutation status, observed variants and the Boolean features derived from them.")
        explain = o3.toggle("Explain the result", key="show_explain",
                            help="A plain-language sentence describing what the intervention does for this patient.")

    muts = frozenset(t for t in _mut_tags if st.session_state.get(f"mut_{pid}_{t}", t in muts_patient))
    chosen = [t for t in model.INHIBITOR_TAGS if st.session_state.get(f"inh_{t}", False)]
    edited = muts != frozenset(muts_patient)
    row = info.loc[pid] if full_format else None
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

    def tri_state(inh):
        st_ = model.simulate_tri(muts, unk, inh, ligand)
        return {n: (None if v == "?" else v == "ON") for n, v in st_.items()}, model.prolif_tri(muts, unk, inh, ligand)

    before, p_before = tri_state(())
    after, p_after = tri_state(chosen)
    changed = [n for n in model.NODES if before[n] != after[n]]

    _chips = [f"Patient <b>{html.escape(str(pid))}</b>", f"Genotype <b>{html.escape(str(info.loc[pid, 'genotype']))}</b>",
              f"Driving alterations <b>{html.escape(tag_chips(muts))}</b>"]
    if edited:
        _chips.append("<b>What-if genotype (edited)</b>")
    st.markdown('<div class="mt-chips">' + "".join(f'<span class="mt-chip">{c}</span>' for c in _chips) + "</div>",
                unsafe_allow_html=True)

    m1, m2, m3 = st.columns(3, gap="medium")
    m1.metric("Proliferation before", p_before)
    m2.metric("Proliferation after", p_after,
              delta=None if p_before == p_after else f"{p_before} → {p_after}", delta_color="off")
    m3.metric("Nodes changed", len(changed), help=", ".join(changed) if changed else "none")

    with st.container(border=True, key="card-stage"):
        st.markdown('<div class="mt-card-h">Signalling pathway</div>', unsafe_allow_html=True)
        view = st.segmented_control("Pathway view", ["Before", "After", "Together"], key="sim_view",
                                    label_visibility="collapsed") or "After"
        if view == "Together":
            for _lbl, _st, _inh in (("Before intervention", before, ()), ("After intervention", after, chosen)):
                st.markdown(f'<div class="mt-sub">{_lbl}</div>', unsafe_allow_html=True)
                st.plotly_chart(viz.network_figure(_st, muts, _inh, None, height=270, unknown=unk),
                                width="stretch", key=f"net_{_lbl}")
        else:
            is_after = view == "After"
            st.plotly_chart(
                viz.network_figure(after if is_after else before, muts, chosen if is_after else (), None, unknown=unk),
                width="stretch", key="net_single")
        st.markdown(
            f'<div class="mt-legend"><span><i style="background:{viz.ON_COLOR}"></i>ON</span>'
            f'<span><i style="background:{viz.OFF_COLOR};border:2px solid {viz.OFF_LINE}"></i>OFF</span>'
            f'<span><i style="background:{viz.UNK_COLOR}"></i>Unknown</span>'
            '<span style="color:#1488D8">⊣ inhibitor</span><span style="color:#8A3FB0">▲ alteration</span></div>',
            unsafe_allow_html=True)

    def _lab(v):
        return "?" if v is None else ("ON" if v else "OFF")
    st.markdown(
        '<div class="mt-strip">' + "".join(
            f'<div class="mt-node{" chg" if before[n] != after[n] else ""}"><span>{n}</span>'
            f'<b>{_lab(before[n])}<em> → </em>{_lab(after[n])}</b></div>' for n in model.NODES) + "</div>",
        unsafe_allow_html=True)

    if explain:
        if unk:
            st.info("Explanation unavailable as a single sentence because the result depends on UNKNOWN features.")
        else:
            st.info(model.explain(muts, chosen, ligand))

    if show_geno:
        with st.container(border=True, key="card-geno"):
            st.markdown('<div class="mt-card-h">Genotype details</div>', unsafe_allow_html=True)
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
    notes_sim.render()

# ---------------------------------------------------------------- page 2
if page == "Cohort outcomes":
    with st.container(border=True, key="card-sweep-controls"):
        st.markdown('<div class="mt-card-h">Interventions to test</div>', unsafe_allow_html=True)
        st.caption("Switch interventions on to test them across the whole cohort.")
        for col, t in zip(st.columns(len(model.INHIBITOR_TAGS)), model.INHIBITOR_TAGS):
            st.session_state.setdefault(f"sw_{t}", t in sweep.DEFAULT_PANEL)
            col.toggle(t, key=f"sw_{t}", help=model.INHIBITOR_LABELS[t])
        q1, q2 = st.columns(2, gap="medium")
        pairs = q1.toggle("Pairwise combinations", key="sw_pairs", help="Also test every two-drug pair from the selected interventions.")
        show_counts = q2.toggle("Counts table", key="show_counts", help="ON / OFF / INDETERMINATE counts across all patients, with CSV download.")
    panel = [t for t in model.INHIBITOR_TAGS if st.session_state.get(f"sw_{t}", False)]
    st.markdown(
        '<div class="mt-legend"><span><i style="background:#F2A878"></i>ON: proliferation persists (resistant)</span>'
        '<span><i style="background:#8CCFC6"></i>OFF: suppressed</span>'
        '<span><i style="background:#F4DC8E"></i>INDETERMINATE: depends on missing data</span></div>',
        unsafe_allow_html=True,
    )
    if not panel:
        st.info("Switch on at least one intervention in the left panel.")
    else:
        outc = sweep.cohort_outcomes(cohort, panel, ligand=ligand, max_combo=2 if pairs else 1)
        cls = sweep.class_outcomes(cohort, outc)
        cols = [c for c in outc.columns if c != "baseline"]
        with st.container(border=True, key="card-heatmap"):
            st.markdown('<div class="mt-card-h">Proliferation outcome by genotype class</div>', unsafe_allow_html=True)
            st.plotly_chart(viz.heatmap_tri(cls, cols), width="stretch")
            st.caption(f"Computed for all {len(outc)} patients. Each row is a genotype class; its outcome applies to all n patients in it.")
        summ = sweep.outcome_summary(outc)
        uni = [r.intervention for r in summ.itertuples()
               if r.intervention != "baseline" and r.INDETERMINATE == 0 and (outc.loc[outc["baseline"] == "ON", r.intervention] == "OFF").all()
               and (outc["baseline"] == "ON").any()]
        if uni:
            notes_heat.add(f"{', '.join(uni)} suppress every baseline-active patient here. In this linear model that is a structural "
                           "artefact (no feedback or bypass), not a clinical prediction.")
        if show_counts:
            with st.container(border=True, key="card-counts"):
                st.markdown('<div class="mt-card-h">Outcome counts over all patients</div>', unsafe_allow_html=True)
                st.dataframe(summ, hide_index=True, width="stretch")
                st.download_button("Download per-patient outcomes as CSV", outc.to_csv().encode(), "cohort_outcomes.csv", "text/csv")
    notes_heat.render()

# ---------------------------------------------------------------- tab 3 (new)
if page == "Mutation summary":
    if not full_format:
        st.info("Mutation summaries need the pipeline output (three-state columns). Load data/tcga_luad_cohort.csv built by scripts/run_pipeline.sh.")
    else:
        from mapk_twin import profiles as prof_mod
        st.markdown("Frequencies use the **profiled** samples as denominator (UNKNOWN excluded); counts include every patient.")
        sum_view = st.segmented_control("Section", ["Mutations", "Boolean features", "Genotype classes"],
                                        key="sum_view", label_visibility="collapsed") or "Mutations"
        if sum_view == "Mutations":
            ms = prof_mod.mutation_summary(cohort)
            st.dataframe(ms.style.format({"mutated_fraction_of_profiled": "{:.1%}"}), hide_index=True, width="stretch")
        elif sum_view == "Boolean features":
            fs = prof_mod.feature_summary(cohort)
            st.dataframe(fs.style.format({"fraction_ON_of_determinate": "{:.1%}"}), hide_index=True, width="stretch")
        else:
            gc = prof_mod.genotype_classes(cohort)
            st.dataframe(gc, hide_index=True, width="stretch")
            st.caption(f"Total across classes: {int(gc['n_patients'].sum())} = {len(cohort)} patients.")


# ---------------------------------------------------------------- tab 4
if page == "Model & assumptions":
    model_view = st.segmented_control("Section", ["Boolean rules", "Mutation mapping", "Self-check", "Limitations"],
                                     key="model_view", label_visibility="collapsed") or "Boolean rules"
    if model_view == "Boolean rules":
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

    elif model_view == "Mutation mapping":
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

    elif model_view == "Self-check":
        st.subheader("Self-check against known pathway behaviour")
        rows = []
        for name, m, i, expected, why in model.KNOWN_BIOLOGY:
            got = model.proliferating(m, i)
            rows.append({"Case": name, "Expected PROLIF": "ON" if expected else "OFF",
                         "Model": "ON" if got else "OFF", "Pass": "Pass" if got == expected else "Fail", "Rationale": why})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    else:
        st.subheader("Limitations")
        for item in model.LIMITATIONS:
            st.markdown(f"- {item}")


# ---------------------------------------------------------------- page 5: cell-line ML drug response
if page == "Drug response (ML)":
    st.caption("A separate preclinical ML module trained on Cell Model Passports mutation profiles and GDSC2 in-vitro "
               "drug responses. It does not use the selected TCGA patient or any Boolean pathway state.")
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
            counts = lung_comparison.category_counts(ml_features)
            category_options = counts["category"].astype(str).tolist()
            default_category = lung_comparison.CATEGORY_NSCLC if lung_comparison.CATEGORY_NSCLC in category_options else lung_comparison.CATEGORY_ALL
            st.session_state.setdefault("ml_lung_comparison_category", default_category)
            if st.session_state["ml_lung_comparison_category"] not in category_options:
                st.session_state["ml_lung_comparison_category"] = default_category
            for _d in ml_response.DRUG_MODEL_FILES:
                st.session_state.setdefault(f"ml_drug_{_d}", True)

            ml_view = st.segmented_control(
                "View", ["Held-out comparison", "Cell-line prediction", "Model evaluation"], key="ml_view",
                label_visibility="collapsed") or "Held-out comparison"

            with ctrl_box:
                st.markdown('<div class="mt-side-label">Cell-line group</div>', unsafe_allow_html=True)
                selected_category = st.selectbox("Comparison group", category_options, key="ml_lung_comparison_category",
                                                 label_visibility="collapsed")
                filtered_models = lung_comparison.filter_cell_lines(ml_features, selected_category)
                if ml_view == "Cell-line prediction":
                    st.markdown('<div class="mt-side-label">Cell line</div>', unsafe_allow_html=True)
                    if filtered_models.empty:
                        selected_model_id = None
                    else:
                        ml_index = filtered_models.set_index("model_id", drop=False)
                        all_ids = filtered_models["model_id"].astype(str).tolist()
                        default_id = ml_response.default_lung_cell_line(filtered_models, ml_availability)
                        selected_model_id = st.selectbox(
                            "Cancer cell line", all_ids,
                            index=all_ids.index(default_id) if default_id in all_ids else 0,
                            format_func=lambda mid: ml_response.cell_line_display(ml_index.loc[mid]),
                            key=f"ml_cell_line_select_{selected_category}", label_visibility="collapsed",
                        )

            comparison_group = lung_comparison.filter_heldout_comparisons(heldout_joined, selected_category)
            subgroup_metrics = lung_comparison.summarize_heldout_by_drug(comparison_group)

            # ------------------------------------------------------------ held-out comparison
            if ml_view == "Held-out comparison":
                _cap = {
                    lung_comparison.CATEGORY_NSCLC: "NSCLC-focused comparison. NSCLC is not assumed to mean LUAD; histology subtype may be unresolved.",
                    lung_comparison.CATEGORY_LUAD: "Only cell lines with an explicit Cell Model Passports adenocarcinoma histology label are included.",
                    lung_comparison.CATEGORY_LUNG: "Includes lung-tissue models across histologies, including small-cell, squamous, mesothelioma and unresolved categories where present.",
                }.get(selected_category, "Pan-cancer cell-line comparison across the prepared mutation-profiled model table.")
                st.caption(_cap)
                confirmed_luad_n = int(counts.loc[counts["category"].eq(lung_comparison.CATEGORY_LUAD), "n_cell_lines"].sum()) if lung_comparison.CATEGORY_LUAD in category_options else 0
                if confirmed_luad_n == 0:
                    with st.expander("Why is confirmed LUAD not selectable?"):
                        st.write(
                            "Confirmed LUAD is not offered because the bundled metadata does not yet contain an explicit "
                            "source-verified adenocarcinoma histology label. The 91 broad NSCLC models remain labelled "
                            "NSCLC_HISTOLOGY_UNRESOLVED until Cell Model Passports sample histology metadata are fetched.")
                        st.code("python -m ml_extension.fetch_histology_metadata")

                t1, t2, t3 = st.columns(3, gap="medium")
                t1.metric("Cell lines in group", len(filtered_models))
                t2.metric("Matched held-out rows", len(comparison_group))
                t3.metric("Drugs modelled", len(ml_response.DRUG_MODEL_FILES))

                with st.container(border=True, key="card-ml-controls"):
                    st.markdown('<div class="mt-card-h">Plot controls</div>', unsafe_allow_html=True)
                    _cols = st.columns(len(ml_response.DRUG_MODEL_FILES) + 2, gap="small")
                    for _c, _d in zip(_cols, ml_response.DRUG_MODEL_FILES):
                        _c.toggle(_d, key=f"ml_drug_{_d}", help=f"Show {_d} (target: {ml_response.DRUG_DETAILS[_d]['target']})")
                    color_err = _cols[-2].toggle("Colour by error", key="ml_color_err",
                                                 help="Shade each cell line by its absolute prediction error.")
                    show_obs = _cols[-1].toggle("Observations table", key="show_obs")

                with st.container(border=True, key="card-ml-metric"):
                    st.markdown('<div class="mt-card-h">Held-out performance by drug</div>', unsafe_allow_html=True)
                    metric_choice = st.segmented_control(
                        "Metric", ["Spearman_rho", "R2", "MAE", "RMSE"], key="ml_metric", label_visibility="collapsed",
                        format_func=lambda m: {"Spearman_rho": "Spearman", "R2": "R²"}.get(m, m)) or "Spearman_rho"
                    st.plotly_chart(viz.metric_bar_figure(subgroup_metrics, metric_choice), width="stretch")
                for metric_row in subgroup_metrics.itertuples(index=False):
                    if metric_row.n_heldout_cell_lines < 30:
                        notes_ml.add(
                            f"{metric_row.Drug}: only {metric_row.n_heldout_cell_lines} held-out cell lines in this subgroup. "
                            "Treat subgroup metrics as exploratory; they are not a LUAD-specific validation claim.")

                drugs_shown = [d for d in ml_response.DRUG_MODEL_FILES if st.session_state.get(f"ml_drug_{d}", True)]
                if comparison_group.empty:
                    st.info("No matched held-out test predictions are available for this group.")
                elif not drugs_shown:
                    st.info("Switch on at least one drug in the left panel to see its observed-vs-predicted plot.")
                else:
                    common_axis = lung_comparison.scatter_axis_range(comparison_group)
                    pcols = st.columns(2, gap="medium")
                    for idx, drug in enumerate(drugs_shown):
                        with pcols[idx % 2].container(border=True, key=f"card-ml-{drug}"):
                            st.markdown(f'<div class="mt-card-h">{drug} · observed vs predicted</div>', unsafe_allow_html=True)
                            st.plotly_chart(viz.scatter_figure(comparison_group, drug, common_axis, color_err),
                                            width="stretch", key=f"lung_heldout_scatter_{drug}")
                    if show_obs:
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
                        with st.container(border=True, key="card-ml-obs"):
                            st.markdown('<div class="mt-card-h">Matched held-out cell-line observations</div>', unsafe_allow_html=True)
                            st.dataframe(display_heldout, hide_index=True, width="stretch")
                            st.download_button(
                                "Download filtered held-out comparison CSV",
                                display_heldout.to_csv(index=False).encode("utf-8"),
                                f"heldout_{selected_category.lower().replace(' ', '_').replace('—', '-')}_comparison.csv",
                                "text/csv",
                            )
                if unmatched_test_ids:
                    st.caption(f"{len(unmatched_test_ids)} held-out model IDs were not present in the current feature table and were excluded from subgroup plots.")
                with st.expander("Cell lines available by category"):
                    st.dataframe(counts.rename(columns={"category": "Category", "n_cell_lines": "Available cell lines"}),
                                 hide_index=True, width="stretch")

            # ------------------------------------------------------------ individual prediction
            elif ml_view == "Cell-line prediction":
                st.caption(
                    "Uses the final model bundle refit on all matched training rows. A line present in a drug's fitted table gets an "
                    "in-sample estimate; otherwise the estimate is an extrapolation.")
                if filtered_models.empty or selected_model_id is None:
                    st.info("No cell lines are available in this category.")
                else:
                    cell = ml_index.loc[selected_model_id]
                    m1, m2, m3 = st.columns(3, gap="medium")
                    m1.metric("Sanger model ID", str(cell["model_id"]))
                    m2.metric("Cancer type", str(cell["cancer_type"]))
                    m3.metric("Tissue", str(cell["tissue"]))
                    st.caption(
                        f"Histology: {cell.get('histology_raw') or cell.get('histology_class', 'not reported')} · "
                        f"Source: {cell.get('histology_source', 'not available')} · "
                        f"Confidence: {cell.get('histology_confidence', 'not assessed')}")

                    gene_flags = [c for c in ml_manifest["numeric_columns"] if c.startswith("mut_")]
                    variant_flags = [c for c in ml_manifest["numeric_columns"] if c.startswith("variant_")]
                    mutated_genes = [c.removeprefix("mut_") for c in gene_flags if int(cell[c]) == 1]
                    observed_variant_flags = [c.removeprefix("variant_") for c in variant_flags if int(cell[c]) == 1]
                    with st.container(border=True, key="card-ml-profile"):
                        st.markdown('<div class="mt-card-h">Mutation profile</div>', unsafe_allow_html=True)
                        _g = "".join(f'<span class="mt-chip"><b>{html.escape(g)}</b></span>' for g in mutated_genes) or \
                            '<span class="mt-chip">No listed driver mutation flags in the 32-gene panel</span>'
                        _v = "".join(f'<span class="mt-chip">{html.escape(v)}</span>' for v in observed_variant_flags) or \
                            '<span class="mt-chip">No listed specific-variant flags</span>'
                        st.markdown("**Mutated genes** (" + str(len(mutated_genes)) + ")")
                        st.markdown(f'<div class="mt-chips">{_g}</div>', unsafe_allow_html=True)
                        st.markdown("**Specific variants** (" + str(len(observed_variant_flags)) + ")")
                        st.markdown(f'<div class="mt-chips">{_v}</div>', unsafe_allow_html=True)

                    try:
                        ml_bundles = _load_ml_bundles(str(ml_model_dir), repr(model_key))
                        predictions = ml_response.predict_all_drugs(cell, ml_bundles)
                    except Exception as exc:  # noqa: BLE001
                        st.error(f"Could not generate ML predictions: {exc}")
                        st.info(
                            "The provided joblib bundles require scikit-learn "
                            f"{ml_response.EXPECTED_SKLEARN_VERSION}. Install the pinned requirements and restart Streamlit.")
                    else:
                        pred_cols = st.columns(len(ml_response.DRUG_MODEL_FILES), gap="medium")
                        performance_rows = []
                        for col, drug in zip(pred_cols, ml_response.DRUG_MODEL_FILES):
                            bundle = ml_bundles[drug]
                            metrics = ml_manifest["drugs"][drug]["heldout_test"]
                            with col.container(border=True, key=f"card-ml-pred-{drug}"):
                                st.metric(drug, f"{predictions[drug]:.3f}",
                                          help="Predicted natural-log IC50; lower generally indicates greater in-vitro sensitivity.")
                                st.caption(f"Target: {ml_response.DRUG_DETAILS[drug]['target']}")
                                if selected_model_id in ml_availability[drug]:
                                    st.warning("In-sample: this line has a GDSC2 response row in the fitted data, so this is not an independent prediction.",
                                               icon=":material/warning:")
                                else:
                                    st.info("Extrapolation: no matched GDSC2 response row for this line and drug in the fitted table.",
                                            icon=":material/info:")
                            performance_rows.append({
                                "Drug": drug,
                                "Target": ml_response.DRUG_DETAILS[drug]["target"],
                                "Predicted LN_IC50": round(predictions[drug], 4),
                                "Training cell lines": int(bundle["training_n"]),
                                "Held-out test MAE": round(metrics["mae"], 4),
                                "Held-out test R²": round(metrics["r2"], 4),
                                "Held-out Spearman": round(metrics["spearman_rho"], 4),
                            })
                        observed = {d: comparison_group.loc[comparison_group["drug_name"].eq(d), "observed_ln_ic50"].dropna().astype(float).to_numpy()
                                    for d in predictions}
                        with st.container(border=True, key="card-ml-context"):
                            st.markdown('<div class="mt-card-h">Where this prediction sits among held-out measurements</div>', unsafe_allow_html=True)
                            st.plotly_chart(viz.prediction_context_figure(predictions, observed), width="stretch")
                            st.caption("Boxes show the spread of observed LN_IC50 in the selected group; the diamond is this cell line's predicted value. "
                                       "The app does not impose a sensitive/resistant cutoff.")
                        with st.expander("Prediction details and held-out performance"):
                            st.dataframe(pd.DataFrame(performance_rows), hide_index=True, width="stretch")

                    with st.expander("How these drugs relate to the Boolean pathway"):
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
                            "whereas the current Boolean model only has a generic RAF inhibitor abstraction.")
                    with st.expander("Inspect all 47 model input features"):
                        feature_values = pd.DataFrame({
                            "Feature": ml_manifest["feature_columns"],
                            "Value": [str(cell[c]) for c in ml_manifest["feature_columns"]],
                            "Type": ["categorical" if c in ml_manifest["categorical_columns"] else "numeric" for c in ml_manifest["feature_columns"]],
                        })
                        st.dataframe(feature_values, hide_index=True, width="stretch")

            # ------------------------------------------------------------ evaluation
            else:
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
                with st.container(border=True, key="card-ml-eval"):
                    st.markdown('<div class="mt-card-h">Held-out model evaluation (all cancer types)</div>', unsafe_allow_html=True)
                    st.dataframe(pd.DataFrame(eval_rows), hide_index=True, width="stretch")
                with st.container(border=True, key="card-ml-limits"):
                    st.markdown('<div class="mt-card-h">Limitations</div>', unsafe_allow_html=True)
                    st.markdown(
                        "- The ML training data are pan-cancer cell-line observations from Cell Model Passports and GDSC2, not TCGA patients.\n"
                        "- The final saved pipelines were refit on all matched rows after held-out evaluation. For cell lines whose response rows are present in that fitted dataset, displayed values are in-sample fitted outputs.\n"
                        "- The saved test predictions are the original held-out predictions; the handoff found that the split was effectively cell-line-level, not an independent patient/parent-level holdout.\n"
                        "- NSCLC is not synonymous with LUAD. Confirmed LUAD appears only after an explicit upstream histology/detail annotation is available.\n"
                        "- Lung-subgroup test sets are small and their metrics are exploratory; negative R² values are shown rather than hidden.\n"
                        "- Feature importance is predictive association, not evidence of biological causation. GDSC2 results are in-vitro measurements, not patient outcomes.")

    notes_ml.render()

# ---------------------------------------------------------------- page-level notes (bottom of page)
page_notes.render("Cohort notes")
