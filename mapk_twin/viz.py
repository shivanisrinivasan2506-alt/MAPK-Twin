"""Plotly figures: the pathway diagram and the patient x intervention heatmap."""
from __future__ import annotations

import plotly.graph_objects as go

from . import model

ON_COLOR = "#F2A878"      # proliferation / node ON
OFF_COLOR = "#E4EAED"     # node OFF (network)
OFF_HEAT = "#8CCFC6"      # suppressed (heatmap)
MUT_COLOR = "#8A3FB0"
INH_COLOR = "#1488D8"
TEXT = "#262150"
MUTED = "#5E5A86"
GRID = "#EAE6F8"
FONT = "IBM Plex Sans, Helvetica, Arial, sans-serif"

MODE = "light"
ACCENT = "#5B4BC4"
OFF_LINE = "#AEBDC4"      # outline of OFF nodes
OFF_TEXT = "#12343F"      # label on OFF nodes
_LIGHT = dict(MODE="light", TEXT="#262150", MUTED="#5E5A86", GRID="#EAE6F8", CARD="#FFFFFF", OFF_COLOR="#ECE9F8",
              ACCENT="#5B4BC4", OFF_LINE="#B7AEE0", OFF_TEXT="#262150")
_DARK = dict(MODE="dark", TEXT="#F2F1FA", MUTED="#C3C6E4", GRID="#34375A", CARD="#1F2136", OFF_COLOR="#2F3354",
             ACCENT="#A99BFF", OFF_LINE="#9AA0D0", OFF_TEXT="#F2F1FA")
CARD = "#FFFFFF"


def set_theme(mode: str) -> None:
    """Switch figure chrome between light and dark (data colours stay the same)."""
    g = globals()
    g.update(_DARK if mode == "dark" else _LIGHT)


POS = {n: (i, 0.0) for i, n in enumerate(model.NODES)}


def style_figure(fig, height=None):
    """Shared look: transparent canvas inside a white card, Plex type, light grid, tidy hover."""
    fig.update_layout(
        font=dict(family=FONT, size=12, color=TEXT),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        hoverlabel=dict(bgcolor=CARD, bordercolor=GRID, font=dict(family=FONT, size=12, color=TEXT)),
        title=dict(font=dict(family="IBM Plex Serif, Georgia, serif", size=15, color=TEXT), x=0.01, xanchor="left"),
        legend=dict(font=dict(size=11, color=MUTED)),
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=GRID, tickfont=dict(color=MUTED), title_font=dict(color=MUTED, size=12))
    fig.update_yaxes(gridcolor=GRID, linecolor=GRID, tickfont=dict(color=MUTED), title_font=dict(color=MUTED, size=12))
    if height:
        fig.update_layout(height=height)
    return fig


UNK_COLOR = "#F4DC8E"


def network_figure(state: dict, mutations=(), inhibitors=(), title: str | None = None, height: int = 340, unknown=()):
    """Pathway diagram: node colour + ON/OFF text, mutation badges above, inhibitors below.

    ``state`` values: True (ON), False (OFF) or None (unknown: outcome depends on an UNKNOWN feature)."""
    fig = go.Figure()

    for src, dst in model.EDGES:
        x0, x1 = POS[src][0], POS[dst][0]
        fig.add_annotation(
            x=x1 - 0.36, y=0, ax=x0 + 0.36, ay=0,
            xref="x", yref="y", axref="x", ayref="y",
            showarrow=True, arrowhead=3, arrowsize=1.1, arrowwidth=2, arrowcolor="#A39CCF",
        )

    xs = [POS[n][0] for n in model.NODES]
    fig.add_trace(
        go.Scatter(
            x=xs, y=[0] * len(xs), mode="markers+text",
            marker=dict(size=62, color=[UNK_COLOR if state[n] is None else ON_COLOR if state[n] else OFF_COLOR for n in model.NODES],
                        line=dict(width=3, color=["#D8BC5A" if state[n] is None else "#D98A55" if state[n] else OFF_LINE for n in model.NODES])),
            text=model.NODES,
            textfont=dict(size=12, family=FONT, color=["#12343F" if (state[n] is None or state[n]) else OFF_TEXT for n in model.NODES]),
            textposition="middle center",
            hoverinfo="skip", showlegend=False,
        )
    )
    for n in model.NODES:
        fig.add_annotation(x=POS[n][0], y=-0.5, text=("<b>?</b>" if state[n] is None else "<b>ON</b>" if state[n] else "OFF"),
                           showarrow=False, font=dict(size=13, color=TEXT))

    for stack, tags, targets, labels, color, sign, y0, dy in (
        ("m", mutations, model.MUTATION_TARGET, model.MUTATION_SHORT, MUT_COLOR, "▲", 0.6, 0.28),
        ("i", inhibitors, model.INHIBITOR_TARGET, {t: t for t in model.INHIBITOR_TAGS}, INH_COLOR, "⊣", -0.9, -0.28),
    ):
        count: dict[str, int] = {}
        for t in sorted(tags):
            node = targets[t]
            k = count.get(node, 0)
            count[node] = k + 1
            fig.add_annotation(x=POS[node][0], y=y0 + dy * k, text=f"{sign} {labels[t]}", showarrow=False,
                               font=dict(size=11, color=color))

    cnt: dict[str, int] = {}
    for t in sorted(unknown):  # unknown (unassessed) features: grey "?" badge, not a mutation
        node = model.MUTATION_TARGET[t]
        k = cnt.get(node, 0)
        cnt[node] = k + 1
        nm = sum(1 for x in mutations if model.MUTATION_TARGET[x] == node)
        fig.add_annotation(x=POS[node][0], y=0.6 + 0.28 * (nm + k), text=f"? {model.MUTATION_SHORT[t]}", showarrow=False, font=dict(size=11, color=MUTED))
    fig.update_xaxes(visible=False, range=[-0.6, len(model.NODES) - 0.4])
    fig.update_yaxes(visible=False, range=[-1.6, 1.9])
    fig.update_layout(
        title=title, height=height, margin=dict(l=5, r=5, t=40 if title else 5, b=5),
    )
    return style_figure(fig)


def heatmap_figure(sweep_df, cohort, columns=None, title: str | None = None):
    """Rows = virtual patients, columns = interventions, cell = PROLIF still ON?"""
    cols = columns or [c for c in sweep_df.columns if c != "baseline"]
    geno = cohort.set_index("patient_id")["genotype"].reindex(sweep_df.index)
    order = sorted(sweep_df.index, key=lambda p: (str(geno[p]), p))
    data = sweep_df.loc[order, cols]
    z = data.astype(int).values.tolist()
    text = [["ON" if v else "OFF" for v in row] for row in data.values]
    ylabels = [f"{p} · {geno[p]}" for p in order]
    xlabels = [c.replace("+", " + ") for c in cols]

    fig = go.Figure(
        go.Heatmap(
            z=z, x=xlabels, y=ylabels, text=text, texttemplate="%{text}",
            colorscale=[[0, OFF_HEAT], [0.5, OFF_HEAT], [0.5, ON_COLOR], [1, ON_COLOR]],
            textfont=dict(size=12, color="#12343F"),
            zmin=0, zmax=1, showscale=False, xgap=2, ygap=2,
            hovertemplate="%{y}<br>%{x}<br>PROLIF %{text}<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(side="top")
    fig.update_layout(
        title=title, height=max(260, 34 * len(order) + 120),
        margin=dict(l=10, r=10, t=90 if title else 70, b=10),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False)
    return style_figure(fig)


def heatmap_tri(class_df, cols, title: str | None = None):
    """Rows = genotype classes (with patient counts), cells = ON / OFF / INDETERMINATE for ALL patients."""
    code = {"OFF": 0, "INDETERMINATE": 1, "ON": 2}
    z = [[code[class_df.loc[g, c]] for c in cols] for g in class_df.index]
    text = [[class_df.loc[g, c] for c in cols] for g in class_df.index]
    ylabels = [f"{g}  (n={int(class_df.loc[g, 'n_patients'])})" for g in class_df.index]
    fig = go.Figure(go.Heatmap(
        z=z, x=[c.replace("+", " + ") for c in cols], y=ylabels, text=text, texttemplate="%{text}",
        colorscale=[[0, OFF_HEAT], [0.33, OFF_HEAT], [0.34, UNK_COLOR], [0.66, UNK_COLOR], [0.67, ON_COLOR], [1, ON_COLOR]],
        textfont=dict(size=12, color="#12343F"),
        zmin=0, zmax=2, showscale=False, xgap=2, ygap=2,
        hovertemplate="%{y}<br>%{x}<br>PROLIF %{text}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(side="top")
    fig.update_layout(title=title, height=max(260, 34 * len(z) + 120), margin=dict(l=10, r=10, t=90 if title else 70, b=10))
    fig.update_xaxes(showgrid=False, tickangle=0)
    fig.update_yaxes(showgrid=False)
    return style_figure(fig)


# ------------------------------------------------------------------ ML figures
def scatter_figure(df, drug: str, axis_range, color_by_error: bool = False):
    """Held-out observed vs predicted LN_IC50 for one drug (hover shows cell line, model ID and error)."""
    import numpy as np

    sub = df[df["drug_name"].eq(drug)]
    lo, hi = float(axis_range[0]), float(axis_range[1])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", hoverinfo="skip", showlegend=False,
                             line=dict(dash="dash", color=MUTED, width=1.5)))
    if not sub.empty:
        err = sub["absolute_error"].astype(float).to_numpy()
        marker = dict(size=11, opacity=0.92, line=dict(width=1.5, color=CARD))
        if color_by_error:
            marker.update(color=err, colorscale=[[0, "#5CD0E0"], [0.5, "#F4DC8E"], [1, "#E0743F"]], cmin=0,
                          cmax=max(float(np.nanmax(err)), 1e-6), showscale=True,
                          colorbar=dict(title=dict(text="Abs. error", font=dict(color=MUTED, size=11)), thickness=10,
                                        len=0.7, tickfont=dict(color=MUTED, size=10)))
        else:
            marker.update(color=ACCENT)
        fig.add_trace(go.Scatter(
            x=sub["observed_ln_ic50"], y=sub["predicted_ln_ic50"], mode="markers", marker=marker, showlegend=False,
            customdata=np.column_stack([sub["cell_line_name"].astype(str), sub["model_id"].astype(str), err.round(3)]),
            hovertemplate=("<b>%{customdata[0]}</b><br>Model ID %{customdata[1]}<br>Observed %{x:.3f}"
                           "<br>Predicted %{y:.3f}<br>Abs. error %{customdata[2]}<extra></extra>")))
    fig.update_layout(title=dict(text=f"{drug}"), height=400, margin=dict(l=10, r=10, t=50, b=10),
                      xaxis=dict(title="Observed LN_IC50", range=[lo, hi], zeroline=False),
                      yaxis=dict(title="Predicted LN_IC50", range=[lo, hi], zeroline=False, scaleanchor="x", scaleratio=1))
    return style_figure(fig)


METRIC_NOTE = {"MAE": "lower is better", "RMSE": "lower is better", "R2": "higher is better (negative = worse than the mean)",
               "Spearman_rho": "higher is better"}


def metric_bar_figure(metrics_df, metric: str):
    """One bar per drug for the chosen held-out metric; bar hover shows the sample size."""
    vals = metrics_df[metric].astype(float)
    colors = ["#E0743F" if (metric in ("R2", "Spearman_rho") and (v < 0)) else ACCENT for v in vals]
    fig = go.Figure(go.Bar(
        x=metrics_df["Drug"], y=vals, marker=dict(color=colors, line=dict(width=0)), width=0.5,
        text=[f"{v:.3f}" if v == v else "n/a" for v in vals], textposition="outside", textfont=dict(color=TEXT, size=12),
        customdata=metrics_df["n_heldout_cell_lines"],
        hovertemplate="<b>%{x}</b><br>" + metric + " %{y:.3f}<br>%{customdata} held-out cell lines<extra></extra>"))
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10), bargap=0.3,
                      yaxis=dict(title=f"{metric} ({METRIC_NOTE.get(metric, '')})", zeroline=True, zerolinecolor=MUTED))
    fig.update_xaxes(showgrid=False)
    return style_figure(fig)


def prediction_context_figure(predictions: dict, observed: dict):
    """Predicted LN_IC50 (diamond) against the spread of held-out observed values for each drug."""
    import numpy as np

    drugs = list(predictions)
    fig = go.Figure()
    for d in drugs:
        obs = np.asarray(observed.get(d, []), dtype=float)
        if obs.size:
            fig.add_trace(go.Box(x=obs, y=[d] * obs.size, orientation="h", name=d, showlegend=False, boxpoints=False,
                                 line=dict(color=MUTED, width=1.5), fillcolor="rgba(150,160,210,.18)",
                                 hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=[predictions[d] for d in drugs], y=drugs, mode="markers", name="Predicted", showlegend=False,
        marker=dict(symbol="diamond", size=17, color="#E0743F", line=dict(width=2, color=CARD)),
        hovertemplate="<b>%{y}</b><br>Predicted LN_IC50 %{x:.3f}<extra></extra>"))
    fig.update_layout(height=140 + 80 * len(drugs), margin=dict(l=10, r=10, t=20, b=10),
                      xaxis=dict(title="LN_IC50 (lower = more sensitive in vitro)", zeroline=False))
    fig.update_yaxes(showgrid=False)
    return style_figure(fig)
