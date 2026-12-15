"""Plotly figures: the pathway diagram and the patient x intervention heatmap."""
from __future__ import annotations

import plotly.graph_objects as go

from . import model

ON_COLOR = "#F2A878"      # proliferation / node ON
OFF_COLOR = "#E4EAED"     # node OFF (network)
OFF_HEAT = "#8CCFC6"      # suppressed (heatmap)
MUT_COLOR = "#8A3FB0"
INH_COLOR = "#1488D8"
TEXT = "#12343F"
MUTED = "#6B7F86"
GRID = "#E6ECEE"
FONT = "IBM Plex Sans, Helvetica, Arial, sans-serif"

_LIGHT = dict(TEXT="#12343F", MUTED="#4F6670", GRID="#E6ECEE", CARD="#FFFFFF", OFF_COLOR="#E4EAED")
_DARK = dict(TEXT="#EEF1FA", MUTED="#B3BAD6", GRID="#363866", CARD="#23244A", OFF_COLOR="#3B3E72")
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
        hoverlabel=dict(bgcolor="white", bordercolor=GRID, font=dict(family=FONT, size=12, color=TEXT)),
        title=dict(font=dict(family="IBM Plex Serif, Georgia, serif", size=15, color=TEXT), x=0.01, xanchor="left"),
        legend=dict(font=dict(size=11, color=MUTED)),
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=GRID, tickfont=dict(color=MUTED), title_font=dict(color=MUTED, size=12))
    fig.update_yaxes(gridcolor=GRID, linecolor=GRID, tickfont=dict(color=MUTED), title_font=dict(color=MUTED, size=12))
    if height:
        fig.update_layout(height=height)
    return fig


UNK_COLOR = "#F4DC8E"


def network_figure(state: dict, mutations=(), inhibitors=(), title: str | None = None, height: int = 300, unknown=()):
    """Pathway diagram: node colour + ON/OFF text, mutation badges above, inhibitors below.

    ``state`` values: True (ON), False (OFF) or None (unknown: outcome depends on an UNKNOWN feature)."""
    fig = go.Figure()

    for src, dst in model.EDGES:
        x0, x1 = POS[src][0], POS[dst][0]
        fig.add_annotation(
            x=x1 - 0.36, y=0, ax=x0 + 0.36, ay=0,
            xref="x", yref="y", axref="x", ayref="y",
            showarrow=True, arrowhead=3, arrowsize=1.1, arrowwidth=2, arrowcolor="#9FB1B8",
        )

    xs = [POS[n][0] for n in model.NODES]
    fig.add_trace(
        go.Scatter(
            x=xs, y=[0] * len(xs), mode="markers+text",
            marker=dict(size=66, color=[UNK_COLOR if state[n] is None else ON_COLOR if state[n] else OFF_COLOR for n in model.NODES],
                        line=dict(width=3, color=CARD)),
            text=model.NODES, textfont=dict(size=11, color="#12343F", family=FONT), textposition="middle center",
            hoverinfo="skip", showlegend=False,
        )
    )
    for n in model.NODES:
        fig.add_annotation(x=POS[n][0], y=-0.5, text=("<b>?</b>" if state[n] is None else "<b>ON</b>" if state[n] else "OFF"),
                           showarrow=False, font=dict(size=12, color=TEXT if state[n] else MUTED))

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
