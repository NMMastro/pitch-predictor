"""Figures for one at-bat or one pitch, from rows of the predictions file.

They take prediction rows rather than the Inputs, so the viewer can draw its
example and the demo can draw whichever pitch the user picks.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.colors import sample_colorscale

from features.schema import PITCH_CLASSES, ZONE_CLASSES
from models.tabular.predict import PREFIXES
from visualization.data import PITCH_NAMES
from visualization.style import BLUES, INK, INK_2, SURFACE, text_on

FILL = [[0, SURFACE], *[[(i + 1) / len(BLUES), c] for i, c in enumerate(BLUES)]]   # 0 = blank
MIN_SHOWN = 0.02       # pitch types under this probability on every pitch are left out
MIN_LABELLED = 0.10    # probabilities under this get no printed value


def at_bat_figure(pitches: pd.DataFrame) -> go.Figure:
    """One row per pitch of an at-bat: the model's pitch-type probabilities, the thrown one outlined."""
    thrown = pitches["pitch_class"].astype(str).to_list()
    proba = pitches[[f"{PREFIXES['pitch_type']}{c}" for c in PITCH_CLASSES]].set_axis(PITCH_CLASSES, axis=1)
    classes = [c for c in PITCH_CLASSES if proba[c].max() >= MIN_SHOWN or c in thrown]
    z = proba[classes].to_numpy()
    rows = [f"{p.pitch_number}.  {p.balls}-{p.strikes}" for p in pitches.itertuples()]
    x = list(range(len(classes)))

    fig = go.Figure(go.Heatmap(
        z=z, x=x, y=rows, zmin=0, zmax=1, colorscale=FILL, xgap=2, ygap=2, showscale=False,
        customdata=[[PITCH_NAMES[c] for c in classes]] * len(rows),
        hovertemplate="<b>Pitch %{y}</b><br>%{customdata}: %{z:.0%}<extra></extra>",
    ))
    for i, (row, actual) in enumerate(zip(rows, thrown)):
        for j, c in enumerate(classes):
            if z[i, j] >= MIN_LABELLED:
                fig.add_annotation(x=j, y=row, text=f"{z[i, j]:.0%}", showarrow=False,
                                   font=dict(size=12, color=text_on(z[i, j])))
        j = classes.index(actual)
        fig.add_shape(type="rect", x0=j - 0.5, x1=j + 0.5, y0=i - 0.5, y1=i + 0.5,
                      line=dict(color=INK, width=2.5))
        called = classes[z[i].argmax()] == actual
        result = str(pitches["description"].iloc[i]).replace("_", " ")
        fig.add_annotation(x=1.02, xref="paper", y=row, xanchor="left", showarrow=False,
                           text=f"{'✓' if called else '✗'}  {PITCH_NAMES[actual]}, {result}",
                           font=dict(size=12, color=INK if called else INK_2))
    fig.update_layout(
        height=80 + 40 * len(rows), margin=dict(r=200),
        xaxis=dict(side="top", tickvals=x, ticktext=[PITCH_NAMES[c] for c in classes], showgrid=False,
                   range=[-0.5, len(classes) - 0.5]),
        yaxis=dict(autorange="reversed", showgrid=False, title="Pitch, count"),
    )
    return fig


# --- zones --------------------------------------------------------------------
# Drawn from the catcher's view, as Statcast numbers them: 1-9 the strike zone
# in a 3x3 grid (1 top left), 11-14 the L-shaped corners around it.

INNER = {z: (c, 2 - r) for z in range(1, 10) for r, c in [divmod(z - 1, 3)]}   # zone -> (left, bottom)
OUTER = {
    11: [(-1, 1.5), (-1, 4), (1.5, 4), (1.5, 3), (0, 3), (0, 1.5)],
    12: [(1.5, 4), (4, 4), (4, 1.5), (3, 1.5), (3, 3), (1.5, 3)],
    13: [(-1, 1.5), (0, 1.5), (0, 0), (1.5, 0), (1.5, -1), (-1, -1)],
    14: [(1.5, 0), (3, 0), (3, 1.5), (4, 1.5), (4, -1), (1.5, -1)],
}
OUTER_LABEL = {11: (-0.5, 3.5), 12: (3.5, 3.5), 13: (-0.5, -0.5), 14: (3.5, -0.5)}
ZONE_SCALE_MAX = 0.3   # zone probabilities rarely pass this; the scale is fixed so pitches compare


HANDS = {"L": "left", "R": "right"}


def zone_outline(zone: int) -> list[tuple[float, float]]:
    if zone in OUTER:
        return OUTER[zone]
    x, y = INNER[zone]
    return [(x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1)]


def zone_centre(zone: int) -> tuple[float, float]:
    if zone in OUTER:
        return OUTER_LABEL[zone]
    x, y = INNER[zone]
    return x + 0.5, y + 0.5


def path(points: list[tuple[float, float]]) -> str:
    return "M " + " L ".join(f"{x},{y}" for x, y in points) + " Z"


def zone_figure(pitch: pd.Series) -> go.Figure:
    """One pitch: the model's probability for each zone, where it went outlined."""
    proba = {z: float(pitch[f"{PREFIXES['zone']}{z}"]) for z in ZONE_CLASSES}
    fill = {z: min(p / ZONE_SCALE_MAX, 1.0) for z, p in proba.items()}
    colours = dict(zip(ZONE_CLASSES, sample_colorscale(FILL, [fill[z] for z in ZONE_CLASSES])))

    fig = go.Figure()
    for z in [*OUTER, *INNER]:   # corners first, the strike zone on top
        fig.add_shape(type="path", path=path(zone_outline(z)), fillcolor=colours[z],
                      line=dict(color=SURFACE, width=2), layer="below")
        x, y = zone_centre(z)
        fig.add_annotation(x=x, y=y, text=f"{proba[z]:.0%}", showarrow=False,
                           font=dict(size=13, color=text_on(fill[z])))
    actual = int(pitch["zone_class"])
    fig.add_shape(type="path", path=path(zone_outline(actual)), line=dict(color=INK, width=3))
    centres = [zone_centre(z) for z in ZONE_CLASSES]
    fig.add_scatter(   # invisible, for hover
        x=[c[0] for c in centres], y=[c[1] for c in centres], mode="markers",
        marker=dict(size=40, opacity=0), customdata=[[z, proba[z]] for z in ZONE_CLASSES], showlegend=False,
        hovertemplate="Zone %{customdata[0]}: %{customdata[1]:.1%}<extra></extra>",
    )
    pitch_name = PITCH_NAMES[str(pitch["pitch_class"])]
    result = str(pitch["description"]).replace("_", " ")
    fig.add_annotation(x=1.5, y=4.15, yanchor="bottom", showarrow=False, font=dict(size=13, color=INK_2),
                       text=f"{pitch['balls']}-{pitch['strikes']} count · {pitch_name}, {result} · "
                            f"catcher's view, {HANDS[str(pitch['stand'])]}-handed batter")
    fig.update_layout(
        height=440, showlegend=False,
        xaxis=dict(visible=False, range=[-1.2, 4.2]),
        yaxis=dict(visible=False, range=[-1.2, 4.6], scaleanchor="x"),
    )
    return fig
