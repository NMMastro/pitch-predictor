"""The shared look: colours, type, and the Plotly template every chart uses.

Importing this module makes "pitch" the default Plotly template, so a chart
only sets what is particular to it.
"""

from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio

FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'

# Surfaces and ink
SURFACE = "#fcfcfb"   # chart background
PAGE = "#f9f9f7"      # viewer background
INK = "#0b0b0b"       # titles, values
INK_2 = "#52514e"     # secondary text
MUTED = "#898781"     # axis labels, de-emphasised marks
GRID = "#e1e0d9"      # gridlines
AXIS = "#c3c2b7"      # baselines, reference lines

# Categorical slots, always used in this order (never cycled).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]

# Sequential blue, light -> dark, for heatmaps.
BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

pio.templates["pitch"] = go.layout.Template(layout=go.Layout(
    font=dict(family=FONT, size=13, color=INK_2),
    paper_bgcolor=SURFACE,
    plot_bgcolor=SURFACE,
    colorway=SERIES,
    margin=dict(l=16, r=24, t=16, b=16),
    xaxis=dict(gridcolor=GRID, linecolor=AXIS, zeroline=False, ticks="", automargin=True,
               title=dict(font=dict(color=INK_2))),
    yaxis=dict(gridcolor=GRID, linecolor=AXIS, zeroline=False, ticks="", automargin=True,
               title=dict(font=dict(color=INK_2))),
    legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", font=dict(color=INK_2)),
    hoverlabel=dict(bgcolor=SURFACE, bordercolor=GRID, font=dict(family=FONT, color=INK)),
    barcornerradius=4,
))
pio.templates.default = "pitch"

# Plotly's toolbar: only the PNG download, at 2x for slides.
CONFIG = {
    "displaylogo": False,
    "responsive": True,
    "modeBarButtons": [["toImage"]],
    "toImageButtonOptions": {"format": "png", "scale": 2},
}


def text_on(fill: float) -> str:
    """Label colour inside a sequential fill at ``fill`` (0 = lightest, 1 = darkest)."""
    return "#ffffff" if fill > 0.5 else INK
