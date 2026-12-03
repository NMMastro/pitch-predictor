"""Build the chart viewer: one HTML page with every chart in CHARTS.

Input:  results/predictions/xgb.parquet (val pitches), results/scoreboard.jsonl,
        and the saved XGBoost models (for feature importance).
Output: results/charts/index.html. Plotly is inlined, so the page works
        offline; each chart's camera icon saves it as a PNG for slides.

Usage:
    python src/visualization/build.py
    python src/visualization/build.py --chart calibration --chart confusion
"""

from __future__ import annotations

import argparse
import html
import sys
import time
from pathlib import Path

from plotly.offline import get_plotlyjs

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.tabular.train import RESULTS  # noqa: E402
from visualization import charts, insights  # noqa: E402
from visualization.charts import Chart  # noqa: E402
from visualization.data import Inputs  # noqa: E402
from visualization.style import AXIS, CONFIG, FONT, GRID, INK, INK_2, MUTED, PAGE, SERIES, SURFACE  # noqa: E402

OUT_PATH = RESULTS / "charts" / "index.html"

# Viewer section -> its charts, in order. To add a chart, write its function
# (charts.py or insights.py) and list it here; to drop one, take it out.
CHARTS = {
    "Headline": [charts.narrowing_it_down],
    "How good is it": [charts.baseline_ladder, charts.calibration, charts.across_season],
    "What drives it": [charts.feature_importance, charts.accuracy_by_count, charts.matchups,
                       charts.pitcher_predictability, charts.confusion],
    "Baseball insights": [insights.surprise_pays, insights.count_mix,
                          insights.sequencing, insights.platoon],
    "Examples": [charts.example_at_bat, charts.example_zones],
}


def build(names: list[str] | None = None) -> None:
    """Draw the named charts (default all) and write the viewer."""
    inputs = Inputs()
    sections = {}
    for section, chart_fns in CHARTS.items():
        for chart in chart_fns:
            if names and chart.__name__ not in names:
                continue
            start = time.time()
            sections.setdefault(section, {})[chart.__name__] = chart(inputs)
            print(f"  {chart.__name__}: {time.time() - start:.1f}s")
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(page(sections))
    print(f"wrote {OUT_PATH}")


# --- page ---------------------------------------------------------------------

def page(sections: dict[str, dict[str, Chart]]) -> str:
    nav, cards = [], []
    for section, charts in sections.items():
        nav.append(f"<span>{html.escape(section)}</span>")
        nav += [f'<a href="#{key}">{html.escape(c.title)}</a>' for key, c in charts.items()]
        cards.append(f"<h2>{html.escape(section)}</h2>")
        cards += [card(key, c) for key, c in charts.items()]
    nav, cards = "\n".join(nav), "\n".join(cards)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pitch Predictor Charts</title>
<style>{CSS}</style>
<script>{get_plotlyjs()}</script>
</head>
<body>
<nav><strong>Pitch Predictor</strong>{nav}</nav>
<main>
<header><h1>How well can we call the next pitch?</h1>
<p>XGBoost on every 2024 (validation) pitch. Hover for details; the camera icon saves a PNG.</p></header>
{cards}
</main>
<script>{TABS_JS}</script>
</body>
</html>"""


def card(key: str, chart: Chart) -> str:
    tabs, panels = [], []
    for i, (label, fig) in enumerate(chart.figures.items()):
        selected = "true" if i == 0 else "false"
        tabs.append(f'<button role="tab" aria-selected="{selected}" data-panel="{key}-{i}">{html.escape(label)}</button>')
        if isinstance(fig, str):
            plot = fig
        else:
            plot = toggle_rows(fig) + fig.to_html(full_html=False, include_plotlyjs=False, config=CONFIG,
                                                  div_id=f"{key}-{i}-plot")
        panels.append(f'<div class="panel" id="{key}-{i}"{"" if i == 0 else " hidden"}>{plot}</div>')
    tab_row = f'<div class="tabs" role="tablist">{"".join(tabs)}</div>' if len(tabs) > 1 else ""
    return f"""<section class="card" id="{key}">
<h3>{html.escape(chart.title)}</h3>
<p>{html.escape(chart.takeaway)}</p>
{tab_row}
{"".join(panels)}
</section>"""


def toggle_rows(fig) -> str:
    """The on/off buttons a chart asked for with charts.add_toggles."""
    rows = []
    for toggle in (fig.layout.meta or {}).get("toggles", []):
        chips = "".join(
            f'<button class="chip" aria-pressed="{str(o in toggle["on"]).lower()}" data-value="{html.escape(o)}">'
            f'{html.escape(o.replace("<br>", " "))}</button>' for o in toggle["options"])
        rows.append(f'<div class="toggles" data-kind="{toggle["kind"]}">'
                    f'<span>{html.escape(toggle["label"])}</span>{chips}</div>')
    return "".join(rows)


CSS = f"""
:root {{ color-scheme: light; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: {PAGE}; color: {INK}; font-family: {FONT}; display: flex; }}
nav {{ position: sticky; top: 0; height: 100vh; width: 220px; flex: none; padding: 24px 16px;
       display: flex; flex-direction: column; gap: 4px; border-right: 1px solid {GRID}; }}
nav strong {{ margin-bottom: 8px; }}
nav span {{ color: {MUTED}; font-size: 12px; text-transform: uppercase; letter-spacing: 0.04em;
            margin: 12px 8px 2px; }}
nav a {{ color: {INK_2}; text-decoration: none; padding: 6px 8px; border-radius: 6px; font-size: 14px; }}
nav a:hover {{ background: {GRID}; color: {INK}; }}
main {{ flex: 1; min-width: 0; max-width: 960px; padding: 32px 24px 64px; }}
header h1 {{ margin: 0 0 4px; font-size: 26px; }}
header p, .card p {{ color: {INK_2}; margin: 0 0 16px; line-height: 1.5; }}
.card {{ background: {SURFACE}; border: 1px solid {GRID}; border-radius: 12px; padding: 20px; margin-top: 24px;
         scroll-margin-top: 16px; }}
main > h2 {{ margin: 40px 0 0; font-size: 13px; color: {MUTED}; text-transform: uppercase; letter-spacing: 0.04em; }}
.card h3 {{ margin: 0 0 6px; font-size: 18px; }}
.tiles {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; }}
.tile {{ border: 1px solid {GRID}; border-radius: 10px; padding: 14px 16px; display: flex; flex-direction: column;
         gap: 6px; }}
.tile-label {{ color: {INK_2}; font-size: 13px; }}
.tile-value {{ font-size: 30px; font-weight: 600; color: {INK}; }}
.tile.hero {{ border-color: {SERIES[0]}; box-shadow: inset 0 0 0 1px {SERIES[0]}; }}
.tile.hero .tile-value {{ font-size: 48px; line-height: 1; }}
.tabs {{ display: flex; gap: 4px; margin-bottom: 8px; }}
.tabs button {{ font: inherit; font-size: 13px; color: {INK_2}; background: none; border: 1px solid {GRID};
                border-radius: 999px; padding: 4px 12px; cursor: pointer; }}
.tabs button[aria-selected="true"] {{ color: {INK}; border-color: {SERIES[0]}; box-shadow: inset 0 0 0 1px {SERIES[0]}; }}
.tabs button:hover {{ border-color: {MUTED}; }}
.toggles {{ display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin: 8px 0; }}
.toggles span {{ color: {MUTED}; font-size: 12px; width: 64px; }}
.chip {{ font: inherit; font-size: 12px; color: {INK_2}; background: none; border: 1px dashed {AXIS};
         border-radius: 999px; padding: 3px 10px; cursor: pointer; }}
.chip[aria-pressed="true"] {{ color: {INK}; background: {GRID}; border: 1px solid {GRID}; }}
.chip[aria-pressed="true"]::before {{ content: "✓ "; }}
@media (max-width: 760px) {{
  body {{ display: block; }}
  nav {{ position: static; height: auto; width: auto; flex-direction: row; flex-wrap: wrap;
         border-right: 0; border-bottom: 1px solid {GRID}; padding: 12px 16px; }}
  nav strong {{ width: 100%; margin-bottom: 4px; }}
  nav span {{ display: none; }}
  main {{ padding: 16px 16px 48px; }}
  .card {{ padding: 16px 12px; }}
}}
"""

# Tabs swap which figure is shown; a figure drawn while hidden is resized on show.
# Toggle buttons keep the traces and x categories that are pressed; the full data
# is kept on the plot the first time, so anything switched off can come back.
TABS_JS = """
function applyToggles(panel) {
  const plot = panel.querySelector('.js-plotly-plot');
  const pressed = kind => {
    const row = panel.querySelector(`.toggles[data-kind="${kind}"]`);
    return row && new Set([...row.querySelectorAll('.chip[aria-pressed="true"]')].map(c => c.dataset.value));
  };
  const traces = pressed('traces'), categories = pressed('categories');
  plot._full = plot._full || plot.data.map(t => ({name: t.name, x: [...t.x], y: [...t.y], text: t.text && [...t.text]}));
  const update = {x: [], y: [], text: [], visible: []};
  for (const t of plot._full) {
    const keep = t.x.map(v => !categories || categories.has(String(v)));
    update.x.push(t.x.filter((_, j) => keep[j]));
    update.y.push(t.y.filter((_, j) => keep[j]));
    update.text.push(t.text && t.text.filter((_, j) => keep[j]));
    update.visible.push(!traces || traces.has(t.name));
  }
  Plotly.restyle(plot, update);
}
document.querySelectorAll('.toggles').forEach(row => {
  row.addEventListener('click', e => {
    const chip = e.target.closest('.chip');
    if (!chip) return;
    chip.setAttribute('aria-pressed', chip.getAttribute('aria-pressed') !== 'true');
    applyToggles(row.closest('.panel'));
  });
});
window.addEventListener('load', () => {
  document.querySelectorAll('.panel').forEach(p => { if (p.querySelector('.toggles')) applyToggles(p); });
});

document.querySelectorAll('.tabs').forEach(row => {
  row.addEventListener('click', e => {
    const tab = e.target.closest('button');
    if (!tab) return;
    row.querySelectorAll('button').forEach(b => {
      const on = b === tab;
      b.setAttribute('aria-selected', on);
      document.getElementById(b.dataset.panel).hidden = !on;
    });
    const plot = document.getElementById(tab.dataset.panel + '-plot');
    if (plot) Plotly.Plots.resize(plot);
  });
});
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chart", action="append", choices=[c.__name__ for cs in CHARTS.values() for c in cs],
                        help="a chart to draw (repeatable); default all")
    args = parser.parse_args()
    build(args.chart)


if __name__ == "__main__":
    main()
