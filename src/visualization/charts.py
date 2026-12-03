"""How good the model is and what drives it: one function per chart.

A chart function takes the Inputs (data.py) and returns a Chart: a title, a
one-line takeaway, and one figure per tab (usually one per target). The viewer
lists them by section in build.CHARTS. Baseball insights are in insights.py;
figures for a single at-bat or pitch in examples.py, so the demo can draw them
for any pitch.
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from features.tabular_features import FEATURE_COLUMNS, FEATURE_GROUPS, SLICES
from visualization.data import PITCH_NAMES, TARGETS, Inputs
from visualization.examples import at_bat_figure, zone_figure
from visualization.style import AXIS, BLUES, INK, MUTED, SERIES, SURFACE, text_on


@dataclass
class Chart:
    title: str
    takeaway: str
    figures: dict[str, go.Figure | str]   # tab label -> figure, or HTML for non-chart content


def add_toggles(fig: go.Figure, label: str, kind: str, options: list[str], on: list[str]) -> None:
    """Buttons above ``fig`` that show or hide its traces (kind "traces", by trace name) or its
    x-axis categories (kind "categories"). The viewer draws them; ``on`` are pressed at first."""
    meta = dict(fig.layout.meta or {})
    meta["toggles"] = [*meta.get("toggles", []), {"label": label, "kind": kind, "options": options, "on": on}]
    fig.update_layout(meta=meta)


# --- headline -----------------------------------------------------------------

def narrowing_it_down(inputs: Inputs) -> Chart:
    """Log loss as a count: exp(log loss) is how many equally likely choices the model is as unsure as."""
    tabs, choices = {}, {}
    for target, (_, classes, label) in TARGETS.items():
        runs = inputs.scoreboard[inputs.scoreboard["target"] == target].set_index("model")["log_loss"]
        baselines = runs[runs.index.str.startswith("baseline_")]
        steps = [
            ("Random guess", len(classes)),
            ("League-wide mix", np.exp(runs["baseline_league"])),
            (RUN_NAMES[baselines.idxmin()], np.exp(baselines.min())),
            ("XGBoost", np.exp(runs["xgb"])),
        ]
        choices[target] = steps
        tabs[label] = '<div class="tiles">' + "".join(
            f'<div class="tile{" hero" if name == "XGBoost" else ""}"><span class="tile-label">{name}</span>'
            f'<span class="tile-value">{value:.1f}</span></div>'
            for name, value in steps) + "</div>"
    (_, n), _, _, (_, model) = choices["pitch_type"]
    return Chart(
        "Narrowing it down",
        f"Log loss as a count: how many equally likely options each one is choosing between. Out of {n} pitch "
        f"types, XGBoost is as unsure as a pick between {model:.1f}.",
        tabs,
    )


# --- baselines vs models ------------------------------------------------------

RUN_NAMES = {
    "baseline_league": "League-wide mix",
    "baseline_pitcher_career": "Pitcher's career mix",
    "baseline_pitcher_count": "Pitcher's mix in this count",
    "baseline_pitcher_vs_hand": "Pitcher's mix vs this hand",
    "baseline_pitcher_last200": "Pitcher's last 200 pitches",
    "logreg": "Logistic regression",
    "xgb": "XGBoost",
}
TRAINED = ["logreg", "xgb"]


# One blue per k, light to dark: k is ordered, so the ramp reads as "more guesses".
K_BLUES = ["#86b6ef", "#5598e7", "#256abf", "#104281"]
SHOWN_K = [1, 2, 3]
SHOWN_RUNS = ["baseline_pitcher_career", "logreg", "xgb"]


def baseline_ladder(inputs: Inputs) -> Chart:
    figures, shares = {}, {}
    for target, (_, _, label) in TARGETS.items():
        share = inputs.top_k(target).loc[list(RUN_NAMES)].sort_values(1)
        shares[target] = share
        names = [wrap(RUN_NAMES[r]) for r in share.index]
        fig = go.Figure()
        for i, k in enumerate(share.columns):
            values = [float(v) for v in share[k]]
            fig.add_bar(
                x=names, y=values, name=f"Top {k}", marker_color=K_BLUES[i],
                text=[f"{v:.0%}" for v in values], textposition="outside", cliponaxis=False,
                textfont=dict(size=11),
                hovertemplate=f"<b>%{{x}}</b><br>Real answer in its top {k}: %{{y:.1%}}<extra></extra>",
            )
        fig.update_layout(height=460, barmode="group", bargap=0.3, bargroupgap=0.08,
                          legend=dict(itemclick=False, itemdoubleclick=False),
                          uniformtext=dict(minsize=10, mode="show"),
                          xaxis=dict(showgrid=False, tickangle=0),
                          yaxis=dict(title="How often it is right",
                                     tickformat=".0%", range=[0, 1.08]))
        add_toggles(fig, "Guesses", "traces", [f"Top {k}" for k in share.columns], [f"Top {k}" for k in SHOWN_K])
        add_toggles(fig, "Models", "categories", names, [wrap(RUN_NAMES[r]) for r in SHOWN_RUNS])
        figures[label] = fig
    share = shares["pitch_type"]
    best = share.drop(TRAINED).sort_values(1).iloc[-1]
    zone = shares["zone"]
    zone_best = zone.drop(TRAINED)[1].max()
    return Chart(
        "Baselines vs. trained models",
        f"XGBoost's first guess at the pitch type is right {share.loc['xgb', 1]:.0%} of the time and its top 3 "
        f"{share.loc['xgb', 3]:.0%}, against {best[1]:.0%} and {best[3]:.0%} for the best baseline "
        f"({RUN_NAMES[best.name].lower()}). Zone is harder: {zone.loc['xgb', 1]:.0%} against {zone_best:.0%}.",
        figures,
    )


def wrap(name: str, width: int = 14) -> str:
    """A long axis label on two lines."""
    return "<br>".join(textwrap.wrap(name, width))


# --- feature importance -------------------------------------------------------

SLICE_NAMES = {"last200": "last 200 pitches", "game": "this game", "vs_hand": "vs this hand",
               "count": "in this count", "career": "career"}
OTHER_GROUPS = {"previous_pitches": "Previous pitches", "game_state": "Game situation",
                "batter_mix": "Batter's mix", "at_bat": "At-bat so far", "workload": "Workload"}


def importance_groups() -> dict[str, list[str]]:
    """Feature columns by what they describe; the pitcher's mixes split by slice."""
    mixes = FEATURE_GROUPS["pitcher_types"] + FEATURE_GROUPS["pitcher_zones"]
    groups = {f"Pitcher's mix, {SLICE_NAMES[s]}": [c for c in mixes if c.startswith((f"p_type_{s}_", f"p_zone_{s}_"))]
              for s in SLICES}
    groups["Pitcher's mix, career"].append("pitcher_prior_pitches")
    groups.update({name: FEATURE_GROUPS[g] for g, name in OTHER_GROUPS.items()})
    assert sorted(c for cols in groups.values() for c in cols) == sorted(FEATURE_COLUMNS)
    return groups


def feature_importance(inputs: Inputs) -> Chart:
    figures, top = {}, {}
    for target, (_, _, label) in TARGETS.items():
        gain = inputs.booster(target).get_score(importance_type="total_gain")
        share = pd.Series({g: sum(gain.get(c, 0.0) for c in cols) for g, cols in importance_groups().items()})
        share = (share / share.sum()).sort_values()
        fig = go.Figure(go.Bar(
            y=share.index, x=share.values, orientation="h", marker_color=SERIES[0], width=0.6,
            text=share.map("{:.0%}".format), textposition="outside",
            hovertemplate="<b>%{y}</b><br>%{x:.1%} of the model's total gain<extra></extra>",
        ))
        fig.update_layout(height=400, yaxis=dict(gridcolor=SURFACE),
                          xaxis=dict(title="Share of total gain", tickformat=".0%", range=[0, share.max() * 1.15]))
        figures[label] = fig
        top[target] = share
    share = top["pitch_type"]
    return Chart(
        "What XGBoost uses",
        f"For pitch type, the pitcher's own habits carry the model: \"{share.index[-1]}\" alone is "
        f"{share.iloc[-1]:.0%} of what it learned. The batter's history adds {share[OTHER_GROUPS['batter_mix']]:.0%}.",
        figures,
    )


# --- accuracy by count --------------------------------------------------------

def accuracy_by_count(inputs: Inputs) -> Chart:
    pitches = inputs.predictions[["balls", "strikes"]]
    variants = {
        "Pitch type": inputs.correct("pitch_type"),
        "Pitch type, top 2": inputs.rank("pitch_type") <= 2,
        "Zone": inputs.correct("zone"),
    }
    figures, spread = {}, {}
    for label, hit in variants.items():
        by_count = (pitches.assign(correct=hit)
                    .groupby(["strikes", "balls"])["correct"].agg(["mean", "size"]))
        accuracy = by_count["mean"].unstack()
        n = by_count["size"].unstack()
        low, high = accuracy.min().min(), accuracy.max().max()
        fill = (accuracy - low) / (high - low)
        fig = go.Figure(go.Heatmap(
            z=accuracy.values, x=[plural(b, "ball") for b in accuracy.columns],
            y=[plural(s, "strike") for s in accuracy.index],
            colorscale=[[i / (len(BLUES) - 1), c] for i, c in enumerate(BLUES)], zmin=low, zmax=high,
            xgap=2, ygap=2, showscale=False, customdata=n.values,
            hovertemplate=f"<b>%{{x}}, %{{y}}</b><br>{label} accuracy %{{z:.1%}}<br>%{{customdata:,}} pitches<extra></extra>",
        ))
        for (s, b), value in accuracy.stack().items():
            fig.add_annotation(x=plural(b, "ball"), y=plural(s, "strike"), text=f"{value:.0%}", showarrow=False,
                               font=dict(size=15, color=text_on(fill.loc[s, b])))
        fig.update_layout(height=340, xaxis=dict(side="top", showgrid=False),
                          yaxis=dict(autorange="reversed", showgrid=False))
        figures[label] = fig
        spread[label] = accuracy.stack().idxmax(), high, accuracy.stack().idxmin(), low
    (s_hi, b_hi), high, (s_lo, b_lo), low = spread["Pitch type"]
    return Chart(
        "Accuracy by count",
        f"Pitch type is easiest to call at {b_hi}-{s_hi} ({high:.0%}) and hardest at {b_lo}-{s_lo} ({low:.0%}). "
        f"Counts where the pitcher must throw a strike force his hand.",
        figures,
    )


def plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


# --- calibration --------------------------------------------------------------

BIN_WIDTH = 0.05
MIN_BIN_PITCHES = 500


def calibration(inputs: Inputs) -> Chart:
    fig = go.Figure()
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=AXIS, width=1),
                    name="Perfectly calibrated", hoverinfo="skip")
    gaps = {}
    for i, (target, (_, _, label)) in enumerate(TARGETS.items()):
        confidence = inputs.proba(target).max(axis=1)
        bins = pd.DataFrame({"bin": np.floor(confidence / BIN_WIDTH) * BIN_WIDTH,
                             "confidence": confidence, "correct": inputs.correct(target)})
        bins = bins.groupby("bin").agg(confidence=("confidence", "mean"), accuracy=("correct", "mean"),
                                       n=("correct", "size"))
        bins = bins[bins["n"] >= MIN_BIN_PITCHES]
        gaps[target] = (bins["accuracy"] - bins["confidence"]).abs().max()
        fig.add_scatter(
            x=bins["confidence"], y=bins["accuracy"], mode="lines+markers", name=label,
            line=dict(color=SERIES[i], width=2), marker=dict(size=9, line=dict(color=SURFACE, width=2)),
            customdata=bins["n"],
            hovertemplate=f"<b>{label}</b><br>Model says %{{x:.0%}}<br>Right %{{y:.0%}} of the time"
                          "<br>%{customdata:,} pitches<extra></extra>",
        )
    fig.update_layout(height=440,
                      xaxis=dict(title="How sure the model is (its top probability)", tickformat=".0%", range=[0, 1]),
                      yaxis=dict(title="How often it is right", tickformat=".0%", range=[0, 1]))
    sure, right, share = confident_calls(inputs)
    return Chart(
        "Does the model know when it's right?",
        f"On the diagonal, a pitch the model gives 70% is right 70% of the time. Pitch type never strays more "
        f"than {gaps['pitch_type'] * 100:.1f} points from it, zone {gaps['zone'] * 100:.1f}, so the probabilities "
        f"can be taken at face value. When it is {SURE[0]:.0%}+ sure of the pitch type it is right "
        f"{right[SURE[0]]:.0%} of the time, but that is only {share[SURE[0]]:.0%} of pitches.",
        {"Calibration": fig, "Confident calls": sure},
    )


SURE = [0.8, 0.9]   # confidence levels compared with every call
SURE_BLUES = ["#86b6ef", "#3987e5", "#104281"]   # every call, then each level, light to dark


def confident_calls(inputs: Inputs) -> tuple[go.Figure, dict, dict]:
    """How often XGBoost's first guess at the pitch type is right, on every call and when it is at
    least each SURE level sure. Also returns right and share of pitches, by level (0 = every call)."""
    correct, how_sure = inputs.correct("pitch_type"), inputs.proba("pitch_type").max(axis=1)
    levels = [0.0, *SURE]
    right = {t: float(correct[how_sure >= t].mean()) for t in levels}
    share = {t: float((how_sure >= t).mean()) for t in levels}
    fig = go.Figure(go.Bar(
        x=["Every call", *(f"≥{t:.0%} sure" for t in SURE)], y=list(right.values()), width=0.5,
        marker_color=SURE_BLUES, text=[f"{v:.0%}" for v in right.values()], textposition="outside",
        cliponaxis=False, customdata=[[int((how_sure >= t).sum()), share[t]] for t in levels],
        hovertemplate="<b>%{x}</b><br>Right %{y:.1%}<br>%{customdata[0]:,} pitches (%{customdata[1]:.0%} of all)"
                      "<extra></extra>",
    ))
    fig.update_layout(height=400, xaxis=dict(showgrid=False),
                      yaxis=dict(title="How often its pitch-type call is right", tickformat=".0%", range=[0, 1.08]))
    return fig, right, share


# --- pitchers -----------------------------------------------------------------

MIN_PITCHER_PITCHES = 1000
LABELLED_PITCHERS = 3


def pitcher_predictability(inputs: Inputs) -> Chart:
    pitches = inputs.predictions[["pitcher", "player_name"]].assign(
        actual=inputs.actual("pitch_type"), correct=inputs.correct("pitch_type"))
    mix = pd.crosstab(pitches["pitcher"], pitches["actual"])
    pitchers = pitches.groupby("pitcher").agg(name=("player_name", "first"), n=("correct", "size"),
                                              model=("correct", "mean"))
    pitchers["guess"] = mix.max(axis=1) / mix.sum(axis=1)
    pitchers["main"] = mix.idxmax(axis=1).map(PITCH_NAMES)
    pitchers["lift"] = pitchers["model"] - pitchers["guess"]
    pitchers = pitchers[pitchers["n"] >= MIN_PITCHER_PITCHES]
    pitchers["name"] = pitchers["name"].astype(str).map(lambda s: " ".join(reversed(s.split(", "))))

    fig = go.Figure()
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=AXIS, width=1),
                    name="Model = always guessing his main pitch", hoverinfo="skip")
    fig.add_scatter(
        x=pitchers["guess"], y=pitchers["model"], mode="markers", name="One pitcher",
        marker=dict(size=9, color=SERIES[0], opacity=0.75, line=dict(color=SURFACE, width=1.5)),
        customdata=pitchers[["name", "n", "main", "lift"]],
        hovertemplate="<b>%{customdata[0]}</b><br>XGBoost %{y:.1%}<br>Always guessing %{customdata[2]} %{x:.1%}"
                      "<br>Gain %{customdata[3]:+.1%}<br>%{customdata[1]:,} pitches<extra></extra>",
    )
    for _, p in pitchers.nlargest(LABELLED_PITCHERS, "lift").iterrows():
        fig.add_annotation(x=p["guess"], y=p["model"], text=p["name"], ax=-60, ay=-24, arrowcolor=MUTED,
                           arrowwidth=1, font=dict(color=INK, size=12))
    low = min(pitchers["guess"].min(), pitchers["model"].min()) - 0.03
    high = max(pitchers["guess"].max(), pitchers["model"].max()) + 0.03
    fig.update_layout(height=500,
                      xaxis=dict(title="Accuracy from always guessing his most common pitch", tickformat=".0%",
                                 range=[low, high]),
                      yaxis=dict(title="XGBoost accuracy", tickformat=".0%", range=[low, high]))
    above = (pitchers["lift"] > 0).mean()
    return Chart(
        "Which pitchers can it read?",
        f"Each dot is a pitcher with {MIN_PITCHER_PITCHES:,}+ pitches in 2024. XGBoost beats always guessing "
        f"his main pitch for {above:.0%} of them; the farther above the line, the more it learned about him.",
        {"Pitch type": fig},
    )


# --- mistakes -----------------------------------------------------------------

MIN_LABELLED_SHARE = 0.10   # cells below this share get no printed value


def confusion(inputs: Inputs) -> Chart:
    order = list(PITCH_NAMES)
    table = pd.crosstab(pd.Categorical(inputs.actual("pitch_type"), order),
                        pd.Categorical(inputs.predicted("pitch_type"), order), dropna=False)
    share = table.div(table.sum(axis=1), axis=0).fillna(0)
    names = [PITCH_NAMES[c] for c in order]
    fig = go.Figure(go.Heatmap(
        z=share.values, x=names, y=names, zmin=0, zmax=1, xgap=2, ygap=2, showscale=False,
        colorscale=[[0, SURFACE], *[[(i + 1) / len(BLUES), c] for i, c in enumerate(BLUES)]],
        customdata=table.values,
        hovertemplate="Thrown <b>%{y}</b>, called <b>%{x}</b><br>%{z:.1%} of %{y}s"
                      "<br>%{customdata:,} pitches<extra></extra>",
    ))
    for i, actual in enumerate(names):
        for j, called in enumerate(names):
            if share.iat[i, j] >= MIN_LABELLED_SHARE:
                fig.add_annotation(x=called, y=actual, text=f"{share.iat[i, j]:.0%}", showarrow=False,
                                   font=dict(size=12, color=text_on(share.iat[i, j])))
    fig.update_layout(height=520,
                      xaxis=dict(title="What XGBoost called", side="top", showgrid=False),
                      yaxis=dict(title="What was thrown", autorange="reversed", showgrid=False))
    fastball = share.loc[["SL", "CH", "CU"], "FF"].mean()
    return Chart(
        "What it mixes up",
        f"Each row is what was thrown, split by what the model called. When unsure it falls back on the "
        f"four-seam: on average {fastball:.0%} of sliders, changeups and curves get called four-seams.",
        {"Pitch type": fig},
    )


# --- across the season --------------------------------------------------------

def across_season(inputs: Inputs) -> Chart:
    months = inputs.predictions["game_date"].dt.month
    fig = go.Figure()
    monthly = {}
    for i, (target, (_, _, label)) in enumerate(TARGETS.items()):
        by_month = pd.DataFrame({"month": months, "correct": inputs.correct(target)}).groupby("month")["correct"]
        monthly[target] = by_month.mean()
        names = [pd.Timestamp(2024, m, 1).strftime("%b") for m in monthly[target].index]
        fig.add_scatter(
            x=names, y=monthly[target], mode="lines+markers", name=label, customdata=by_month.size(),
            line=dict(color=SERIES[i], width=2), marker=dict(size=9, line=dict(color=SURFACE, width=2)),
            hovertemplate=f"<b>{label}, %{{x}} 2024</b><br>Accuracy %{{y:.1%}}<br>%{{customdata:,}} pitches<extra></extra>",
        )
    fig.update_layout(height=380, yaxis=dict(title="Accuracy", tickformat=".0%", range=[0, 0.6]))
    t = monthly["pitch_type"]
    return Chart(
        "Does it go stale?",
        f"The model only saw seasons up to 2023, yet its pitch-type accuracy stays between {t.min():.1%} and "
        f"{t.max():.1%} every month of 2024 (October is the postseason): no sign of going stale within a season.",
        {"Both targets": fig},
    )


# --- matchups and game stage --------------------------------------------------

def matchups(inputs: Inputs) -> Chart:
    p = inputs.predictions
    groupings = {
        "Pitcher vs batter hand": (p["p_throws"].astype(str) + "HP vs " + p["stand"].astype(str) + "HB"),
        "Times through the order": p["n_thruorder_pitcher"].clip(upper=4).map(
            {1: "1st", 2: "2nd", 3: "3rd", 4: "4th+"}),
        "Inning": p["inning"].map(lambda i: "10+" if i >= 10 else str(i)),
    }
    figures, by_order = {}, None
    for tab, groups in groupings.items():
        fig = go.Figure()
        for i, (target, (_, _, label)) in enumerate(TARGETS.items()):
            accuracy = pd.DataFrame({"group": groups, "correct": inputs.correct(target)}).groupby("group")["correct"]
            fig.add_bar(
                x=accuracy.mean().index, y=accuracy.mean(), name=label, marker_color=SERIES[i],
                customdata=accuracy.size(),
                hovertemplate=f"<b>%{{x}}</b><br>{label} accuracy %{{y:.1%}}<br>%{{customdata:,}} pitches<extra></extra>",
            )
            if tab == "Times through the order" and target == "pitch_type":
                by_order = accuracy.mean()
        fig.update_layout(height=380, barmode="group", bargap=0.5, bargroupgap=0.08,
                          xaxis=dict(type="category", showgrid=False),
                          yaxis=dict(title="Accuracy", tickformat=".0%", range=[0, 0.65]))
        figures[tab] = fig
    # Starters only (reached the lineup a third time), so relievers' first times through don't skew it.
    starter = p.groupby(["game_pk", "pitcher"])["n_thruorder_pitcher"].transform("max") >= 3
    starters = pd.Series(inputs.correct("pitch_type"))[starter.to_numpy()].groupby(
        p.loc[starter, "n_thruorder_pitcher"].to_numpy()).mean()
    return Chart(
        "Matchups and game stage",
        f"Pitch type gets harder to call each time a pitcher faces the lineup: {by_order['1st']:.0%} the first "
        f"time through, {by_order['3rd']:.0%} the third. It holds for starters alone ({starters[1]:.0%} to "
        f"{starters[3]:.0%}): pitchers mix it up more once batters have seen them.",
        figures,
    )


# --- examples -----------------------------------------------------------------

# Paul Skenes, 23 Jul 2024: a 10-pitch strikeout where the model's top pick is
# right 5 times, about its average.
EXAMPLE_AT_BAT = (745475, 19)


def example_pitches(inputs: Inputs) -> pd.DataFrame:
    game_pk, at_bat_number = EXAMPLE_AT_BAT
    p = inputs.predictions
    return p[(p["game_pk"] == game_pk) & (p["at_bat_number"] == at_bat_number)].sort_values("pitch_number")


def example_at_bat(inputs: Inputs) -> Chart:
    pitches = example_pitches(inputs)
    hits = (pitches["pitch_class"].astype(str).to_numpy() == inputs.predicted("pitch_type")[pitches.index]).sum()
    first = pitches.iloc[0]
    name = " ".join(reversed(str(first["player_name"]).split(", ")))
    return Chart(
        "One at-bat, pitch by pitch",
        f"{name}, {first['game_date']:%d %b %Y}: a {len(pitches)}-pitch strikeout. Each row is the model's "
        f"pitch-type probabilities before that pitch; the outlined cell is what he threw. Its top pick was "
        f"right on {hits} of {len(pitches)}.",
        {"Pitch type": at_bat_figure(pitches)},
    )


def example_zones(inputs: Inputs) -> Chart:
    pitches = example_pitches(inputs)
    hits = (pitches["zone_class"].to_numpy() == inputs.predicted("zone")[pitches.index]).sum()
    return Chart(
        "Where will it go?",
        f"The same at-bat, by zone: shading is the model's probability for each zone, and the outline is where "
        f"the pitch went. Its top zone was right on {hits} of {len(pitches)}.",
        {f"Pitch {row['pitch_number']}": zone_figure(row) for _, row in pitches.iterrows()},
    )
