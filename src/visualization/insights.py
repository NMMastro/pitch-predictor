"""Baseball insights: what pitchers do, and what being predictable costs them.

Same shape as charts.py: one function per chart, each taking the Inputs and
returning a Chart. Some read only what was thrown, not the model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from features.schema import PITCH_CLASSES
from visualization.charts import Chart
from visualization.data import FAMILY_NAMES, FAMILY_OF, PITCH_NAMES, Inputs
from visualization.style import BLUES, INK, SERIES, SURFACE, text_on

# Counts from the batter's best to the pitcher's best.
COUNTS = ["3-0", "3-1", "2-0", "2-1", "1-0", "3-2", "0-0", "1-1", "2-2", "0-1", "1-2", "0-2"]

SWINGS = ["swinging_strike", "swinging_strike_blocked", "foul", "foul_tip", "foul_bunt", "missed_bunt",
          "hit_into_play"]
WHIFFS = ["swinging_strike", "swinging_strike_blocked", "foul_tip", "missed_bunt"]


def counts(p: pd.DataFrame) -> pd.Series:
    return p["balls"].astype(str) + "-" + p["strikes"].astype(str)


def situation(p: pd.DataFrame) -> pd.Series:
    """Who the count favours: more strikes than balls is the pitcher."""
    b, s = p["balls"], p["strikes"]
    return pd.Series(np.select([s > b, s == b], ["Pitcher ahead", "Even"], "Batter ahead"), index=p.index)


# --- does surprise pay? -------------------------------------------------------

SURPRISE_BINS = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
SITUATIONS = ["Batter ahead", "Even", "Pitcher ahead"]


def surprise_pays(inputs: Inputs) -> Chart:
    p = inputs.predictions
    proba = inputs.proba("pitch_type")
    thrown = pd.Series(range(len(PITCH_CLASSES)), index=PITCH_CLASSES)[inputs.actual("pitch_type")].to_numpy()
    expected = proba[np.arange(len(p)), thrown]   # the model's probability for the pitch he threw
    labels = [f"{lo:.0%}–{hi:.0%}" for lo, hi in zip(SURPRISE_BINS, SURPRISE_BINS[1:])]
    swings = pd.DataFrame({
        "bin": pd.cut(expected, SURPRISE_BINS, labels=labels),
        "situation": situation(p).to_numpy(),
        "whiff": p["description"].isin(WHIFFS).to_numpy(),
    })[p["description"].isin(SWINGS).to_numpy()]
    rate = swings.groupby(["situation", "bin"], observed=True)["whiff"].agg(["mean", "size"])

    fig = go.Figure()
    for i, name in enumerate(SITUATIONS):
        r = rate.loc[name]
        fig.add_scatter(
            x=list(r.index), y=r["mean"], mode="lines+markers", name=name, customdata=r["size"],
            line=dict(color=SERIES[i], width=2), marker=dict(size=9, line=dict(color=SURFACE, width=2)),
            hovertemplate=f"<b>{name}</b><br>Model gave the pitch %{{x}}<br>Missed on %{{y:.1%}} of swings"
                          "<br>%{customdata:,} swings<extra></extra>",
        )
    fig.update_layout(height=420,
                      xaxis=dict(title="How expected the pitch was (the model's probability for what he threw)"),
                      yaxis=dict(title="Swings that miss", tickformat=".0%", rangemode="tozero"))
    ahead, even, behind = (rate.loc[s, "mean"] for s in SITUATIONS)
    return Chart(
        "Does surprise pay?",
        f"It depends on the count. With the batter ahead he can sit on the likely pitch: he misses "
        f"{ahead.iloc[-1]:.0%} of swings at it against {ahead.iloc[0]:.0%} at a surprise ({even.iloc[-1]:.0%} vs "
        f"{even.iloc[0]:.0%} in even counts). With the pitcher ahead it flips: the likely pitch is his put-away "
        f"pitch, and batters miss it {behind.iloc[-1]:.0%} of the time even though it is the one to expect.",
        {"Swing and miss": fig},
    )


# --- the count drives the mix -------------------------------------------------

def count_mix(inputs: Inputs) -> Chart:
    p = inputs.predictions
    family = pd.Series(inputs.actual("pitch_type")).map(FAMILY_OF).to_numpy()
    mix = (pd.crosstab(counts(p).to_numpy(), family, normalize="index")   # OTHER (0.2%) left out
           .reindex(index=COUNTS, columns=list(FAMILY_NAMES)))
    family_fig = go.Figure()
    for i, (f, name) in enumerate(FAMILY_NAMES.items()):
        family_fig.add_bar(
            x=COUNTS, y=mix[f], name=name, marker=dict(color=SERIES[i], line=dict(color=SURFACE, width=2)),
            text=[f"{v:.0%}" for v in mix[f]], textposition="inside", insidetextanchor="middle",
            textfont=dict(color="#ffffff"),
            hovertemplate=f"<b>%{{x}} count</b><br>{name} %{{y:.1%}}<extra></extra>",
        )
    family_fig.update_layout(height=440, barmode="stack", bargap=0.35, uniformtext=dict(minsize=10, mode="hide"),
                             xaxis=dict(title="Count, from the batter's best to the pitcher's best",
                                        type="category", showgrid=False),
                             yaxis=dict(title="Share of pitches", tickformat=".0%", range=[0, 1]))

    in_zone = pd.Series(inputs.actual("zone") <= 9).groupby(counts(p).to_numpy()).mean().reindex(COUNTS)
    zone_fig = go.Figure(go.Bar(
        x=COUNTS, y=in_zone, width=0.6, marker_color=SERIES[0], text=[f"{v:.0%}" for v in in_zone],
        textposition="outside", cliponaxis=False,
        hovertemplate="<b>%{x} count</b><br>%{y:.1%} in the strike zone<extra></extra>",
    ))
    zone_fig.update_layout(height=400, xaxis=dict(title="Count, from the batter's best to the pitcher's best",
                                                  type="category", showgrid=False),
                           yaxis=dict(title="Pitches in the strike zone (zones 1-9)", tickformat=".0%",
                                      range=[0, 1]))
    return Chart(
        "The count drives the mix",
        f"At 3-0, {mix.loc['3-0', 'fastball']:.0%} of pitches are fastballs and {in_zone['3-0']:.0%} are in the "
        f"zone. At 0-2 it's {mix.loc['0-2', 'fastball']:.0%} fastballs and only {in_zone['0-2']:.0%} in the "
        f"zone: ahead, pitchers expand and throw breaking balls to chase. This is why the count matters so "
        f"much to the model.",
        {"Pitch family": family_fig, "In the strike zone": zone_fig},
    )


# --- what follows what --------------------------------------------------------

SEQUENCE_CLASSES = [c for c in PITCH_CLASSES if c != "OTHER"]
MIN_EXPECTED = 300   # pairs expected fewer times than this are too noisy to show
LIFT_LABELLED = 0.25  # cells this far from 1x get a printed value, as does the diagonal
DIVERGING = [[0, "#256abf"], [0.5, "#f0efec"], [1, "#d03b3b"]]   # fewer than usual, as usual, more


def sequencing(inputs: Inputs) -> Chart:
    p = inputs.predictions[["rid", "game_pk", "at_bat_number", "pitcher"]].assign(
        pitch=inputs.actual("pitch_type")).sort_values("rid")
    p["previous"] = p.groupby(["game_pk", "at_bat_number"])["pitch"].shift()
    pairs = p[p["previous"].isin(SEQUENCE_CLASSES) & p["pitch"].isin(SEQUENCE_CLASSES)]
    observed = pd.crosstab(pairs["previous"], pairs["pitch"]).reindex(
        index=SEQUENCE_CLASSES, columns=SEQUENCE_CLASSES, fill_value=0)
    # What each pitcher's 2024 mix alone would predict after each pitch.
    mix = pd.crosstab(p["pitcher"], p["pitch"], normalize="index").reindex(columns=SEQUENCE_CLASSES, fill_value=0)
    expected = mix.loc[pairs["pitcher"]].groupby(pairs["previous"].to_numpy()).sum().reindex(SEQUENCE_CLASSES)
    lift = (observed / expected).where(expected >= MIN_EXPECTED)
    shares = observed.div(observed.sum(axis=1), axis=0)
    names = [PITCH_NAMES[c] for c in SEQUENCE_CLASSES]

    lift_fig = go.Figure(go.Heatmap(
        z=np.log2(lift.astype(float)).clip(-1, 1).values, x=names, y=names, zmin=-1, zmax=1, colorscale=DIVERGING,
        xgap=2, ygap=2, showscale=False, customdata=np.dstack([lift.values, observed.values]),
        hovertemplate="After a <b>%{y}</b>, a <b>%{x}</b> comes %{customdata[0]:.2f}× as often as his mix "
                      "suggests<br>%{customdata[1]:,} times<extra></extra>",
    ))
    for i, before in enumerate(SEQUENCE_CLASSES):
        for j, after in enumerate(SEQUENCE_CLASSES):
            value = lift.iat[i, j]
            if pd.notna(value) and (i == j or abs(value - 1) >= LIFT_LABELLED):
                lift_fig.add_annotation(x=names[j], y=names[i], text=f"{value:.1f}×", showarrow=False,
                                        font=dict(size=12, color="#ffffff" if abs(np.log2(value)) > 0.6 else INK))
    lift_fig.update_layout(height=520, xaxis=dict(title="Next pitch", side="top", showgrid=False),
                           yaxis=dict(title="Previous pitch in the at-bat", autorange="reversed", showgrid=False))

    share_fig = go.Figure(go.Heatmap(
        z=shares.values, x=names, y=names, zmin=0, zmax=shares.values.max(), xgap=2, ygap=2, showscale=False,
        colorscale=[[0, SURFACE], *[[(i + 1) / len(BLUES), c] for i, c in enumerate(BLUES)]],
        customdata=observed.values,
        hovertemplate="After a <b>%{y}</b>: %{x} %{z:.1%}<br>%{customdata:,} times<extra></extra>",
    ))
    top = shares.values.max()
    for i in range(len(names)):
        for j in range(len(names)):
            if shares.iat[i, j] >= 0.10:
                share_fig.add_annotation(x=names[j], y=names[i], text=f"{shares.iat[i, j]:.0%}", showarrow=False,
                                         font=dict(size=12, color=text_on(shares.iat[i, j] / top)))
    share_fig.update_layout(height=520, xaxis=dict(title="Next pitch", side="top", showgrid=False),
                            yaxis=dict(title="Previous pitch in the at-bat", autorange="reversed", showgrid=False))

    repeats = pd.Series({c: lift.loc[c, c] for c in SEQUENCE_CLASSES}).dropna().sort_values()
    return Chart(
        "What follows what",
        f"Compared with each pitcher's usual mix, pitchers double up on their off-speed and breaking pitches: "
        f"a {PITCH_NAMES[repeats.index[-1]].lower()} follows a {PITCH_NAMES[repeats.index[-1]].lower()} "
        f"{repeats.iloc[-1]:.1f}× as often as his mix suggests. Red is more often than usual, blue less; "
        f"blank pairs are too rare to say.",
        {"Compared with his usual mix": lift_fig, "Raw shares": share_fig},
    )


# --- platoon ------------------------------------------------------------------

def platoon(inputs: Inputs) -> Chart:
    p = inputs.predictions
    same = (p["p_throws"].astype(str) == p["stand"].astype(str)).map({True: "Same hand", False: "Opposite hand"})
    mix = pd.crosstab(inputs.actual("pitch_type"), same.to_numpy(), normalize="columns").reindex(SEQUENCE_CLASSES)
    mix = mix.loc[mix.mean(axis=1).sort_values(ascending=False).index]
    names = [PITCH_NAMES[c] for c in mix.index]
    fig = go.Figure()
    for i, side in enumerate(["Same hand", "Opposite hand"]):
        fig.add_bar(
            x=names, y=mix[side], name=side,
            marker_color=SERIES[i], text=[f"{v:.0%}" for v in mix[side]], textposition="outside",
            cliponaxis=False, textfont=dict(size=11),
            hovertemplate=f"<b>%{{x}}</b><br>{side} batters: %{{y:.1%}} of pitches<extra></extra>",
        )
    fig.update_layout(height=420, barmode="group", bargap=0.3, bargroupgap=0.08,
                      xaxis=dict(showgrid=False),
                      yaxis=dict(title="Share of pitches", tickformat=".0%", rangemode="tozero"))
    ch, sl = mix.loc["CH"], mix.loc["SL"]
    return Chart(
        "Platoon splits",
        f"Pitchers pick different weapons by the batter's side. Against opposite-handed batters the changeup "
        f"goes from {ch['Same hand']:.0%} to {ch['Opposite hand']:.0%} of pitches; against same-handed ones the "
        f"slider goes from {sl['Opposite hand']:.0%} to {sl['Same hand']:.0%}. Breaking balls move away from a "
        f"same-handed batter, changeups away from an opposite-handed one.",
        {"Pitch type": fig},
    )
