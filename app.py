"""Streamlit app: an xG calculator and an explorer for Arsenal's 2003-04 shots.

Run with::

    streamlit run app.py

Works straight after cloning: it only needs the committed LightGBM model
(``models/xg_lgbm.txt``) and the small derived table ``reports/arsenal_0304_shots.csv``.
"""

from __future__ import annotations

import json

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from xg.config import (
    GOAL_X,
    GOAL_Y,
    METRICS_FILE,
    MODELS_DIR,
    POST_LEFT_Y,
    POST_RIGHT_Y,
    REPORTS_DIR,
)
from xg.features import FEATURES, build_features, goal_distance, in_shooting_cone
from xg.plots import BLUE, GREY, ORANGE, set_style

st.set_page_config(page_title="Arsenal Invincibles xG", page_icon="⚽", layout="wide")


# --- resources -------------------------------------------------------------------------------
@st.cache_resource
def load_model() -> lgb.Booster:
    return lgb.Booster(model_file=str(MODELS_DIR / "xg_lgbm.txt"))


@st.cache_data
def load_penalty_xg() -> float:
    try:
        return float(json.loads(METRICS_FILE.read_text())["data"]["penalty_xg"])
    except (FileNotFoundError, KeyError):
        return 0.74


@st.cache_data
def load_shots() -> pd.DataFrame:
    df = pd.read_csv(REPORTS_DIR / "arsenal_0304_shots.csv", parse_dates=["match_date"])
    df["opponent"] = np.where(df["home_team"] == "Arsenal", df["away_team"], df["home_team"])
    df["venue"] = np.where(df["home_team"] == "Arsenal", "H", "A")
    df["match"] = (
        df["match_date"].dt.strftime("%d %b %Y") + " · " + df["venue"] + " vs " + df["opponent"]
    )
    df["side"] = np.where(df["team"] == "Arsenal", "Arsenal", "Opponents")
    return df


# --- xG calculator ---------------------------------------------------------------------------
BODY = {"Foot": "Right Foot", "Head": "Head", "Other": "Other"}
TECHNIQUE = ["Normal", "Volley", "Half Volley", "Lob", "Overhead Kick", "Diving Header", "Backheel"]
PLAY_PATTERN = {
    "Regular play": "Regular Play",
    "Counter-attack": "From Counter",
    "From a corner": "From Corner",
    "From a free kick": "From Free Kick",
    "From a throw-in": "From Throw In",
    "From a goal kick": "From Goal Kick",
    "From the keeper": "From Keeper",
}
ASSIST = {
    "No assist (solo / rebound)": "None",
    "Pass": "Pass",
    "Through ball": "Through Ball",
    "Cross": "Cross",
    "Cut-back": "Cut Back",
    "Corner": "Corner",
    "Free kick": "Free Kick",
    "Throw-in": "Throw-in",
}
ASSIST_HEIGHT = {"Ground": "Ground Pass", "Low": "Low Pass", "High": "High Pass"}
PREVIOUS = {
    "Pass (shot after receiving)": "Pass",
    "Carry (shooter ran with the ball)": "Carry",
    "Ball recovery": "Ball Recovery",
    "Dribble": "Dribble",
    "Shot (rebound)": "Shot",
    "None": "None",
}


def shot_features(inputs: dict) -> pd.DataFrame:
    """Build the model row with the project's own feature code, then set freeze-frame values."""
    raw = pd.DataFrame(
        [
            {
                "x": inputs["x"],
                "y": inputs["y"],
                "under_pressure": inputs["under_pressure"],
                "first_time": inputs["first_time"],
                "one_on_one": inputs["one_on_one"],
                "open_goal": inputs["open_goal"],
                "aerial_won": inputs["aerial_won"],
                "follows_dribble": False,
                "prev_event_gap": inputs["prev_gap"],
                "body_part": inputs["body_part"],
                "technique": inputs["technique"],
                "shot_type": inputs["shot_type"],
                "play_pattern": inputs["play_pattern"],
                "assist_type": inputs["assist_type"],
                "assist_height": inputs["assist_height"],
                "prev_event_type": inputs["prev_event"],
                "freeze_frame": "[]",
                "outcome": None,
            }
        ]
    )
    feats = build_features(raw)[FEATURES]
    x, y = inputs["x"], inputs["y"]
    dist = float(goal_distance(x, y))
    feats["has_freeze_frame"] = 1.0
    feats["n_def_in_cone"] = float(inputs["n_def_in_cone"])
    feats["closest_def_dist"] = float(inputs["closest_def"])
    within = 0 if inputs["closest_def"] > 5 else max(inputs["n_within_5"], 1)
    feats["n_def_within_5y"] = float(within)
    if inputs["keeper_present"]:
        d = min(inputs["gk_off_line"], max(dist - 0.5, 0.0))
        gx, gy = keeper_position(x, y, d)
        feats["gk_dist_to_goal"] = d
        feats["gk_dist_to_shot"] = float(np.hypot(gx - x, gy - y))
        feats["gk_in_cone"] = float(in_shooting_cone(gx, gy, x, y))
    else:
        feats["gk_dist_to_goal"] = np.nan
        feats["gk_dist_to_shot"] = np.nan
        feats["gk_in_cone"] = 0.0
    return feats


def keeper_position(x: float, y: float, off_line: float) -> tuple[float, float]:
    """Keeper on the line from the goal centre towards the shooter, ``off_line`` yards out."""
    dist = float(goal_distance(x, y))
    if dist == 0:
        return GOAL_X, GOAL_Y
    return GOAL_X - off_line * (GOAL_X - x) / dist, GOAL_Y + off_line * (y - GOAL_Y) / dist


def draw_shot(inputs: dict, xg: float):
    from mplsoccer import VerticalPitch

    set_style()
    x, y = inputs["x"], inputs["y"]
    # Show from a few yards behind the shot up to the goal line.
    bottom = max(60.0, min(x - 6.0, 90.0))
    pitch = VerticalPitch(
        pitch_type="statsbomb",
        half=True,
        pad_bottom=-(bottom - 60.0),
        line_color="#c8c8c8",
        line_zorder=2,
        linewidth=1,
    )
    fig, ax = pitch.draw(figsize=(6, 4.2))
    cone = np.array([[y, x], [POST_LEFT_Y, GOAL_X], [POST_RIGHT_Y, GOAL_X]])
    ax.fill(cone[:, 0], cone[:, 1], color=BLUE, alpha=0.15, zorder=1, lw=0)
    if inputs["keeper_present"]:
        gx, gy = keeper_position(x, y, inputs["gk_off_line"])
        pitch.scatter(gx, gy, s=110, ax=ax, color=GREY, edgecolor="white", zorder=4)
        pitch.annotate("GK", (gx, gy - 2.5), ax=ax, ha="left", va="center", fontsize=8, color=GREY)
    pitch.scatter(x, y, s=120 + xg * 900, ax=ax, color=ORANGE, edgecolor="white", zorder=5)
    return fig


def calculator_tab() -> None:
    model = load_model()
    left, right = st.columns([1, 1.15], gap="large")
    with left:
        st.subheader("Shot")
        c1, c2 = st.columns(2)
        depth = c1.slider(
            "Distance from the goal line (yards)",
            0.0,
            60.0,
            12.0,
            0.5,
            help="The penalty spot is 12 yards out, the edge of the box 18 yards.",
        )
        offset = c2.slider(
            "Offset from the centre of the goal (yards)",
            -40.0,
            40.0,
            0.0,
            0.5,
            help="0 = in line with the middle of the goal. The posts are at ±4 yards, "
            "the six-yard box at ±10 and the penalty box at ±22.",
        )
        x, y = GOAL_X - depth, GOAL_Y + offset
        situation = st.radio(
            "Situation", ["Open play", "Direct free kick", "Penalty"], horizontal=True
        )
        is_fk = situation == "Direct free kick"
        set_piece = situation != "Open play"
        c1, c2 = st.columns(2)
        body = c1.selectbox("Body part", list(BODY), disabled=set_piece)
        technique = c2.selectbox("Technique", TECHNIQUE, disabled=set_piece)

        st.subheader("Chance creation")
        if set_piece:
            st.caption("Fixed for set pieces: no assist, no previous action, no pressure.")
        c1, c2 = st.columns(2)
        pattern = c1.selectbox("Play pattern", list(PLAY_PATTERN), disabled=set_piece)
        assist = c2.selectbox("Assist", list(ASSIST), index=1, disabled=set_piece)
        c1, c2 = st.columns(2)
        height = c1.selectbox("Assist height", list(ASSIST_HEIGHT), disabled=set_piece)
        previous = c2.selectbox("Previous action", list(PREVIOUS), disabled=set_piece)
        prev_gap = st.slider(
            "Seconds since the previous action", 0.0, 15.0, 1.5, 0.5, disabled=set_piece
        )
        c1, c2, c3 = st.columns(3)
        under_pressure = c1.checkbox("Under pressure", disabled=set_piece)
        first_time = c2.checkbox("First time", disabled=set_piece)
        one_on_one = c3.checkbox("One-on-one", disabled=set_piece)
        c1, c2, _ = st.columns(3)
        open_goal = c1.checkbox("Open goal", disabled=set_piece)
        aerial_won = c2.checkbox("Aerial duel won", disabled=set_piece)

        st.subheader("Defence (freeze frame)")
        # Free kicks default to a wall at ~9.5 yards (typical values in the training data).
        c1, c2 = st.columns(2)
        n_def_in_cone = c1.slider(
            "Defenders between ball and goal",
            0,
            6,
            3 if is_fk else 1,
            disabled=situation == "Penalty",
        )
        closest_def = c2.slider(
            "Nearest defender (yards)",
            0.0,
            30.0,
            9.5 if is_fk else 2.5,
            0.5,
            disabled=situation == "Penalty",
        )
        c1, c2 = st.columns(2)
        n_within_5 = c1.slider(
            "Defenders within 5 yards", 0, 6, 0 if is_fk else 1, disabled=situation == "Penalty"
        )
        keeper_present = c2.checkbox("Keeper in position", value=True, disabled=set_piece)
        gk_off_line = st.slider(
            "Keeper distance off his line (yards)",
            0.0,
            20.0,
            2.0,
            0.5,
            disabled=not keeper_present or situation == "Penalty",
        )

        if is_fk:
            body, technique, pattern = "Foot", "Normal", "From a free kick"
            assist, previous, prev_gap = "No assist (solo / rebound)", "None", 15.0
            under_pressure = first_time = one_on_one = open_goal = aerial_won = False
            keeper_present = True

    inputs = {
        "x": x,
        "y": y,
        "body_part": BODY[body],
        "technique": technique,
        "shot_type": "Free Kick" if situation == "Direct free kick" else "Open Play",
        "play_pattern": PLAY_PATTERN[pattern],
        "assist_type": ASSIST[assist],
        "assist_height": ASSIST_HEIGHT[height] if ASSIST[assist] != "None" else "None",
        "prev_event": PREVIOUS[previous],
        "prev_gap": prev_gap,
        "under_pressure": under_pressure,
        "first_time": first_time,
        "one_on_one": one_on_one,
        "open_goal": open_goal,
        "aerial_won": aerial_won,
        "n_def_in_cone": n_def_in_cone,
        "closest_def": closest_def,
        "n_within_5": n_within_5,
        "keeper_present": keeper_present,
        "gk_off_line": gk_off_line,
    }
    with right:
        if situation == "Penalty":
            xg = load_penalty_xg()
            inputs.update(x=108.0, y=40.0, keeper_present=True, gk_off_line=0.0)
            note = "Penalties get a constant xG: their conversion rate in the training data."
        else:
            feats = shot_features(inputs)
            xg = float(model.predict(feats.to_numpy(dtype=float))[0])
            note = (
                f"Distance {feats['distance'].iloc[0]:.1f} yards · "
                f"angle {feats['angle'].iloc[0]:.0f}°"
            )
        st.metric(
            "Expected goals (xG)",
            f"{xg:.3f}",
            help="Probability that an average player scores this shot.",
        )
        st.caption(note)
        st.pyplot(draw_shot(inputs, xg), width="stretch")
        plt.close("all")


# --- explorer ----------------------------------------------------------------------------
def plotly_half_pitch() -> go.Figure:
    """Vertical half pitch in StatsBomb coordinates (plot x = pitch y, plot y = pitch x)."""
    line = {"color": "#c8c8c8", "width": 1.5}
    fig = go.Figure()
    shapes = [
        ((0, 60), (80, 120)),  # half pitch
        ((18, 102), (62, 120)),  # penalty box
        ((30, 114), (50, 120)),  # six-yard box
    ]
    for (x0, y0), (x1, y1) in shapes:
        fig.add_shape(type="rect", x0=x0, y0=y0, x1=x1, y1=y1, line=line, layer="below")
    fig.add_shape(
        type="line", x0=36, y0=120.4, x1=44, y1=120.4, line={"color": "#9c9c9c", "width": 4}
    )
    theta = np.linspace(0, 2 * np.pi, 200)
    arc_x, arc_y = 40 + 10 * np.cos(theta), 108 + 10 * np.sin(theta)
    keep = arc_y < 102
    fig.add_trace(
        go.Scatter(
            x=arc_x[keep],
            y=arc_y[keep],
            mode="lines",
            line=line,
            hoverinfo="skip",
            showlegend=False,
        )
    )
    centre = arc_y - 48 > 60
    fig.add_trace(
        go.Scatter(
            x=arc_x[centre],
            y=arc_y[centre] - 48,
            mode="lines",
            line=line,
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.update_xaxes(range=[-1, 81], visible=False)
    fig.update_yaxes(range=[59, 122], visible=False, scaleanchor="x", scaleratio=1)
    fig.update_layout(
        plot_bgcolor="white",
        margin={"l": 0, "r": 0, "t": 10, "b": 0},
        height=560,
        legend={"orientation": "h", "y": -0.02},
    )
    return fig


def shot_map(df: pd.DataFrame) -> go.Figure:
    fig = plotly_half_pitch()
    hover = (
        "<b>%{customdata[0]}</b> (%{customdata[1]})<br>%{customdata[2]}, %{customdata[3]}'"
        "<br>xG %{customdata[4]:.2f} · StatsBomb %{customdata[5]:.2f}<br>%{customdata[6]}"
        "<extra></extra>"
    )
    for is_goal, name, style in [
        (0, "No goal", {"color": "rgba(0,0,0,0)", "line": {"color": GREY, "width": 1.2}}),
        (1, "Goal", {"color": ORANGE, "line": {"color": "white", "width": 1}}),
    ]:
        g = df[df["is_goal"] == is_goal]
        fig.add_trace(
            go.Scatter(
                x=g["y"],
                y=g["x"],
                mode="markers",
                name=name,
                marker={"size": 6 + 30 * np.sqrt(g["xg"]), **style},
                customdata=g[
                    ["player", "team", "match", "minute", "xg", "statsbomb_xg", "outcome"]
                ].to_numpy(),
                hovertemplate=hover,
            )
        )
    return fig


def explorer_tab() -> None:
    shots = load_shots()
    c1, c2, c3 = st.columns([1, 2, 2])
    side = c1.radio("Team", ["Arsenal", "Opponents", "Both"])
    df = shots if side == "Both" else shots[shots["side"] == side]
    players = sorted(df["player"].unique(), key=lambda p: -df.loc[df["player"] == p, "xg"].sum())
    chosen = c2.multiselect("Players", players, placeholder="All players")
    matches = ["All matches", *df.sort_values("match_date")["match"].unique()]
    match = c3.selectbox("Match", matches)
    include_pens = c1.checkbox("Include penalties", value=True)
    if chosen:
        df = df[df["player"].isin(chosen)]
    if match != "All matches":
        df = df[df["match"] == match]
    if not include_pens:
        df = df[df["is_penalty"] == 0]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Shots", f"{len(df):,}")
    k2.metric("Goals", int(df["is_goal"].sum()))
    k3.metric("xG", f"{df['xg'].sum():.1f}")
    k4.metric("Goals − xG", f"{df['is_goal'].sum() - df['xg'].sum():+.1f}")

    left, right = st.columns([1.1, 1], gap="large")
    with left:
        st.plotly_chart(shot_map(df), width="stretch")
        st.caption("Marker area grows with xG. Hover a shot for details.")
    with right:
        summary = (
            df.groupby("player")
            .agg(shots=("xg", "size"), goals=("is_goal", "sum"), xg=("xg", "sum"))
            .assign(goals_minus_xg=lambda d: d["goals"] - d["xg"])
            .sort_values("xg", ascending=False)
        )
        st.dataframe(
            summary,
            width="stretch",
            column_config={
                "xg": st.column_config.NumberColumn("xG", format="%.2f"),
                "goals_minus_xg": st.column_config.NumberColumn("G − xG", format="%+.2f"),
            },
        )
        with st.expander("All shots in the selection"):
            st.dataframe(
                df[
                    [
                        "match",
                        "minute",
                        "player",
                        "team",
                        "body_part",
                        "assist_type",
                        "outcome",
                        "xg",
                        "statsbomb_xg",
                    ]
                ].sort_values("xg", ascending=False),
                width="stretch",
                hide_index=True,
            )


# --- layout ------------------------------------------------------------------------------
st.title("Arsenal Invincibles xG")
st.markdown(
    "An xG model trained on 65,000 shots from StatsBomb Open Data (LightGBM, 48 features), "
    "applied out-of-sample to Arsenal's unbeaten 2003-04 Premier League season. "
    "[Code and write-up](https://github.com/PePeNaKeD/arsenal-invincibles-xg)."
)
tab_calc, tab_explore = st.tabs(["xG calculator", "Invincibles shot explorer"])
with tab_calc:
    calculator_tab()
with tab_explore:
    explorer_tab()
st.caption("Data: StatsBomb Open Data.")
