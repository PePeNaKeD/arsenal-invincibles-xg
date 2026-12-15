"""The Invincibles through the lens of xG: Arsenal, Premier League 2003-04.

The 2003-04 season is held out from training, so every xG value here is out-of-sample.

* Player table: goals vs xG, non-penalty over/under-performance and how likely it was
  (exact Poisson-binomial tail probability given each shot's xG).
* Shot maps for the main attackers.
* Cumulative goals vs xG, for and against.
* Exact season simulation: each match's score distribution is derived from the xG of
  every shot, then 38 matches are combined into a distribution of season points and the
  probability of going unbeaten.

Usage::

    python -m xg.arsenal
"""

from __future__ import annotations

import json
import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from xg.config import (
    ARSENAL_COMPETITION_ID,
    ARSENAL_SEASON_ID,
    ARSENAL_TEAM,
    MATCHES_FILE,
    PREDICTIONS_FILE,
    REPORTS_DIR,
)
from xg.plots import BLUE, GREY, LIGHT_GREY, ORANGE, TEXT, TEXT_2, save, set_style

log = logging.getLogger("xg.arsenal")

XG = "xg_lgbm"
SHORT_NAMES = {
    "Thierry Henry": "Henry",
    "Robert Pirès": "Pires",
    "Dennis Bergkamp": "Bergkamp",
    "Fredrik Ljungberg": "Ljungberg",
    "Gilberto Aparecido da Silva": "Gilberto Silva",
    "Sylvain Wiltord": "Wiltord",
    "Patrick Vieira": "Vieira",
    "Eduardo César Daude Gaspar": "Edu",
    "José Antonio Reyes Calderón": "Reyes",
    "Nwankwo Christian Kanu": "Kanu",
    "Sulzeer Jeremiah ''Sol' Campbell": "Campbell",
    "Kolo Habib Touré": "Touré",
    "Martin Keown": "Keown",
    "Laureano Bisan-Etame Mayer": "Lauren",
    "Ray Parlour": "Parlour",
    "David Bentley": "Bentley",
    "Jérémie Aliadière": "Aliadière",
    "Gaël Clichy": "Clichy",
    "Ashley Cole": "Cole",
}
FEATURED = ["Thierry Henry", "Robert Pirès", "Dennis Bergkamp", "Fredrik Ljungberg"]


# --- probability helpers (pure functions, unit-tested) --------------------------------------
def goal_distribution(xg: np.ndarray) -> np.ndarray:
    """Exact distribution of goals scored from independent shots (Poisson-binomial).

    ``out[k]`` is the probability of scoring exactly ``k`` goals.
    """
    dist = np.array([1.0])
    for p in np.asarray(xg, float):
        dist = np.convolve(dist, [1.0 - p, p])
    return dist


def match_probabilities(xg_for: np.ndarray, xg_against: np.ndarray) -> dict[str, float]:
    """Win / draw / loss probabilities implied by both teams' shot xG."""
    joint = np.outer(goal_distribution(xg_for), goal_distribution(xg_against))
    return {
        "win": float(np.tril(joint, -1).sum()),
        "draw": float(np.trace(joint)),
        "loss": float(np.triu(joint, 1).sum()),
    }


def season_points_distribution(matches: list[dict[str, float]]) -> np.ndarray:
    """Exact distribution of season points from per-match W/D/L probabilities."""
    dist = np.array([1.0])
    for m in matches:
        dist = np.convolve(dist, [m["loss"], m["draw"], 0.0, m["win"]])
    return dist


def tail_probability(xg: np.ndarray, goals: int) -> float:
    """P(scoring at least ``goals``) given the xG of each shot."""
    return float(goal_distribution(xg)[int(goals) :].sum())


# --- data -----------------------------------------------------------------------------------
def load_season() -> tuple[pd.DataFrame, pd.DataFrame]:
    preds = pd.read_parquet(PREDICTIONS_FILE)
    season = preds[
        (preds["competition_id"] == ARSENAL_COMPETITION_ID)
        & (preds["season_id"] == ARSENAL_SEASON_ID)
    ].copy()
    season["team"] = season["team"].astype(str)
    season["player"] = season["player"].astype(str)
    season["is_arsenal"] = season["team"] == ARSENAL_TEAM

    matches = pd.read_parquet(MATCHES_FILE)
    matches = matches[matches["match_id"].isin(season["match_id"].unique())].copy()
    home = matches["home_team"].astype(str) == ARSENAL_TEAM
    matches["venue"] = np.where(home, "H", "A")
    matches["opponent"] = np.where(home, matches["away_team"], matches["home_team"])
    matches["gf"] = np.where(home, matches["home_score"], matches["away_score"])
    matches["ga"] = np.where(home, matches["away_score"], matches["home_score"])
    matches = matches.sort_values("match_date").reset_index(drop=True)
    return season, matches


def player_table(shots: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for player, g in shots.groupby("player"):
        npg = g[g["is_penalty"] == 0]
        np_goals = int(npg["is_goal"].sum())
        rows.append(
            {
                "player": SHORT_NAMES.get(player, player),
                "shots": len(g),
                "goals": int(g["is_goal"].sum()),
                "xg": float(g[XG].sum()),
                "np_shots": len(npg),
                "np_goals": np_goals,
                "npxg": float(npg[XG].sum()),
                "npxg_statsbomb": float(npg["statsbomb_xg"].sum()),
                "np_goals_minus_xg": float(np_goals - npg[XG].sum()),
                "npxg_per_shot": float(npg[XG].mean()) if len(npg) else np.nan,
                "p_at_least_np_goals": tail_probability(npg[XG].to_numpy(), np_goals),
            }
        )
    return pd.DataFrame(rows).sort_values(["goals", "xg"], ascending=False).reset_index(drop=True)


SHOT_EXPORT_COLUMNS = [
    "match_date",
    "home_team",
    "away_team",
    "team",
    "player",
    "minute",
    "x",
    "y",
    "body_part",
    "shot_type",
    "play_pattern",
    "assist_type",
    "outcome",
    "is_goal",
    "is_penalty",
    XG,
    "statsbomb_xg",
]


def export_shots(season: pd.DataFrame) -> None:
    """Small derived table (~930 rows) used by the Streamlit app."""
    out = season[SHOT_EXPORT_COLUMNS].copy()
    out["player"] = out["player"].map(lambda p: SHORT_NAMES.get(p, p))
    out = out.rename(columns={XG: "xg"}).sort_values(["match_date", "minute"])
    out.to_csv(REPORTS_DIR / "arsenal_0304_shots.csv", index=False, float_format="%.4f")


# --- figures --------------------------------------------------------------------------------
def plot_goals_vs_xg(table: pd.DataFrame, min_shots: int = 15):
    t = table[table["np_shots"] >= min_shots].sort_values("np_goals")
    fig, ax = plt.subplots(figsize=(8, 5))
    y = np.arange(len(t))
    ax.hlines(y, t["npxg"], t["np_goals"], color=LIGHT_GREY, lw=3, zorder=1)
    ax.scatter(
        t["npxg"],
        y,
        s=70,
        facecolor="white",
        edgecolor=BLUE,
        lw=2,
        zorder=2,
        label="Non-penalty xG",
    )
    ax.scatter(
        t["np_goals"],
        y,
        s=70,
        color=ORANGE,
        edgecolor="white",
        lw=1,
        zorder=3,
        label="Non-penalty goals",
    )
    ax.set_yticks(y, t["player"])
    ax.grid(axis="y", visible=False)
    xmax = max(t["np_goals"].max(), t["npxg"].max())
    for yi, (_, r) in zip(y, t.iterrows(), strict=True):
        diff = r["np_goals_minus_xg"]
        ax.text(
            xmax + 3.2,
            yi,
            f"{diff:+.1f}",
            va="center",
            ha="right",
            fontsize=9,
            color=TEXT if abs(diff) >= 2 else TEXT_2,
        )
    ax.text(xmax + 3.2, len(t) - 0.4, "G − xG", ha="right", fontsize=9, color=TEXT_2)
    ax.set_xlim(0, xmax + 3.6)
    ax.set(xlabel="Goals", title=f"Arsenal 2003-04: non-penalty goals vs xG (≥ {min_shots} shots)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    return save(fig, "arsenal_goals_vs_xg")


def plot_player_shotmaps(shots: pd.DataFrame, table: pd.DataFrame):
    from mplsoccer import VerticalPitch

    pitch = VerticalPitch(
        pitch_type="statsbomb",
        half=True,
        pad_bottom=-10,
        line_color="#c8c8c8",
        line_zorder=2,
        linewidth=1,
    )
    fig, axes = pitch.draw(nrows=2, ncols=2, figsize=(11, 10))
    for ax, player in zip(axes.ravel(), FEATURED, strict=True):
        g = shots[(shots["player"] == player) & (shots["is_penalty"] == 0)]
        miss, goal = g[g["is_goal"] == 0], g[g["is_goal"] == 1]
        pitch.scatter(
            miss["x"],
            miss["y"],
            s=miss[XG] * 500 + 15,
            ax=ax,
            facecolor="none",
            edgecolor=GREY,
            linewidth=1,
        )
        pitch.scatter(
            goal["x"],
            goal["y"],
            s=goal[XG] * 500 + 15,
            ax=ax,
            color=ORANGE,
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        row = table[table["player"] == SHORT_NAMES[player]].iloc[0]
        ax.set_title(
            f"{SHORT_NAMES[player]}: {row['np_goals']} goals from {row['npxg']:.1f} xG "
            f"({row['np_shots']} shots)",
            loc="left",
            fontsize=11,
            fontweight="bold",
        )
    handles = [
        plt.scatter([], [], s=80, color=ORANGE, edgecolor="white", label="Goal"),
        plt.scatter([], [], s=80, facecolor="none", edgecolor=GREY, label="No goal"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=2,
        frameon=False,
        title="Non-penalty shots, marker area proportional to xG",
    )
    return save(fig, "arsenal_shotmaps_players")


def plot_cumulative(per_match: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9, 4.6))
    n = np.arange(1, len(per_match) + 1)
    series = [
        ("gf_shots", "Goals scored", BLUE, 2.2, 1.0),
        ("xg_for", "xG for", BLUE, 2.2, 0.45),
        ("ga_shots", "Goals conceded", ORANGE, 2.2, 1.0),
        ("xg_against", "xG against", ORANGE, 2.2, 0.45),
    ]
    for col, name, color, lw, alpha in series:
        cum = per_match[col].cumsum()
        ax.plot(n, cum, color=color, lw=lw, alpha=alpha)
        ax.text(
            n[-1] + 0.4,
            cum.iloc[-1],
            f"{name}: {cum.iloc[-1]:.0f}",
            va="center",
            fontsize=9,
            color=TEXT,
        )
    ax.set_xlim(1, len(per_match) + 8)
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30, 35, len(per_match)])
    ax.spines["bottom"].set_bounds(1, len(per_match))
    ax.set(
        xlabel="Match",
        ylabel="Cumulative total",
        title="Goals vs xG across the unbeaten season (goals from shots, own goals excluded)",
    )
    return save(fig, "arsenal_cumulative_xg")


def plot_season_simulation(points: np.ndarray, actual: int, p_unbeaten: float, xpts: float):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    pts = np.arange(len(points))
    mask = points > 1e-5
    ax.bar(pts[mask], points[mask], color=BLUE, width=0.8)
    ax.axvline(actual, color=ORANGE, lw=2)
    p_ge = points[actual:].sum()
    ax.text(
        actual + 0.5,
        points.max() * 0.95,
        f"Actual: {actual} pts\nP(≥ {actual} pts) = {p_ge:.1%}",
        color=TEXT,
        fontsize=9,
        va="top",
    )
    ax.text(
        pts[mask].min(),
        points.max() * 0.95,
        f"Expected points: {xpts:.1f}\n"
        f"P(unbeaten) = {p_unbeaten:.3%} (≈ 1 in {round(1 / p_unbeaten, -3):,.0f})",
        color=TEXT,
        fontsize=9,
        va="top",
    )
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set(
        xlabel="Season points",
        ylabel="Probability",
        title="How lucky were the Invincibles? Season points implied by shot-level xG",
    )
    return save(fig, "arsenal_season_simulation")


# --- main -----------------------------------------------------------------------------------
def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    set_style()
    season, matches = load_season()
    ars = season[season["is_arsenal"]]

    table = player_table(ars)
    table.to_csv(REPORTS_DIR / "arsenal_0304_players.csv", index=False, float_format="%.3f")
    log.info("players:\n%s", table.head(12).round(2).to_string())

    per_match, match_probs = [], []
    for m in matches.itertuples():
        shots = season[season["match_id"] == m.match_id]
        f = shots.loc[shots["is_arsenal"], XG].to_numpy()
        a = shots.loc[~shots["is_arsenal"], XG].to_numpy()
        probs = match_probabilities(f, a)
        match_probs.append(probs)
        result = "W" if m.gf > m.ga else ("D" if m.gf == m.ga else "L")
        per_match.append(
            {
                "date": m.match_date,
                "venue": m.venue,
                "opponent": m.opponent,
                "score": f"{m.gf}-{m.ga}",
                "result": result,
                "gf_shots": int(shots.loc[shots["is_arsenal"], "is_goal"].sum()),
                "ga_shots": int(shots.loc[~shots["is_arsenal"], "is_goal"].sum()),
                "xg_for": float(f.sum()),
                "xg_against": float(a.sum()),
                "p_win": probs["win"],
                "p_draw": probs["draw"],
                "p_loss": probs["loss"],
                "xpts": 3 * probs["win"] + probs["draw"],
            }
        )
    per_match = pd.DataFrame(per_match)
    per_match.to_csv(REPORTS_DIR / "arsenal_0304_matches.csv", index=False, float_format="%.3f")
    export_shots(season)

    points = season_points_distribution(match_probs)
    actual_pts = int((per_match["result"] == "W").sum() * 3 + (per_match["result"] == "D").sum())
    p_unbeaten = float(np.prod(1 - per_match["p_loss"]))
    xpts = float(per_match["xpts"].sum())

    plot_goals_vs_xg(table)
    plot_player_shotmaps(ars, table)
    plot_cumulative(per_match)
    plot_season_simulation(points, actual_pts, p_unbeaten, xpts)

    # Same simulation with StatsBomb's xG, as a robustness check.
    sb_probs = [
        match_probabilities(
            season.loc[(season["match_id"] == mid) & season["is_arsenal"], "statsbomb_xg"],
            season.loc[(season["match_id"] == mid) & ~season["is_arsenal"], "statsbomb_xg"],
        )
        for mid in matches["match_id"]
    ]
    henry = table[table["player"] == "Henry"].iloc[0]
    pires = table[table["player"] == "Pires"].iloc[0]
    summary = {
        "matches": len(per_match),
        "record": per_match["result"].value_counts().to_dict(),
        "points": actual_pts,
        "goals_for_total": int(matches["gf"].sum()),
        "goals_against_total": int(matches["ga"].sum()),
        "goals_for_from_shots": int(per_match["gf_shots"].sum()),
        "goals_against_from_shots": int(per_match["ga_shots"].sum()),
        "shots_for": int(len(ars)),
        "shots_against": int((~season["is_arsenal"]).sum()),
        "xg_for": float(per_match["xg_for"].sum()),
        "xg_against": float(per_match["xg_against"].sum()),
        "npxg_for": float(ars.loc[ars["is_penalty"] == 0, XG].sum()),
        "expected_points": xpts,
        "p_at_least_actual_points": float(points[actual_pts:].sum()),
        "p_unbeaten": p_unbeaten,
        "p_unbeaten_statsbomb_xg": float(np.prod([1 - p["loss"] for p in sb_probs])),
        "expected_points_statsbomb_xg": float(sum(3 * p["win"] + p["draw"] for p in sb_probs)),
        "matches_with_lower_xg_than_opponent": int(
            (per_match["xg_for"] < per_match["xg_against"]).sum()
        ),
        "henry": henry.to_dict(),
        "pires": pires.to_dict(),
    }
    (REPORTS_DIR / "arsenal_0304_summary.json").write_text(
        json.dumps(summary, indent=2, default=float)
    )
    log.info(
        "xG for %.1f / against %.1f | xPts %.1f vs %d | P(unbeaten) %.4f (StatsBomb xG %.4f)",
        summary["xg_for"],
        summary["xg_against"],
        xpts,
        actual_pts,
        p_unbeaten,
        summary["p_unbeaten_statsbomb_xg"],
    )


if __name__ == "__main__":
    main()
