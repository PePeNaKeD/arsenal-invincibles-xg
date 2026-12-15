"""SHAP explanations for the LightGBM xG model.

Produces global importance (mean |SHAP|), a beeswarm summary, dependence plots for the two
geometric pillars, and waterfall plots for a few memorable Arsenal 2003-04 shots.
SHAP values are in log-odds units (the model's raw margin).

Usage::

    python -m xg.explain
"""

from __future__ import annotations

import logging

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from matplotlib.colors import LinearSegmentedColormap

from xg.config import ARSENAL_TEAM, MODELS_DIR, PREDICTIONS_FILE, RANDOM_STATE, REPORTS_DIR
from xg.features import FEATURES
from xg.plots import BLUE, GREY, ORANGE, RED, TEXT_2, save, set_style

log = logging.getLogger("xg.explain")

FEATURE_LABELS = {
    "distance": "Distance to goal",
    "angle": "Goal angle",
    "y_centrality": "Distance from centre line",
    "n_def_in_cone": "Defenders in shooting cone",
    "gk_in_cone": "Keeper in shooting cone",
    "gk_dist_to_goal": "Keeper distance from goal",
    "gk_dist_to_shot": "Keeper distance from shooter",
    "closest_def_dist": "Nearest defender distance",
    "n_def_within_5y": "Defenders within 5 yards",
    "body_head": "Header",
    "first_time": "First-time shot",
    "one_on_one": "One-on-one",
    "open_goal": "Open goal",
    "under_pressure": "Under pressure",
    "assist_through_ball": "Assist: through ball",
    "assist_cross": "Assist: cross",
    "assist_cut_back": "Assist: cut-back",
    "assist_high": "Assist: high pass",
    "direct_free_kick": "Direct free kick",
    "pp_counter": "Counter-attack",
    "pp_corner": "From a corner",
    "prev_carry": "Previous action: carry",
    "prev_pass": "Previous action: pass",
    "prev_recovery": "Previous action: ball recovery",
    "prev_event_gap": "Seconds since previous action",
    "tech_volley": "Volley",
    "tech_half_volley": "Half volley",
    "tech_lob": "Lob",
}
SHAP_CMAP = LinearSegmentedColormap.from_list("shap_blue_red", [BLUE, "#d9d9d9", RED])


def label(feature: str) -> str:
    return FEATURE_LABELS.get(feature, feature.replace("_", " ").capitalize())


def explainer_and_values(model, X: pd.DataFrame) -> shap.Explanation:
    explainer = shap.TreeExplainer(model)
    sv = explainer(X)
    if sv.values.ndim == 3:  # some versions return one slice per class
        sv = sv[:, :, 1]
    sv.feature_names = [label(f) for f in X.columns]
    return sv


def plot_importance(sv: shap.Explanation, top: int = 15):
    imp = pd.Series(np.abs(sv.values).mean(0), index=sv.feature_names).nlargest(top)[::-1]
    fig, ax = plt.subplots(figsize=(7, 5.2))
    ax.barh(imp.index, imp.values, color=BLUE, height=0.6)
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="Mean |SHAP value| (log-odds)", title="What drives the xG model")
    for i, v in enumerate(imp.values):
        ax.text(v + 0.005, i, f"{v:.2f}", va="center", fontsize=8, color=TEXT_2)
    return save(fig, "shap_importance"), imp[::-1]


def plot_beeswarm(sv: shap.Explanation, top: int = 15):
    shap.plots.beeswarm(sv, max_display=top, show=False, color=SHAP_CMAP, plot_size=(8, 6))
    fig = plt.gcf()
    fig.axes[0].set_title("SHAP summary (each dot is a shot)", loc="left", fontweight="bold")
    fig.axes[0].set_xlabel("SHAP value (impact on log-odds of scoring)")
    return save(fig, "shap_beeswarm")


def plot_dependence(sv: shap.Explanation, X: pd.DataFrame):
    head = X["body_head"].to_numpy() == 1
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, feat, xlabel in [
        (axes[0], "distance", "Distance to goal centre (yards)"),
        (axes[1], "angle", "Angle subtended by the posts (degrees)"),
    ]:
        j = list(X.columns).index(feat)
        for mask, color, name in [(~head, BLUE, "Foot / other"), (head, ORANGE, "Header")]:
            ax.scatter(
                X[feat].to_numpy()[mask],
                sv.values[mask, j],
                s=4,
                alpha=0.35,
                color=color,
                label=name,
                rasterized=True,
            )
        ax.axhline(0, color=GREY, lw=1)
        ax.set(xlabel=xlabel, ylabel="SHAP value (log-odds)")
    axes[0].set_xlim(0, 45)
    axes[0].set_title("Every extra yard costs xG, fastest close to goal")
    axes[1].set_title("A wider view of the goal adds xG")
    leg = axes[0].legend(markerscale=4)
    for h in leg.legend_handles:
        h.set_alpha(1)
    fig.tight_layout()
    return save(fig, "shap_dependence")


def plot_waterfall(sv: shap.Explanation, i: int, title: str, name: str):
    shap.plots.waterfall(sv[i], max_display=10, show=False)
    fig = plt.gcf()
    fig.set_size_inches(8, 5.2)
    fig.axes[0].set_title(title, loc="left", fontsize=11, fontweight="bold")
    return save(fig, name)


def _describe(row: pd.Series) -> str:
    opponent = row["away_team"] if row["home_team"] == ARSENAL_TEAM else row["home_team"]
    return f"{row['player']} vs {opponent}, {row['match_date']:%d %b %Y}, {int(row['minute'])}'"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    set_style()
    bundle = joblib.load(MODELS_DIR / "xg_models.joblib")
    model = bundle["models"]["lgbm"]
    preds = pd.read_parquet(PREDICTIONS_FILE)
    preds["match_date"] = pd.to_datetime(preds["match_date"])

    # Global explanations on a sample of the training pool.
    train = preds[preds["in_train"] & (preds["is_penalty"] == 0)]
    sample = train.sample(n=min(15_000, len(train)), random_state=RANDOM_STATE)
    sv = explainer_and_values(model, sample[FEATURES])
    _, importance = plot_importance(sv)
    plot_beeswarm(sv)
    plot_dependence(sv, sample[FEATURES])
    importance.rename("mean_abs_shap").to_csv(REPORTS_DIR / "shap_importance.csv")
    log.info("top features:\n%s", importance.head(10).round(3).to_string())

    # Local explanations: memorable Arsenal 2003-04 shots.
    ars = preds[
        (preds["competition_id"] == 2)
        & (preds["season_id"] == 44)
        & (preds["team"].astype(str) == ARSENAL_TEAM)
        & (preds["is_penalty"] == 0)
    ].reset_index(drop=True)
    sv_ars = explainer_and_values(model, ars[FEATURES])
    goals = ars[ars["is_goal"] == 1]
    misses = ars[ars["is_goal"] == 0]
    henry = goals[goals["player"].astype(str) == "Thierry Henry"]
    examples = {
        "shap_example_henry_hardest_goal": henry["xg_lgbm"].idxmin(),
        "shap_example_henry_easiest_goal": henry["xg_lgbm"].idxmax(),
        "shap_example_biggest_miss": misses["xg_lgbm"].idxmax(),
    }
    for name, i in examples.items():
        row = ars.loc[i]
        outcome = "GOAL" if row["is_goal"] else str(row["outcome"])
        title = f"{_describe(row)}: xG {row['xg_lgbm']:.2f} ({outcome})"
        plot_waterfall(sv_ars, i, title, name)
        log.info("%s -> %s", name, title)


if __name__ == "__main__":
    main()
