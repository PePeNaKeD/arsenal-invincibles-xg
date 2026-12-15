"""Feature engineering for the xG model.

Every feature is known *before* the ball is struck: shot geometry, how the chance was
created, and the positions of the players in the StatsBomb freeze frame. Post-shot
information (end location, outcome, StatsBomb's own xG) is never used as an input.

Usage::

    python -m xg.features   # data/raw/shots.parquet -> data/processed/shots_features.parquet
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from xg.config import (
    FEATURES_FILE,
    GOAL_X,
    GOAL_Y,
    POST_LEFT_Y,
    POST_RIGHT_Y,
    PROCESSED_DIR,
    SHOTS_FILE,
)

log = logging.getLogger("xg.features")

# --- one-hot encodings (the omitted level is the reference category) --------------------
BODY_PART = {"Head": "body_head", "Other": "body_other"}  # reference: foot
TECHNIQUE = {
    "Volley": "tech_volley",
    "Half Volley": "tech_half_volley",
    "Lob": "tech_lob",
    "Overhead Kick": "tech_overhead",
    "Diving Header": "tech_diving_header",
    "Backheel": "tech_backheel",
}  # reference: normal
SHOT_TYPE = {"Free Kick": "direct_free_kick", "Corner": "direct_corner"}  # ref: open play
PLAY_PATTERN = {
    "From Counter": "pp_counter",
    "From Corner": "pp_corner",
    "From Free Kick": "pp_free_kick",
    "From Throw In": "pp_throw_in",
    "From Goal Kick": "pp_goal_kick",
    "From Keeper": "pp_keeper",
}  # reference: regular play / other
ASSIST_TYPE = {
    "Pass": "assist_pass",
    "Through Ball": "assist_through_ball",
    "Cross": "assist_cross",
    "Cut Back": "assist_cut_back",
    "Corner": "assist_corner",
    "Free Kick": "assist_free_kick",
    "Throw-in": "assist_throw_in",
}  # reference: no assist (solo action, rebound, ...)
ASSIST_HEIGHT = {"High Pass": "assist_high", "Low Pass": "assist_low"}  # ref: ground / none
PREV_EVENT = {
    "Carry": "prev_carry",
    "Pass": "prev_pass",
    "Ball Recovery": "prev_recovery",
    "Dribble": "prev_dribble",
    "Shot": "prev_shot",  # i.e. a rebound
}  # reference: none; any other action -> prev_other
BOOLEAN = [
    "under_pressure",
    "first_time",
    "one_on_one",
    "open_goal",
    "aerial_won",
    "follows_dribble",
]

GEOMETRY = ["distance", "angle", "y_centrality"]
FREEZE_FRAME = [
    "has_freeze_frame",
    "n_def_in_cone",
    "gk_in_cone",
    "gk_dist_to_goal",
    "gk_dist_to_shot",
    "closest_def_dist",
    "n_def_within_5y",
]
CONTEXT = ["prev_event_gap"]

FEATURES = (
    GEOMETRY
    + FREEZE_FRAME
    + BOOLEAN
    + CONTEXT
    + list(BODY_PART.values())
    + list(TECHNIQUE.values())
    + list(SHOT_TYPE.values())
    + list(PLAY_PATTERN.values())
    + list(ASSIST_TYPE.values())
    + list(ASSIST_HEIGHT.values())
    + list(PREV_EVENT.values())
    + ["prev_other"]
)
BASELINE_FEATURES = ["distance", "angle"]
TARGET = "is_goal"

# Columns carried over from the raw table for analysis / plots (not model inputs).
META = [
    "shot_id",
    "match_id",
    "match_date",
    "competition",
    "season",
    "competition_id",
    "season_id",
    "gender",
    "team",
    "player",
    "player_id",
    "period",
    "minute",
    "x",
    "y",
    "shot_type",
    "body_part",
    "play_pattern",
    "assist_type",
    "outcome",
    "end_x",
    "end_y",
    "statsbomb_xg",
    "home_team",
    "away_team",
]

_MAX_DIST = 30.0  # cap for "distance to nearest defender" when nobody is around
_MAX_GAP = 15.0  # seconds; matches xg.ingest._MAX_PREV_GAP


# --- geometry -------------------------------------------------------------------------
def goal_distance(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Euclidean distance (yards) from the shot location to the centre of the goal."""
    return np.hypot(GOAL_X - np.asarray(x, float), GOAL_Y - np.asarray(y, float))


def goal_angle(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Angle (degrees) subtended by the two posts as seen from the shot location.

    0 deg means the goal mouth is invisible (on the goal line, outside the posts);
    180 deg means the shot is taken on the goal line between the posts.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    a = np.stack([GOAL_X - x, POST_LEFT_Y - y], axis=-1)
    b = np.stack([GOAL_X - x, POST_RIGHT_Y - y], axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
        ang = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
    # A shot taken exactly on a post has an undefined angle (zero-length vector).
    return np.nan_to_num(ang, nan=0.0)


def in_shooting_cone(px: np.ndarray, py: np.ndarray, sx: float, sy: float) -> np.ndarray:
    """Whether points (px, py) lie inside the triangle shot -> left post -> right post."""
    px = np.asarray(px, float)
    py = np.asarray(py, float)
    tri = [(sx, sy), (GOAL_X, POST_LEFT_Y), (GOAL_X, POST_RIGHT_Y)]

    def cross(p1: tuple[float, float], p2: tuple[float, float]) -> np.ndarray:
        return (px - p2[0]) * (p1[1] - p2[1]) - (p1[0] - p2[0]) * (py - p2[1])

    d1, d2, d3 = cross(tri[0], tri[1]), cross(tri[1], tri[2]), cross(tri[2], tri[0])
    has_neg = (d1 < 0) | (d2 < 0) | (d3 < 0)
    has_pos = (d1 > 0) | (d2 > 0) | (d3 > 0)
    return ~(has_neg & has_pos)


# --- freeze frame ----------------------------------------------------------------------
def freeze_frame_features(sx: float, sy: float, frame_json: str) -> dict[str, float]:
    """Summarise a freeze frame (JSON ``[[x, y, teammate, goalkeeper], ...]``)."""
    frame = np.asarray(json.loads(frame_json) if frame_json else [], dtype=float)
    out = {
        "has_freeze_frame": float(len(frame) > 0),
        "n_def_in_cone": 0.0,
        "gk_in_cone": 0.0,
        "gk_dist_to_goal": np.nan,
        "gk_dist_to_shot": np.nan,
        "closest_def_dist": _MAX_DIST,
        "n_def_within_5y": 0.0,
    }
    if frame.size == 0:
        return out
    frame = frame.reshape(-1, 4)
    opponents = frame[frame[:, 2] == 0]
    keeper = opponents[opponents[:, 3] == 1]
    outfield = opponents[opponents[:, 3] == 0]

    if len(outfield):
        cone = in_shooting_cone(outfield[:, 0], outfield[:, 1], sx, sy)
        dist = np.hypot(outfield[:, 0] - sx, outfield[:, 1] - sy)
        out["n_def_in_cone"] = float(cone.sum())
        out["closest_def_dist"] = float(min(dist.min(), _MAX_DIST))
        out["n_def_within_5y"] = float((dist <= 5).sum())
    if len(keeper):
        gx, gy = keeper[0, 0], keeper[0, 1]
        out["gk_in_cone"] = float(in_shooting_cone(gx, gy, sx, sy))
        out["gk_dist_to_goal"] = float(np.hypot(GOAL_X - gx, GOAL_Y - gy))
        out["gk_dist_to_shot"] = float(np.hypot(gx - sx, gy - sy))
    return out


def _one_hot(series: pd.Series, mapping: dict[str, str]) -> pd.DataFrame:
    values = series.astype("object")
    return pd.DataFrame(
        {col: (values == level).astype("int8") for level, col in mapping.items()},
        index=series.index,
    )


def build_features(shots: pd.DataFrame) -> pd.DataFrame:
    """Build the model matrix (``FEATURES``) and the target from a raw shots table."""
    x = shots["x"].to_numpy(float)
    y = shots["y"].to_numpy(float)
    geo = pd.DataFrame(
        {
            "distance": goal_distance(x, y),
            "angle": goal_angle(x, y),
            "y_centrality": np.abs(y - GOAL_Y),
        },
        index=shots.index,
    )
    ff = pd.DataFrame.from_records(
        [
            freeze_frame_features(sx, sy, f)
            for sx, sy, f in zip(x, y, shots["freeze_frame"], strict=True)
        ],
        index=shots.index,
    )
    flags = shots[BOOLEAN].astype("int8")
    gap = shots["prev_event_gap"].astype(float).fillna(_MAX_GAP).rename("prev_event_gap")

    prev = shots["prev_event_type"].astype("object")
    prev_other = (~prev.isin(list(PREV_EVENT) + ["None"]) & prev.notna()).astype("int8")

    feats = pd.concat(
        [
            geo,
            ff,
            flags,
            gap,
            _one_hot(shots["body_part"], BODY_PART),
            _one_hot(shots["technique"], TECHNIQUE),
            _one_hot(shots["shot_type"], SHOT_TYPE),
            _one_hot(shots["play_pattern"], PLAY_PATTERN),
            _one_hot(shots["assist_type"], ASSIST_TYPE),
            _one_hot(shots["assist_height"], ASSIST_HEIGHT),
            _one_hot(shots["prev_event_type"], PREV_EVENT),
            prev_other.rename("prev_other"),
        ],
        axis=1,
    )[FEATURES]
    float_cols = GEOMETRY + FREEZE_FRAME + CONTEXT
    feats[float_cols] = feats[float_cols].astype("float32")
    feats[TARGET] = (shots["outcome"].astype("object") == "Goal").astype("int8")
    feats["is_penalty"] = (shots["shot_type"].astype("object") == "Penalty").astype("int8")
    return feats


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    shots = pd.read_parquet(SHOTS_FILE)
    feats = build_features(shots)
    meta = shots[[c for c in META if c in shots]]
    out = pd.concat([meta, feats], axis=1)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(FEATURES_FILE, index=False)
    log.info(
        "%d shots, %d features, goal rate %.3f -> %s",
        len(out),
        len(FEATURES),
        out[TARGET].mean(),
        FEATURES_FILE,
    )


if __name__ == "__main__":
    main()
