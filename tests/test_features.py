import json

import numpy as np
import pandas as pd
import pytest

from xg.features import (
    BASELINE_FEATURES,
    FEATURES,
    TARGET,
    build_features,
    freeze_frame_features,
    goal_angle,
    goal_distance,
    in_shooting_cone,
)

PENALTY_SPOT = (108.0, 40.0)


# --- geometry -------------------------------------------------------------------------
def test_distance_from_goal_centre():
    assert goal_distance(120, 40) == pytest.approx(0.0)
    assert goal_distance(*PENALTY_SPOT) == pytest.approx(12.0)
    assert goal_distance(117, 44) == pytest.approx(5.0)  # 3-4-5 triangle


def test_angle_from_penalty_spot():
    # Posts are 4 yards either side of the centre, 12 yards away.
    expected = np.degrees(2 * np.arctan(4 / 12))
    assert goal_angle(*PENALTY_SPOT) == pytest.approx(expected)


def test_angle_is_symmetric_and_bounded():
    y = np.array([10.0, 25.0, 40.0, 55.0, 70.0])
    ang = goal_angle(np.full(5, 100.0), y)
    np.testing.assert_allclose(ang, ang[::-1])
    assert np.all((ang >= 0) & (ang <= 180))
    assert ang.argmax() == 2  # widest view from the centre line


def test_angle_decreases_with_distance_on_centre_line():
    x = np.array([118.0, 110.0, 100.0, 80.0])
    assert np.all(np.diff(goal_angle(x, np.full(4, 40.0))) < 0)


def test_angle_edge_cases():
    assert goal_angle(120, 20) == pytest.approx(0.0)  # on the goal line, wide of the post
    assert goal_angle(120, 40) == pytest.approx(180.0)  # on the line, between the posts
    assert goal_angle(120, 36) == pytest.approx(0.0)  # exactly on a post: defined as 0


def test_shooting_cone():
    sx, sy = PENALTY_SPOT
    inside = in_shooting_cone(np.array([115.0, 119.0]), np.array([40.0, 43.0]), sx, sy)
    outside = in_shooting_cone(np.array([115.0, 105.0]), np.array([30.0, 40.0]), sx, sy)
    assert inside.all()
    assert not outside.any()


# --- freeze frame ---------------------------------------------------------------------
def _frame(*players):
    return json.dumps([list(p) for p in players])


def test_empty_freeze_frame_defaults():
    out = freeze_frame_features(108, 40, "[]")
    assert out["has_freeze_frame"] == 0
    assert out["n_def_in_cone"] == 0
    assert np.isnan(out["gk_dist_to_goal"])
    assert out["closest_def_dist"] == 30.0


def test_freeze_frame_counts_only_opponents():
    frame = _frame(
        (119.0, 40.0, 0, 1),  # opposing goalkeeper on the line
        (112.0, 40.0, 0, 0),  # defender in the cone, 4 yards away
        (109.0, 44.0, 0, 0),  # defender outside the cone, ~4.1 yards away
        (114.0, 41.0, 1, 0),  # teammate in the cone: ignored
        (90.0, 20.0, 0, 0),  # defender far away
    )
    out = freeze_frame_features(*PENALTY_SPOT, frame)
    assert out["has_freeze_frame"] == 1
    assert out["n_def_in_cone"] == 1
    assert out["gk_in_cone"] == 1
    assert out["gk_dist_to_goal"] == pytest.approx(1.0)
    assert out["gk_dist_to_shot"] == pytest.approx(11.0)
    assert out["closest_def_dist"] == pytest.approx(4.0)
    assert out["n_def_within_5y"] == 2


# --- full feature matrix --------------------------------------------------------------
def _shots(**overrides):
    base = {
        "x": [108.0, 100.0, 115.0],
        "y": [40.0, 30.0, 38.0],
        "under_pressure": [False, True, False],
        "first_time": [True, False, False],
        "one_on_one": [False, False, True],
        "open_goal": [False, False, False],
        "aerial_won": [False, False, False],
        "follows_dribble": [False, False, False],
        "prev_event_gap": [0.5, None, 2.0],
        "body_part": ["Right Foot", "Head", "Left Foot"],
        "technique": ["Normal", "Normal", "Volley"],
        "shot_type": ["Penalty", "Open Play", "Open Play"],
        "play_pattern": ["Regular Play", "From Corner", "From Counter"],
        "assist_type": ["None", "Corner", "Through Ball"],
        "assist_height": ["None", "High Pass", "Ground Pass"],
        "prev_event_type": ["None", "Interception", "Carry"],
        "freeze_frame": ["[]", _frame((119, 40, 0, 1)), _frame((116, 39, 0, 0))],
        "outcome": ["Goal", "Saved", "Goal"],
    }
    base.update(overrides)
    return pd.DataFrame(base)


def test_build_features_columns_and_target():
    feats = build_features(_shots())
    assert list(feats.columns) == FEATURES + [TARGET, "is_penalty"]
    assert feats[TARGET].tolist() == [1, 0, 1]
    assert feats["is_penalty"].tolist() == [1, 0, 0]


def test_build_features_one_hot_encoding():
    feats = build_features(_shots())
    assert feats["body_head"].tolist() == [0, 1, 0]
    assert feats["tech_volley"].tolist() == [0, 0, 1]
    assert feats["pp_corner"].tolist() == [0, 1, 0]
    assert feats["pp_counter"].tolist() == [0, 0, 1]
    assert feats["assist_through_ball"].tolist() == [0, 0, 1]
    assert feats["assist_high"].tolist() == [0, 1, 0]
    assert feats["prev_carry"].tolist() == [0, 0, 1]
    assert feats["prev_other"].tolist() == [0, 1, 0]  # "Interception" is not a named level
    assert feats["under_pressure"].tolist() == [0, 1, 0]


def test_build_features_has_no_unexpected_missing_values():
    feats = build_features(_shots())
    allowed_nan = {"gk_dist_to_goal", "gk_dist_to_shot"}  # no keeper in frame -> NaN
    nan_cols = set(feats.columns[feats.isna().any()])
    assert nan_cols <= allowed_nan
    assert feats.loc[1, "prev_event_gap"] == 15.0  # missing gap -> capped value


def test_one_hot_groups_are_mutually_exclusive():
    feats = build_features(_shots())
    for prefix in ["body_", "tech_", "pp_", "assist_", "prev_"]:
        cols = [
            c
            for c in FEATURES
            if c.startswith(prefix) and c not in {"assist_high", "assist_low", "prev_event_gap"}
        ]
        assert (feats[cols].sum(axis=1) <= 1).all(), prefix


def test_no_post_shot_leakage():
    leaky = {"outcome", "end_x", "end_y", "end_z", "statsbomb_xg", TARGET}
    assert not leaky & set(FEATURES)
    assert set(BASELINE_FEATURES) <= set(FEATURES)
