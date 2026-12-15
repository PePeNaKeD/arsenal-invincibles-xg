import numpy as np
import pytest

from xg.arsenal import (
    goal_distribution,
    match_probabilities,
    season_points_distribution,
    tail_probability,
)


def test_goal_distribution_no_shots():
    np.testing.assert_allclose(goal_distribution([]), [1.0])


def test_goal_distribution_is_a_valid_pmf_with_mean_equal_to_xg():
    xg = np.array([0.05, 0.3, 0.76, 0.12, 0.5])
    dist = goal_distribution(xg)
    assert len(dist) == len(xg) + 1
    assert dist.sum() == pytest.approx(1.0)
    assert np.all(dist >= 0)
    assert (np.arange(len(dist)) * dist).sum() == pytest.approx(xg.sum())


def test_goal_distribution_two_shots_exact():
    # P(0) = 0.5 * 0.8, P(1) = 0.5 * 0.2 + 0.5 * 0.8, P(2) = 0.5 * 0.2
    np.testing.assert_allclose(goal_distribution([0.5, 0.2]), [0.4, 0.5, 0.1])


def test_match_probabilities_sum_to_one_and_are_symmetric():
    a, b = [0.1, 0.4, 0.2], [0.3, 0.05]
    p = match_probabilities(a, b)
    q = match_probabilities(b, a)
    assert p["win"] + p["draw"] + p["loss"] == pytest.approx(1.0)
    assert p["win"] == pytest.approx(q["loss"])
    assert p["draw"] == pytest.approx(q["draw"])


def test_match_probabilities_degenerate_cases():
    assert match_probabilities([1.0], [])["win"] == pytest.approx(1.0)
    assert match_probabilities([], [])["draw"] == pytest.approx(1.0)
    assert match_probabilities([0.0], [1.0, 1.0])["loss"] == pytest.approx(1.0)


def test_season_points_distribution():
    certain_win = {"win": 1.0, "draw": 0.0, "loss": 0.0}
    coin = {"win": 0.5, "draw": 0.0, "loss": 0.5}
    dist = season_points_distribution([certain_win, certain_win, coin])
    assert dist.sum() == pytest.approx(1.0)
    assert dist[6] == pytest.approx(0.5)
    assert dist[9] == pytest.approx(0.5)


def test_tail_probability():
    xg = [0.5, 0.2]
    assert tail_probability(xg, 0) == pytest.approx(1.0)
    assert tail_probability(xg, 1) == pytest.approx(0.6)
    assert tail_probability(xg, 2) == pytest.approx(0.1)
    assert tail_probability(xg, 3) == pytest.approx(0.0)
