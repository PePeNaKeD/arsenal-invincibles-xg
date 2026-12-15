import numpy as np
import pandas as pd
import pytest

from xg.train import paired_bootstrap, reliability, score, split_population


def test_split_population_holds_out_invincibles_and_penalties():
    df = pd.DataFrame(
        {
            "competition_id": [2, 2, 2, 11, 11, 37],
            "season_id": [44, 44, 27, 1, 1, 90],
            "gender": ["male", "male", "male", "male", "male", "female"],
            "is_penalty": [0, 1, 0, 0, 1, 0],
        }
    )
    split = split_population(df)
    # Training: men's, non-penalty, not PL 2003-04 -> rows 2 and 3.
    assert len(split.train) == 2
    assert set(split.train["season_id"]) == {27, 1}
    # Holdout: PL 2003-04 non-penalty shots only.
    assert len(split.holdout) == 1
    assert split.holdout["season_id"].iloc[0] == 44


def test_score_perfect_and_constant_predictions():
    y = np.array([0, 0, 1, 1])
    perfect = score(y, np.array([0.0, 0.0, 1.0, 1.0]))
    assert perfect["roc_auc"] == 1.0
    assert perfect["brier"] == pytest.approx(0.0, abs=1e-9)
    const = score(y, np.full(4, 0.5))
    assert const["log_loss"] == pytest.approx(np.log(2))
    assert const["xg_sum"] == 2.0 and const["goals"] == 2


def test_paired_bootstrap_identical_models_have_zero_difference():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.01, 0.9, 500)
    y = (rng.uniform(size=500) < p).astype(int)
    groups = np.repeat(np.arange(50), 10)
    res = paired_bootstrap(y, p, p, groups, n_boot=200)
    for metric in ("log_loss", "brier"):
        assert res[metric]["diff"] == pytest.approx(0.0)
        assert res[metric]["ci95_low"] == pytest.approx(0.0)
        assert res[metric]["ci95_high"] == pytest.approx(0.0)


def test_paired_bootstrap_detects_the_better_model():
    rng = np.random.default_rng(1)
    p_true = rng.uniform(0.02, 0.8, 4000)
    y = (rng.uniform(size=4000) < p_true).astype(int)
    groups = np.repeat(np.arange(400), 10)
    res = paired_bootstrap(y, p_true, np.full(4000, y.mean()), groups, n_boot=300)
    assert res["log_loss"]["ci95_high"] < 0  # the true probabilities beat a constant


def test_reliability_bins():
    y = np.array([0, 1, 0, 0, 1, 1])
    p = np.array([0.1, 0.1, 0.1, 0.9, 0.9, 0.9])
    pred, obs, n = reliability(y, p, edges=[0, 0.5, 1], min_count=1)
    np.testing.assert_allclose(pred, [0.1, 0.9])
    np.testing.assert_allclose(obs, [1 / 3, 2 / 3])
    np.testing.assert_array_equal(n, [3, 3])
