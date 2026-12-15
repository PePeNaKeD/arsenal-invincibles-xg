"""Train, cross-validate and compare xG models.

Models
------
* ``logit_baseline``: logistic regression on distance + angle only (the textbook xG model).
* ``logit_full``: logistic regression on every engineered feature.
* ``lgbm``: LightGBM gradient boosting on every feature, hyper-parameters chosen by a small
  random search.
* ``statsbomb``: StatsBomb's proprietary xG, shipped with the data, used as the benchmark.

Protocol
--------
* Training pool: non-penalty shots from every men's competition in the open data, **except**
  the Premier League 2003-04 season, which is held out entirely and only scored at the end.
* 5-fold ``StratifiedGroupKFold`` grouped by match, so shots from the same match (rebounds,
  set-piece sequences) never sit on both sides of a split.
* Metrics on out-of-fold predictions: log-loss, ROC-AUC, Brier score + calibration curve.
* Penalties get a constant xG equal to the penalty conversion rate in the training pool.

Usage::

    python -m xg.train            # full run (random search + CV + final fit)
    python -m xg.train --n-iter 5 # quicker search
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from xg.config import (
    ARSENAL_COMPETITION_ID,
    ARSENAL_SEASON_ID,
    FEATURES_FILE,
    METRICS_FILE,
    MODELS_DIR,
    PREDICTIONS_FILE,
    RANDOM_STATE,
)
from xg.features import BASELINE_FEATURES, FEATURES, META, TARGET

log = logging.getLogger("xg.train")

MODEL_LABELS = {
    "logit_baseline": "Logistic (distance + angle)",
    "logit_full": "Logistic (all features)",
    "lgbm": "LightGBM (all features)",
    "statsbomb": "StatsBomb xG (reference)",
}

SEARCH_SPACE = {
    "num_leaves": [7, 15, 31, 63],
    "learning_rate": [0.02, 0.03, 0.05],
    "n_estimators": [300, 600, 1000, 1500],
    "min_child_samples": [50, 100, 200, 400],
    "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.5, 0.7, 0.9],
    "reg_lambda": [0.0, 1.0, 5.0, 20.0],
    "monotone": [True, False],
}
# Physically motivated monotone constraints: further / narrower / more crowded => lower xG.
MONOTONE = {"distance": -1, "angle": 1, "n_def_in_cone": -1}


# --- populations ------------------------------------------------------------------------
@dataclass
class Split:
    train: pd.DataFrame
    holdout: pd.DataFrame


def is_invincibles_season(df: pd.DataFrame) -> pd.Series:
    return (df["competition_id"] == ARSENAL_COMPETITION_ID) & (df["season_id"] == ARSENAL_SEASON_ID)


def split_population(df: pd.DataFrame) -> Split:
    """Men's non-penalty shots for training; PL 2003-04 non-penalty shots held out."""
    non_pen = df["is_penalty"] == 0
    male = df["gender"].astype(str) == "male"
    season = is_invincibles_season(df)
    return Split(
        train=df[non_pen & male & ~season].reset_index(drop=True),
        holdout=df[non_pen & season].reset_index(drop=True),
    )


# --- models -----------------------------------------------------------------------------
def make_logit():
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        LogisticRegression(max_iter=5000),
    )


def make_lgbm(params: dict) -> lgb.LGBMClassifier:
    params = dict(params)
    monotone = params.pop("monotone", False)
    constraints = [MONOTONE.get(f, 0) for f in FEATURES] if monotone else None
    return lgb.LGBMClassifier(
        objective="binary",
        subsample_freq=1,
        monotone_constraints=constraints,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
        **params,
    )


def model_specs(lgbm_params: dict) -> dict[str, tuple[list[str], object]]:
    return {
        "logit_baseline": (BASELINE_FEATURES, make_logit()),
        "logit_full": (FEATURES, make_logit()),
        "lgbm": (FEATURES, make_lgbm(lgbm_params)),
    }


# --- metrics ----------------------------------------------------------------------------
def score(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return {
        "log_loss": float(log_loss(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "xg_sum": float(p.sum()),
        "goals": int(np.sum(y)),
    }


def folds(df: pd.DataFrame, n_splits: int, seed: int = RANDOM_STATE):
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(cv.split(df, df[TARGET], groups=df["match_id"]))


def random_search(train: pd.DataFrame, n_iter: int, seed: int = RANDOM_STATE) -> dict:
    """Pick LightGBM hyper-parameters by grouped 3-fold CV log-loss."""
    rng = np.random.default_rng(seed)
    splits = folds(train, 3, seed=seed + 1)  # different folds from the evaluation CV
    X, y = train[FEATURES], train[TARGET].to_numpy()
    best, best_loss = None, np.inf
    for i in range(n_iter):
        params = {k: v[rng.integers(len(v))] for k, v in SEARCH_SPACE.items()}
        params = {k: (v.item() if hasattr(v, "item") else v) for k, v in params.items()}
        losses = []
        for tr, va in splits:
            m = make_lgbm(params).fit(X.iloc[tr], y[tr])
            losses.append(log_loss(y[va], m.predict_proba(X.iloc[va])[:, 1]))
        loss = float(np.mean(losses))
        log.info("search %2d/%d  log-loss %.5f  %s", i + 1, n_iter, loss, params)
        if loss < best_loss:
            best, best_loss = params, loss
    log.info("best params (log-loss %.5f): %s", best_loss, best)
    return best


def cross_validate(train: pd.DataFrame, specs: dict, n_splits: int = 5):
    """Out-of-fold predictions and per-fold metrics for every model."""
    y = train[TARGET].to_numpy()
    oof = {name: np.zeros(len(train)) for name in specs}
    per_fold: dict[str, list[dict]] = {name: [] for name in [*specs, "statsbomb"]}
    for k, (tr, va) in enumerate(folds(train, n_splits)):
        for name, (cols, est) in specs.items():
            model = clone(est).fit(train.loc[tr, cols], y[tr])
            oof[name][va] = model.predict_proba(train.loc[va, cols])[:, 1]
            per_fold[name].append(score(y[va], oof[name][va]))
        per_fold["statsbomb"].append(score(y[va], train.loc[va, "statsbomb_xg"]))
        log.info("fold %d/%d done", k + 1, n_splits)
    oof["statsbomb"] = train["statsbomb_xg"].to_numpy(float)
    return oof, per_fold


def summarise(per_fold: dict[str, list[dict]]) -> dict:
    out = {}
    for name, rows in per_fold.items():
        df = pd.DataFrame(rows)
        out[name] = {
            m: {"mean": float(df[m].mean()), "std": float(df[m].std())}
            for m in ["log_loss", "roc_auc", "brier"]
        }
    return out


def paired_bootstrap(
    y: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 2000,
    seed: int = RANDOM_STATE,
) -> dict[str, dict[str, float]]:
    """Match-level paired bootstrap of ``metric(a) - metric(b)`` for log-loss and Brier.

    Matches (not shots) are resampled, since shots within a match are correlated.
    A negative difference means model ``a`` is better.
    """
    y = np.asarray(y, float)
    p_a = np.clip(np.asarray(p_a, float), 1e-6, 1 - 1e-6)
    p_b = np.clip(np.asarray(p_b, float), 1e-6, 1 - 1e-6)
    per_shot = {
        "log_loss": (
            -(y * np.log(p_a) + (1 - y) * np.log(1 - p_a))
            + (y * np.log(p_b) + (1 - y) * np.log(1 - p_b))
        ),
        "brier": (p_a - y) ** 2 - (p_b - y) ** 2,
    }
    codes, idx = np.unique(groups, return_inverse=True)
    n_per_match = np.bincount(idx).astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(codes), size=(n_boot, len(codes)))
    out = {}
    for metric, diff in per_shot.items():
        sum_per_match = np.bincount(idx, weights=diff)
        boot = sum_per_match[draws].sum(1) / n_per_match[draws].sum(1)
        out[metric] = {
            "diff": float(diff.mean()),
            "ci95_low": float(np.percentile(boot, 2.5)),
            "ci95_high": float(np.percentile(boot, 97.5)),
        }
    return out


def reliability(
    y: np.ndarray, p: np.ndarray, edges: list[float], min_count: int = 30
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean predicted xG, observed goal rate and count per fixed probability bin."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    bins = np.clip(np.digitize(p, edges[1:-1]), 0, len(edges) - 2)
    df = pd.DataFrame({"bin": bins, "y": y, "p": p}).groupby("bin")
    stats = df.agg(pred=("p", "mean"), obs=("y", "mean"), n=("y", "size"))
    stats = stats[stats["n"] >= min_count]
    return stats["pred"].to_numpy(), stats["obs"].to_numpy(), stats["n"].to_numpy()


# --- figures ----------------------------------------------------------------------------
FINE_EDGES = [
    0,
    0.02,
    0.04,
    0.06,
    0.08,
    0.1,
    0.13,
    0.16,
    0.2,
    0.25,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
    1,
]
COARSE_EDGES = [0, 0.03, 0.06, 0.1, 0.2, 0.35, 0.5, 0.7, 1]


def plot_calibration(
    y: np.ndarray,
    preds: dict[str, np.ndarray],
    title: str,
    name: str,
    edges: list[float] = FINE_EDGES,
    min_count: int = 30,
):
    import matplotlib.pyplot as plt

    from xg.plots import AQUA, BLUE, GREY, ORANGE, save, set_style

    set_style()
    colors = {"logit_baseline": GREY, "logit_full": AQUA, "lgbm": BLUE, "statsbomb": ORANGE}
    fig, (ax, axh) = plt.subplots(2, 1, figsize=(6.2, 6.6), height_ratios=[3, 1], sharex=True)
    ax.plot([0, 1], [0, 1], color="#c8c8c8", lw=1, zorder=0)
    for key in ["logit_baseline", "logit_full", "statsbomb", "lgbm"]:
        p = preds[key]
        mean, frac, _ = reliability(y, p, edges, min_count)
        ax.plot(mean, frac, marker="o", ms=4, color=colors[key], label=MODEL_LABELS[key])
    ax.set(ylabel="Observed goal rate", title=title, xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc="upper left")
    axh.hist(preds["lgbm"], bins=50, range=(0, 1), color=BLUE)
    axh.set_yscale("log")
    axh.set(xlabel="Predicted xG", ylabel="Shots")
    fig.tight_layout()
    return save(fig, name)


def plot_vs_statsbomb(df: pd.DataFrame, name: str = "model_vs_statsbomb"):
    import matplotlib.pyplot as plt

    from xg.plots import BLUES, save, set_style

    set_style()
    fig, ax = plt.subplots(figsize=(5.6, 5))
    hb = ax.hexbin(
        df["statsbomb_xg"],
        df["xg_lgbm"],
        gridsize=45,
        bins="log",
        cmap=BLUES,
        mincnt=1,
        extent=(0, 1, 0, 1),
    )
    ax.plot([0, 1], [0, 1], color="#c8c8c8", lw=1)
    r = np.corrcoef(df["statsbomb_xg"], df["xg_lgbm"])[0, 1]
    ax.set(
        xlabel="StatsBomb xG",
        ylabel="Our LightGBM xG (out-of-fold)",
        title=f"Agreement with StatsBomb xG (Pearson r = {r:.3f})",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    fig.colorbar(hb, ax=ax, label="Shots (log)")
    return save(fig, name)


# --- main -------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate xG models")
    parser.add_argument("--n-iter", type=int, default=20, help="random-search iterations")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument(
        "--reuse-params",
        action="store_true",
        help="skip the random search and reuse lgbm_params from reports/metrics.json",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    t0 = time.time()

    df = pd.read_parquet(FEATURES_FILE)
    split = split_population(df)
    train, holdout = split.train, split.holdout
    male = df["gender"].astype(str) == "male"
    pens = df[(df["is_penalty"] == 1) & male & ~is_invincibles_season(df)]
    penalty_xg = float(pens[TARGET].mean())
    log.info(
        "train: %d shots / %d matches | holdout PL 03-04: %d shots | penalty xG %.3f",
        len(train),
        train["match_id"].nunique(),
        len(holdout),
        penalty_xg,
    )

    if args.reuse_params and METRICS_FILE.exists():
        best = json.loads(METRICS_FILE.read_text())["lgbm_params"]
        log.info("reusing LightGBM params: %s", best)
    else:
        best = random_search(train, args.n_iter)
    specs = model_specs(best)
    oof, per_fold = cross_validate(train, specs, args.folds)
    y = train[TARGET].to_numpy()
    oof_scores = {name: score(y, p) for name, p in oof.items()}
    for name, s in oof_scores.items():
        log.info(
            "OOF %-15s log-loss %.4f  AUC %.4f  Brier %.4f",
            name,
            s["log_loss"],
            s["roc_auc"],
            s["brier"],
        )

    # Final models on the whole training pool, then score the held-out season.
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    final = {}
    for name, (cols, est) in specs.items():
        final[name] = clone(est).fit(train[cols], y)
    final["lgbm"].booster_.save_model(str(MODELS_DIR / "xg_lgbm.txt"))
    joblib.dump(
        {"models": final, "features": FEATURES, "penalty_xg": penalty_xg},
        MODELS_DIR / "xg_models.joblib",
    )

    yh = holdout[TARGET].to_numpy()
    hold_preds = {
        name: final[name].predict_proba(holdout[cols])[:, 1] for name, (cols, _) in specs.items()
    }
    hold_preds["statsbomb"] = holdout["statsbomb_xg"].to_numpy(float)
    hold_scores = {name: score(yh, p) for name, p in hold_preds.items()}

    # Predictions for every shot: OOF for the training pool, final model elsewhere.
    preds = df[[c for c in META if c in df] + FEATURES + [TARGET, "is_penalty"]].copy()
    for name, (cols, _) in specs.items():
        preds[f"xg_{name}"] = final[name].predict_proba(df[cols])[:, 1].astype("float32")
    key = preds["shot_id"]
    for name in specs:
        oof_map = pd.Series(oof[name], index=train["shot_id"])
        in_train = key.isin(oof_map.index)
        preds.loc[in_train, f"xg_{name}"] = key[in_train].map(oof_map).astype("float32")
        preds.loc[preds["is_penalty"] == 1, f"xg_{name}"] = penalty_xg
    preds["in_train"] = key.isin(train["shot_id"])
    preds.to_parquet(PREDICTIONS_FILE, index=False)

    # Figures.
    plot_calibration(y, oof, "Calibration, out-of-fold (men's open data)", "model_calibration")
    plot_calibration(
        yh,
        hold_preds,
        "Calibration, held-out PL 2003-04 season",
        "model_calibration_holdout",
        edges=COARSE_EDGES,
        min_count=10,
    )
    significance = {
        "oof": paired_bootstrap(y, oof["lgbm"], oof["statsbomb"], train["match_id"].to_numpy()),
        "holdout_pl_2003_04": paired_bootstrap(
            yh, hold_preds["lgbm"], hold_preds["statsbomb"], holdout["match_id"].to_numpy()
        ),
    }
    for part, res in significance.items():
        ll = res["log_loss"]
        log.info(
            "LightGBM - StatsBomb log-loss (%s): %+.4f [95%% CI %+.4f, %+.4f]",
            part,
            ll["diff"],
            ll["ci95_low"],
            ll["ci95_high"],
        )
    plot_vs_statsbomb(preds[preds["in_train"]])

    metrics = {
        "data": {
            "n_train_shots": len(train),
            "n_train_matches": int(train["match_id"].nunique()),
            "n_train_competition_seasons": int(
                train[["competition_id", "season_id"]].drop_duplicates().shape[0]
            ),
            "train_goal_rate": float(y.mean()),
            "n_holdout_shots": len(holdout),
            "penalty_xg": penalty_xg,
            "n_features": len(FEATURES),
        },
        "lgbm_params": best,
        "cv_folds": summarise(per_fold),
        "oof": oof_scores,
        "holdout_pl_2003_04": hold_scores,
        "lgbm_minus_statsbomb_bootstrap": significance,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    METRICS_FILE.parent.mkdir(parents=True, exist_ok=True)
    METRICS_FILE.write_text(json.dumps(metrics, indent=2))
    log.info("metrics -> %s (%.0fs)", METRICS_FILE, time.time() - t0)


if __name__ == "__main__":
    main()
