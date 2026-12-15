# Arsenal Invincibles xG

[![CI](https://github.com/PePeNaKeD/arsenal-invincibles-xg/actions/workflows/ci.yml/badge.svg)](https://github.com/PePeNaKeD/arsenal-invincibles-xg/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Data: StatsBomb Open Data](https://img.shields.io/badge/data-StatsBomb%20Open%20Data-orange)

An **Expected Goals (xG)** model trained on 65,000 shots from [StatsBomb Open Data](https://github.com/statsbomb/open-data).
It is benchmarked against StatsBomb's own xG, explained with SHAP, and used to answer one question:
**how lucky were Arsenal's 2003-04 "Invincibles", the only team to go through a 38-game Premier League season unbeaten?**

<p align="center">
  <img src="reports/figures/arsenal_season_simulation.png" width="85%" alt="Distribution of Arsenal's 2003-04 season points implied by shot-level xG">
</p>

## Key results

| | |
|---|---|
| **Training data** | 64,904 non-penalty shots, 2,613 men's matches, 66 competition-seasons, 48 pre-shot features |
| **Best model** | LightGBM: CV log-loss **0.2600**, ROC-AUC **0.812**, Brier **0.0742** (5-fold, grouped by match) |
| **vs StatsBomb xG** | StatsBomb's proprietary xG scores 0.2617 / 0.809 / 0.0742 on the same shots. Our log-loss is lower, and the gap holds under a match-level bootstrap (Δ = −0.0017, 95 % CI [−0.0029, −0.0005]) |
| **Calibration** | Out of fold, Σ xG = 6,582 for 6,583 goals. StatsBomb's xG sums to 6,140 on the same shots (−6.7 %) |
| **Held-out 2003-04 season** | On 918 shots never seen in training: log-loss 0.2173, AUC 0.859 (StatsBomb: 0.2101, 0.874). The difference is not significant (95 % CI [−0.0012, +0.0155]) |
| **The Invincibles** | 69 goals from 63.3 xG, 25 conceded from 31.7 xGA. **73.1 expected points vs 90 actual**. P(≥ 90 points) = 0.6 %, P(unbeaten) ≈ 1 in 15,000 under an independent-shots model |
| **Finishing** | Pires: 14 non-penalty goals from 6.8 xG (+7.2, P ≈ 0.2 %). Henry: 23 from 20.2 xG (+2.8, P ≈ 27 %). Henry's goals came from shot volume, Pires's from finishing |

## Table of contents

1. [Context](#context)
2. [Data and exploratory analysis](#data-and-exploratory-analysis)
3. [Model performance](#model-performance)
4. [What the model learned (SHAP)](#what-the-model-learned-shap)
5. [The Invincibles through xG](#the-invincibles-through-xg)
6. [Methodology](#methodology)
7. [Design decisions](#design-decisions)
8. [Limitations](#limitations)
9. [Interactive app](#interactive-app)
10. [How to reproduce](#how-to-reproduce)
11. [Project structure](#project-structure)
12. [Credits](#credits)

## Context

**Expected Goals (xG)** is the probability that a shot becomes a goal, estimated from what is known
*before* the ball is struck: the shot location, the body part, how the chance was created, and where
the defenders and the goalkeeper stand. Summed over a match or a season, xG measures the quality of
the chances a team creates and concedes, independently of finishing luck.

Arsenal's 2003-04 league season is in the open data in full (all 38 matches, with both teams' shots),
which makes it a natural case study. The season is **held out entirely from training**, so every xG
value used in the Arsenal analysis is out-of-sample.

## Data and exploratory analysis

`python -m xg.ingest` uses `statsbombpy` to download **every match available in StatsBomb Open Data**:
80 competition-seasons, 3,961 matches, **101,227 shots**. Each match's event stream (~3,000 events) is
reduced to its shots as it is downloaded. Memory stays flat (peak < 0.3 GB) and the data takes 35 MB
on disk. The notebook [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb) explores the data.

<p align="center">
  <img src="reports/figures/eda_conversion_by_zone.png" width="90%" alt="Share of shots and conversion rate by pitch zone">
</p>

- 11.2 % of shots are scored (10.3 % excluding penalties, 73.9 % for penalties).
- ~60 % of non-penalty shots come from inside the box. The central 6-yard box converts at 42 %;
  almost everything outside the box converts at 1-5 %.
- Through balls (30 %) and cut-backs (16 %) create far better chances than standard passes (8 %).
  Counter-attacks convert at 15 %, compared with 11 % in regular play.
- At the same distance, headers convert about half as often as shots with the feet.

<p align="center">
  <img src="reports/figures/eda_conversion_distance_angle.png" width="90%" alt="Conversion by distance and by angle">
</p>

## Model performance

Four models are compared on identical match-grouped folds (mean ± sd over 5 folds):

| Model | Log-loss ↓ | ROC-AUC ↑ | Brier ↓ |
|---|---|---|---|
| Logistic regression, distance + angle | 0.2913 ± 0.0018 | 0.742 ± 0.007 | 0.0830 ± 0.0005 |
| Logistic regression, 48 features | 0.2634 ± 0.0017 | 0.806 ± 0.002 | 0.0752 ± 0.0008 |
| **LightGBM, 48 features** | **0.2600 ± 0.0010** | **0.812 ± 0.001** | **0.0742 ± 0.0006** |
| StatsBomb xG (reference, not trained here) | 0.2617 ± 0.0012 | 0.809 ± 0.004 | 0.0742 ± 0.0004 |

On the **held-out Premier League 2003-04 season** (918 non-penalty shots, 84 goals):

| Model | Log-loss ↓ | ROC-AUC ↑ | Brier ↓ | Σ xG (84 goals) |
|---|---|---|---|---|
| Logistic regression, distance + angle | 0.2648 | 0.776 | 0.0754 | 82.6 |
| Logistic regression, 48 features | 0.2169 | 0.860 | 0.0609 | 85.0 |
| **LightGBM, 48 features** | 0.2173 | 0.859 | 0.0612 | 86.9 |
| StatsBomb xG | 0.2101 | 0.874 | 0.0592 | 83.1 |

Most of the gain comes from the freeze-frame and context features: going from 2 to 48 features cuts
log-loss by about 10 %. Gradient boosting adds a smaller but consistent gain over the linear model.
The held-out season has only 84 goals, so its confidence intervals are wide, and none of the three
full models is significantly better than the others there.

<p align="center">
  <img src="reports/figures/model_calibration.png" width="45%" alt="Out-of-fold calibration curves">
  <img src="reports/figures/model_vs_statsbomb.png" width="47%" alt="Our xG vs StatsBomb xG">
</p>

Our xG agrees closely with StatsBomb's (Pearson r = 0.92). Both are well calibrated. On this sample,
StatsBomb's values sit slightly below the observed goal rate.

## What the model learned (SHAP)

<p align="center">
  <img src="reports/figures/shap_beeswarm.png" width="80%" alt="SHAP beeswarm summary">
</p>

- **Goal angle** is by far the most important feature. It captures distance and centrality in one number.
- **Freeze-frame features come next**: the goalkeeper's distance from the shooter, the number of
  defenders in the shooting cone and the distance to the nearest one. These features are what separate
  a good xG model from a distance-and-angle model.
- **Headers** and **half-volleys** lower the probability of scoring, while **through balls** raise it.

<p align="center">
  <img src="reports/figures/shap_dependence.png" width="90%" alt="SHAP dependence on distance and angle">
</p>

Local explanations show why individual shots get their value. Henry's long-range goal against
Manchester United (28 March 2004) was worth **0.01 xG**: a 32-yard shot with a narrow 14° view of goal.

<p align="center">
  <img src="reports/figures/shap_example_henry_hardest_goal.png" width="75%" alt="SHAP waterfall for Henry's goal vs Manchester United">
</p>

## The Invincibles through xG

<p align="center">
  <img src="reports/figures/arsenal_cumulative_xg.png" width="85%" alt="Cumulative goals vs xG">
</p>

Arsenal created **twice the xG they conceded** (63.3 vs 31.7) and beat both totals: they scored
5.7 goals more than their xG and conceded 6.7 fewer than their xGA. Their opponent had the higher xG
in 8 of the 38 matches, and Arsenal lost none of them. Based on the shots taken, the 0-0 at Old
Trafford (Ruud van Nistelrooy hit the woodwork with a stoppage-time penalty) was a **74 % chance of a defeat**.

The season model turns each match's shots into exact score probabilities (Poisson-binomial per team),
then combines the 38 matches into a distribution of season points (top figure). The result is
**73.1 expected points against 90 actual**, a 0.6 % chance of reaching 90 or more, and about a
**1 in 15,000** chance of going unbeaten. StatsBomb's xG gives the same picture (72.8 points, about
1 in 16,000). The Invincibles were an excellent team that also had an exceptional run of luck.

<p align="center">
  <img src="reports/figures/arsenal_goals_vs_xg.png" width="75%" alt="Non-penalty goals vs xG per player">
</p>

| Player | Shots | Goals | xG | NP goals | NP xG | NP G − xG | P(≥ NP goals) |
|---|---|---|---|---|---|---|---|
| Henry | 194 | 30 | 25.4 | 23 | 20.2 | +2.8 | 27 % |
| Pires | 56 | 14 | 6.8 | 14 | 6.8 | **+7.2** | **0.2 %** |
| Ljungberg | 49 | 4 | 5.5 | 4 | 5.5 | −1.5 | 84 % |
| Bergkamp | 45 | 4 | 4.2 | 4 | 4.2 | −0.2 | 62 % |
| Gilberto Silva | 31 | 4 | 2.4 | 4 | 2.4 | +1.6 | 21 % |
| Vieira | 20 | 3 | 3.4 | 3 | 3.4 | −0.4 | 74 % |
| Wiltord | 18 | 3 | 3.5 | 3 | 3.5 | −0.5 | 76 % |

*NP = non-penalty. P(≥ NP goals) is the probability of scoring at least that many goals given the xG
of each of the player's shots. A small value means luck alone is an unlikely explanation for the
over-performance. Full table: [`reports/arsenal_0304_players.csv`](reports/arsenal_0304_players.csv).*

- **Henry** took 3.5 times as many shots as any teammate. His goals came from volume across the
  whole final third, and his finishing was only modestly above expectation.
- **Pires** scored more than twice his xG. With a Poisson-binomial tail probability of 0.2 %, this
  is the standout finishing performance of the season.
- **Bergkamp** finished exactly as expected. His value was in creating chances, which this model
  does not measure.

<p align="center">
  <img src="reports/figures/arsenal_shotmaps_players.png" width="85%" alt="Shot maps for Henry, Pires, Bergkamp and Ljungberg">
</p>

## Methodology

1. **Ingestion** ([`src/xg/ingest.py`](src/xg/ingest.py)). The script loops over every
   competition-season in `sb.competitions()` and fetches each match with
   `sb.events(match_id, fmt="dict")`, 12 requests in parallel. For each shot it keeps:
   - location, body part, technique and shot type;
   - flags (first time, one-on-one, under pressure…);
   - the key pass (cross, through ball, cut-back, height);
   - the previous on-ball action of the shooting team;
   - a compact freeze frame.

   It writes one parquet file per season, with categorical and float32 dtypes.
2. **Features** ([`src/xg/features.py`](src/xg/features.py)). 48 features, all known before the shot:
   - *Geometry*: distance to the goal centre, angle subtended by the posts, lateral offset.
   - *Freeze frame*: defenders inside the shot → post → post triangle, goalkeeper in that cone,
     goalkeeper distance to goal and to the shooter, distance to the nearest defender, defenders
     within 5 yards.
   - *Context*: body part, technique, direct free kick, play pattern, assist type and height,
     previous action and the seconds since it, pressure, first-time, one-on-one, open goal.

   Post-shot information (end location, outcome, StatsBomb xG) is never used as an input, and a unit
   test enforces this.
3. **Population**. The training set is men's non-penalty shots. The PL 2003-04 season is excluded from
   training and kept as an untouched test set. Penalties get a constant xG equal to their conversion
   rate in the training pool (0.740).
4. **Models** ([`src/xg/train.py`](src/xg/train.py)):
   - a logistic regression on distance and angle (the textbook baseline);
   - a logistic regression on all features (median imputation with missing indicators, then standardisation);
   - LightGBM, tuned by a 20-configuration random search on a separate 3-fold split. The search space
     includes optional monotone constraints: xG falls with distance and with defenders in the cone,
     and rises with angle. The best configuration uses them.
5. **Validation**. 5-fold `StratifiedGroupKFold` grouped by match, so rebounds and set-piece sequences
   never leak across folds. Metrics are log-loss (primary), ROC-AUC, Brier score, and calibration
   curves on fixed probability bins. The comparison with StatsBomb uses a paired bootstrap over
   matches (2,000 resamples).
6. **Interpretability** ([`src/xg/explain.py`](src/xg/explain.py)). `shap.TreeExplainer` runs on
   15,000 training shots for the global plots and on every Arsenal 2003-04 shot for the waterfall plots.
7. **Arsenal analysis** ([`src/xg/arsenal.py`](src/xg/arsenal.py)). For each match, the exact
   Poisson-binomial distribution of each team's goals gives win/draw/loss probabilities. Convolving
   those over the 38 matches gives the exact distribution of season points, with no Monte Carlo noise.

## Design decisions

The main choices made during the project, and why:

- **Python 3.12** (installed with Homebrew). The system Python on macOS is 3.9, which is end-of-life
  and not supported by current pandas, NumPy or SHAP. On macOS, LightGBM also needs `brew install libomp`.
- **Ingest everything, train on men's data only**. All 80 competition-seasons are downloaded (men's
  and women's), but the model is applied to a men's season, so it is trained on men's competitions only.
  The EDA shows that conversion curves overlap beyond ~5 yards but differ close to goal. The ~34,000
  women's shots stay in the data for future work.
- **LightGBM rather than XGBoost**. It is faster on CPU and has native monotone constraints. Its text
  model file is small (0.9 MB, [`models/xg_lgbm.txt`](models/xg_lgbm.txt)), so it is committed and
  the model can be reused without retraining.
- **One-hot features shared by every model**. The logistic regressions and LightGBM see the same
  matrix, so the comparison isolates the learning algorithm, and SHAP values map to readable flags.
- **CV grouped by match** rather than a random split of shots. A random split leaks information
  through correlated shots from the same match.
- **Penalties as a constant**. They are a fixed situation and would distort a location-based model.
- **Own goals excluded** from goals-vs-xG comparisons (4 for, 1 against), since they are not shots.
- **Memory budget**. Data is processed one competition-season at a time with categorical and float32
  dtypes, and the whole shot table takes 40 MB in memory. Measured peaks are 0.3 GB for the ingestion
  merge and 0.6 GB for training, far below the 12 GB budget.
- **Nothing bulky in git**. `data/raw` and `data/processed` are ignored. The repository contains only
  code, figures, small CSV/JSON reports and the LightGBM model.

## Limitations

- **Open data is not a random sample of football**. It over-represents Barcelona's La Liga seasons
  from the Messi era, single-team seasons, finals and tournaments. A model trained on complete leagues
  could behave differently.
- **The StatsBomb comparison is indicative**. Their model is trained on a much larger proprietary
  dataset, possibly including these shots. Part of our log-loss edge comes from being calibrated on
  this specific sample, where their xG sums 6.7 % below the observed goals.
- **No shooter or goalkeeper identity**. Like any standard xG model, it estimates the chance for an
  average player, which is why "goals − xG" can be read as finishing skill or luck. It also ignores
  post-shot information such as shot placement (PSxG).
- **Freeze frames only include players visible on the broadcast**. Older matches, including the
  2003-04 season, were collected retrospectively from video.
- **The season simulation assumes shots are independent**. Rebounds and shots within one possession
  are correlated, and game state matters: Arsenal often protected a lead and conceded low-quality
  shots. Read "1 in 15,000" as an illustration, not a precise probability.
- **A single held-out season is small** (918 shots, 84 goals), so its intervals are wide.

## Interactive app

A small Streamlit app ([`app.py`](app.py)) runs straight after cloning. It only needs the committed
model and a 930-row table of the 2003-04 shots.

```bash
make app        # or: streamlit run app.py
```

- **xG calculator**: set the shot location, body part, situation, assist, previous action and the
  defensive setup (defenders in the cone, nearest defender, keeper position). The app computes the
  features with the project's own `build_features` and scores them with the LightGBM model.
- **Invincibles shot explorer**: filter by team, player or match to get an interactive shot map
  (hover for details) and goals vs xG per player.

## How to reproduce

Requirements: macOS or Linux, Python 3.12, about 1 GB of free RAM, and an internet connection for the
first download. On macOS, run `brew install python@3.12 libomp` first.

```bash
git clone https://github.com/PePeNaKeD/arsenal-invincibles-xg.git
cd arsenal-invincibles-xg
make setup     # .venv + pinned dependencies from requirements.txt
make all       # data -> features -> train -> explain -> arsenal -> eda  (~10 min)
make test      # 33 tests (incl. an app smoke test), no network needed
make lint      # ruff check + ruff format --check
```

Without `make`:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e . --no-deps
python -m xg.ingest     # ~4 min: 101k shots -> data/raw/
python -m xg.features   # -> data/processed/shots_features.parquet
python -m xg.train      # ~4.5 min: search + CV + final fit -> reports/metrics.json, models/
python -m xg.explain    # SHAP figures
python -m xg.arsenal    # Invincibles analysis
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
```

`python -m xg.train --reuse-params` skips the hyper-parameter search (~15 s). Every step is
deterministic (`random_state=42`).

## Project structure

```
.
├── src/xg/
│   ├── config.py        # paths and constants
│   ├── ingest.py        # StatsBomb Open Data -> one parquet per competition-season
│   ├── features.py      # 48 pre-shot features (geometry, context, freeze frame)
│   ├── train.py         # baselines, LightGBM search, grouped CV, bootstrap, calibration
│   ├── explain.py       # SHAP global and local explanations
│   ├── arsenal.py       # Invincibles analysis + exact Poisson-binomial season model
│   └── plots.py         # shared matplotlib / mplsoccer style
├── app.py               # Streamlit app: xG calculator + shot explorer
├── notebooks/01_eda.ipynb
├── tests/               # pytest: features, ingestion parsing, probability helpers, metrics, app
├── reports/
│   ├── figures/         # every PNG used in this README
│   ├── metrics.json     # all model metrics
│   └── arsenal_0304_*   # player / match / shot tables and season summary
├── models/xg_lgbm.txt   # final LightGBM model
├── .github/workflows/ci.yml   # ruff + pytest on every push
├── Makefile
└── requirements.txt     # pinned dependencies
```

## Credits

**Data: [StatsBomb Open Data](https://github.com/statsbomb/open-data)**, accessed with
[`statsbombpy`](https://github.com/statsbomb/statsbombpy). Thanks to StatsBomb (Hudl) for making this
data freely available. Pitch plots use [`mplsoccer`](https://github.com/andrewRowlinson/mplsoccer).

## License

The code is released under the MIT License, see [LICENSE](LICENSE). The data remains subject to
[StatsBomb's open data terms](https://github.com/statsbomb/open-data/blob/master/LICENSE.pdf).
