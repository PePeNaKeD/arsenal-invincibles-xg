"""Project-wide paths and constants."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RAW_SHOTS_DIR = RAW_DIR / "shots"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

MATCHES_FILE = RAW_DIR / "matches.parquet"
SHOTS_FILE = RAW_DIR / "shots.parquet"
FEATURES_FILE = PROCESSED_DIR / "shots_features.parquet"
PREDICTIONS_FILE = PROCESSED_DIR / "shots_predictions.parquet"
METRICS_FILE = REPORTS_DIR / "metrics.json"

# StatsBomb pitch: 120 x 80 yards, attacking left -> right, goal centred on y = 40.
PITCH_LENGTH = 120.0
PITCH_WIDTH = 80.0
GOAL_X = 120.0
GOAL_Y = 40.0
GOAL_WIDTH = 8.0  # yards (7.32 m)
POST_LEFT_Y = GOAL_Y - GOAL_WIDTH / 2  # 36
POST_RIGHT_Y = GOAL_Y + GOAL_WIDTH / 2  # 44

# The Invincibles: Premier League 2003/2004 (all 38 Arsenal matches are in the open data).
ARSENAL_COMPETITION_ID = 2
ARSENAL_SEASON_ID = 44
ARSENAL_TEAM = "Arsenal"

RANDOM_STATE = 42
