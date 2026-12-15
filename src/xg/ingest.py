"""Download every shot available in StatsBomb Open Data.

The open data is fetched match by match through :mod:`statsbombpy`. Each match's event
stream (~3,000 events) is reduced on the fly to its shots plus the little context an xG
model needs (key pass, previous action, freeze frame), so memory stays flat: one
competition-season is processed at a time and written to its own parquet file.

Usage::

    python -m xg.ingest                 # all competitions, both genders
    python -m xg.ingest --gender male   # men's competitions only
    python -m xg.ingest --workers 16    # more parallel HTTP requests
"""

from __future__ import annotations

import argparse
import json
import logging
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import pandas as pd

from xg.config import MATCHES_FILE, RAW_DIR, RAW_SHOTS_DIR, SHOTS_FILE

warnings.filterwarnings("ignore", message=".*credentials were not supplied.*")
log = logging.getLogger("xg.ingest")

# Events that are bookkeeping rather than on-ball actions: skipped when looking for the
# action that immediately precedes a shot.
_SKIP_PREV = {"Ball Receipt*", "Pressure", "Camera On", "Camera off", "Substitution"}
# A previous action further away than this (seconds) is considered unrelated to the shot.
_MAX_PREV_GAP = 15.0

MATCH_COLUMNS = [
    "match_id",
    "match_date",
    "competition_id",
    "season_id",
    "competition",
    "season",
    "gender",
    "home_team",
    "away_team",
    "home_score",
    "away_score",
]


def _name(obj: Any) -> str | None:
    """Return ``obj["name"]`` for StatsBomb ``{"id", "name"}`` dicts, else None."""
    return obj.get("name") if isinstance(obj, dict) else None


def _timestamp_seconds(ts: str) -> float:
    """Convert a StatsBomb ``HH:MM:SS.mmm`` timestamp into seconds."""
    h, m, s = ts.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def assist_type(key_pass: dict | None) -> str:
    """Classify the pass that created a shot (``None`` -> no assist, e.g. dribble/rebound)."""
    if key_pass is None:
        return "None"
    p = key_pass.get("pass", {})
    pass_type = _name(p.get("type"))
    if pass_type in {"Corner", "Free Kick", "Throw-in"}:
        return pass_type
    if p.get("through_ball") or _name(p.get("technique")) == "Through Ball":
        return "Through Ball"
    if p.get("cut_back"):
        return "Cut Back"
    if p.get("cross"):
        return "Cross"
    return "Pass"


def compact_freeze_frame(frame: list[dict] | None) -> str:
    """Serialise a freeze frame as JSON ``[[x, y, teammate, goalkeeper], ...]``."""
    if not frame:
        return "[]"
    rows = [
        [
            float(p["location"][0]),
            float(p["location"][1]),
            int(bool(p.get("teammate"))),
            int(_name(p.get("position")) == "Goalkeeper"),
        ]
        for p in frame
        if p.get("location")
    ]
    return json.dumps(rows, separators=(",", ":"))


def _previous_action(events: list[dict], pos: int) -> tuple[str, float | None]:
    """Find the last on-ball action of the shooting team before ``events[pos]``."""
    shot = events[pos]
    team, period = _name(shot.get("team")), shot.get("period")
    t_shot = _timestamp_seconds(shot["timestamp"])
    for j in range(pos - 1, -1, -1):
        ev = events[j]
        if ev.get("period") != period:
            break
        gap = t_shot - _timestamp_seconds(ev["timestamp"])
        if gap > _MAX_PREV_GAP:
            break
        if _name(ev.get("team")) != team or _name(ev.get("type")) in _SKIP_PREV:
            continue
        return _name(ev.get("type")) or "None", round(gap, 3)
    return "None", None


def extract_shots(events: list[dict], match_id: int) -> list[dict]:
    """Reduce a match event stream to one flat record per shot."""
    events = sorted(events, key=lambda e: e.get("index", 0))
    by_id = {e["id"]: e for e in events}
    records: list[dict] = []
    for pos, ev in enumerate(events):
        if _name(ev.get("type")) != "Shot":
            continue
        shot = ev.get("shot", {})
        key_pass = by_id.get(shot.get("key_pass_id"))
        kp = key_pass.get("pass", {}) if key_pass else {}
        prev_type, prev_gap = _previous_action(events, pos)
        loc = ev.get("location") or [None, None]
        end = (shot.get("end_location") or []) + [None, None, None]
        records.append(
            {
                "shot_id": ev["id"],
                "match_id": match_id,
                "index": ev.get("index"),
                "period": ev.get("period"),
                "minute": ev.get("minute"),
                "second": ev.get("second"),
                "team": _name(ev.get("team")),
                "player": _name(ev.get("player")),
                "player_id": (ev.get("player") or {}).get("id"),
                "position": _name(ev.get("position")),
                "play_pattern": _name(ev.get("play_pattern")),
                "x": loc[0],
                "y": loc[1],
                "under_pressure": bool(ev.get("under_pressure", False)),
                "shot_type": _name(shot.get("type")),
                "body_part": _name(shot.get("body_part")),
                "technique": _name(shot.get("technique")),
                "first_time": bool(shot.get("first_time", False)),
                "one_on_one": bool(shot.get("one_on_one", False)),
                "open_goal": bool(shot.get("open_goal", False)),
                "aerial_won": bool(shot.get("aerial_won", False)),
                "follows_dribble": bool(shot.get("follows_dribble", False)),
                "assist_type": assist_type(key_pass),
                "assist_height": _name(kp.get("height")) or "None",
                "prev_event_type": prev_type,
                "prev_event_gap": prev_gap,
                "freeze_frame": compact_freeze_frame(shot.get("freeze_frame")),
                # Post-shot information: kept for plots / evaluation, never used as features.
                "outcome": _name(shot.get("outcome")),
                "end_x": end[0],
                "end_y": end[1],
                "end_z": end[2],
                "statsbomb_xg": shot.get("statsbomb_xg"),
            }
        )
    return records


def _fetch_match_shots(match_id: int, retries: int = 3) -> list[dict]:
    from statsbombpy import sb  # imported lazily: heavy import, network-only

    for attempt in range(1, retries + 1):
        try:
            events = sb.events(match_id=match_id, fmt="dict")
            return extract_shots(list(events.values()), match_id)
        except Exception as exc:  # network hiccups: retry with backoff
            if attempt == retries:
                raise
            log.warning("match %s failed (%s), retry %d", match_id, exc, attempt)
            time.sleep(2 * attempt)
    return []


_CATEGORICAL = [
    "team",
    "player",
    "position",
    "play_pattern",
    "shot_type",
    "body_part",
    "technique",
    "assist_type",
    "assist_height",
    "prev_event_type",
    "outcome",
]
_FLOAT32 = ["x", "y", "end_x", "end_y", "end_z", "statsbomb_xg", "prev_event_gap"]


def optimise_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Shrink a shots frame: categoricals for labels, float32 for coordinates."""
    df = df.copy()
    for col in _CATEGORICAL:
        if col in df:
            df[col] = df[col].astype("category")
    for col in _FLOAT32:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")
    for col in ["match_id", "index", "player_id"]:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    for col in ["period", "minute", "second"]:
        if col in df:
            df[col] = df[col].astype("int16")
    return df


def ingest_season(row: Any, workers: int, force: bool = False) -> pd.DataFrame:
    """Download all shots of one competition-season and cache them to parquet."""
    from statsbombpy import sb

    cid, sid = int(row.competition_id), int(row.season_id)
    out = RAW_SHOTS_DIR / f"comp{cid}_season{sid}.parquet"
    matches = sb.matches(competition_id=cid, season_id=sid)
    matches = matches.assign(gender=row.competition_gender)[MATCH_COLUMNS]
    if out.exists() and not force:
        log.info(
            "cached  %-28s %-10s (%d matches)", row.competition_name, row.season_name, len(matches)
        )
        return matches

    records: list[dict] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_fetch_match_shots, int(m)): m for m in matches.match_id}
        for fut in as_completed(futures):
            records.extend(fut.result())
    shots = pd.DataFrame.from_records(records)
    shots = optimise_dtypes(shots)
    shots.to_parquet(out, index=False)
    log.info(
        "fetched %-28s %-10s %4d matches %6d shots",
        row.competition_name,
        row.season_name,
        len(matches),
        len(shots),
    )
    return matches


def combine() -> pd.DataFrame:
    """Concatenate cached per-season files into a single shots table with match metadata."""
    parts = sorted(RAW_SHOTS_DIR.glob("comp*_season*.parquet"))
    shots = pd.concat((pd.read_parquet(p) for p in parts), ignore_index=True)
    matches = pd.read_parquet(MATCHES_FILE)
    shots = shots.merge(matches, on="match_id", how="left", validate="many_to_one")
    shots = optimise_dtypes(shots)
    for col in ["competition", "season", "gender", "home_team", "away_team"]:
        shots[col] = shots[col].astype("category")
    shots.to_parquet(SHOTS_FILE, index=False)
    return shots


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gender", choices=["male", "female", "all"], default="all")
    parser.add_argument("--workers", type=int, default=8, help="parallel HTTP requests")
    parser.add_argument("--force", action="store_true", help="re-download cached seasons")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    from statsbombpy import sb

    RAW_SHOTS_DIR.mkdir(parents=True, exist_ok=True)
    comps = sb.competitions()
    if args.gender != "all":
        comps = comps[comps.competition_gender == args.gender]
    log.info("%d competition-seasons to process", len(comps))

    t0 = time.time()
    all_matches = [ingest_season(row, args.workers, args.force) for row in comps.itertuples()]
    matches = pd.concat(all_matches, ignore_index=True).drop_duplicates("match_id")
    matches["match_date"] = pd.to_datetime(matches["match_date"])
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    matches.to_parquet(MATCHES_FILE, index=False)

    shots = combine()
    mem_mb = shots.memory_usage(deep=True).sum() / 1e6
    log.info(
        "done in %.0fs: %d matches, %d shots (%.0f MB in memory) -> %s",
        time.time() - t0,
        len(matches),
        len(shots),
        mem_mb,
        SHOTS_FILE,
    )


if __name__ == "__main__":
    main()
