import json

from xg.ingest import assist_type, compact_freeze_frame, extract_shots


def _ev(idx, etype, team="A", ts="00:01:00.000", **extra):
    return {
        "id": f"e{idx}",
        "index": idx,
        "period": 1,
        "timestamp": ts,
        "minute": 1,
        "second": 0,
        "type": {"name": etype},
        "team": {"name": team},
        "play_pattern": {"name": "Regular Play"},
        **extra,
    }


def test_assist_type_classification():
    assert assist_type(None) == "None"
    assert assist_type({"pass": {"type": {"name": "Corner"}, "cross": True}}) == "Corner"
    assert assist_type({"pass": {"through_ball": True}}) == "Through Ball"
    assert assist_type({"pass": {"technique": {"name": "Through Ball"}}}) == "Through Ball"
    assert assist_type({"pass": {"cut_back": True, "cross": True}}) == "Cut Back"
    assert assist_type({"pass": {"cross": True}}) == "Cross"
    assert assist_type({"pass": {}}) == "Pass"


def test_compact_freeze_frame():
    frame = [
        {"location": [110, 40], "teammate": False, "position": {"name": "Goalkeeper"}},
        {"location": [100.5, 30], "teammate": True, "position": {"name": "Left Back"}},
    ]
    assert json.loads(compact_freeze_frame(frame)) == [[110, 40, 0, 1], [100.5, 30, 1, 0]]
    assert compact_freeze_frame(None) == "[]"


def test_extract_shots_links_key_pass_and_previous_action():
    events = [
        _ev(
            1,
            "Pass",
            ts="00:01:00.000",
            **{"pass": {"cross": True, "height": {"name": "High Pass"}}},
        ),
        _ev(2, "Ball Receipt*", ts="00:01:01.000"),
        _ev(3, "Pressure", team="B", ts="00:01:01.200"),
        _ev(
            4,
            "Shot",
            ts="00:01:01.500",
            location=[110.0, 38.0],
            player={"id": 7, "name": "Thierry Henry"},
            shot={
                "key_pass_id": "e1",
                "type": {"name": "Open Play"},
                "body_part": {"name": "Head"},
                "outcome": {"name": "Goal"},
                "statsbomb_xg": 0.3,
                "end_location": [120, 39, 1.5],
                "first_time": True,
            },
        ),
    ]
    (shot,) = extract_shots(events, match_id=99)
    assert shot["assist_type"] == "Cross"
    assert shot["assist_height"] == "High Pass"
    # Ball receipt and the opponent's pressure are skipped: the previous action is the pass.
    assert shot["prev_event_type"] == "Pass"
    assert shot["prev_event_gap"] == 1.5
    assert shot["first_time"] is True
    assert shot["under_pressure"] is False
    assert (shot["x"], shot["y"], shot["end_z"]) == (110.0, 38.0, 1.5)
    assert shot["player"] == "Thierry Henry"
    assert shot["match_id"] == 99


def test_extract_shots_ignores_stale_previous_action():
    events = [
        _ev(1, "Pass", ts="00:00:10.000", **{"pass": {}}),
        _ev(2, "Shot", ts="00:01:00.000", location=[100, 40], shot={"type": {"name": "Free Kick"}}),
    ]
    (shot,) = extract_shots(events, match_id=1)
    assert shot["prev_event_type"] == "None"
    assert shot["assist_type"] == "None"
