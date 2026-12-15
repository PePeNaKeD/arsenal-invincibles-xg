"""Smoke test of the Streamlit app (uses only committed files: model + Arsenal shots CSV)."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()


def _xg(at) -> float:
    return float(at.metric[0].value)


def test_app_runs_without_exceptions(app):
    assert not app.exception
    assert 0.0 < _xg(app) < 1.0


def test_closer_shots_have_higher_xg(app):
    app.slider[0].set_value(25.0).run()
    far = _xg(app)
    app.slider[0].set_value(6.0).run()
    near = _xg(app)
    assert near > far


def test_penalty_uses_constant_xg(app):
    app.radio[0].set_value("Penalty").run()
    assert _xg(app) == pytest.approx(0.74, abs=0.01)
    app.radio[0].set_value("Open play").run()


def test_explorer_totals_match_the_season(app):
    app.radio[1].set_value("Arsenal").run()
    labels = {m.label: m.value for m in app.metric}
    assert labels["Shots"] == "544"
    assert labels["Goals"] == "69"
