"""Tests des décorateurs (issue #18)."""

import logging

import pytest

from app.predictor import MODEL_PATH, Predictor
from app.schemas import SourceFile
from utils.decorators import log_call, timed


def test_log_call_journalise_debut_et_fin(caplog):
    @log_call
    def addition(a, b):
        return a + b

    with caplog.at_level(logging.INFO, logger="bug_predictor"):
        assert addition(2, 3) == 5
    messages = [r.getMessage() for r in caplog.records]
    assert any(m.startswith("Début") and "addition" in m for m in messages)
    assert any(m.startswith("Fin") and "addition" in m for m in messages)


def test_log_call_journalise_puis_relance_l_exception(caplog):
    @log_call
    def echoue():
        raise ValueError("boum")

    with caplog.at_level(logging.INFO, logger="bug_predictor"), pytest.raises(ValueError):
        echoue()
    assert any(r.levelno == logging.ERROR and "echoue" in r.getMessage() for r in caplog.records)


def test_timed_mesure_la_duree(caplog):
    @timed
    def attente():
        return "ok"

    assert attente.last_duration is None
    with caplog.at_level(logging.INFO, logger="bug_predictor"):
        assert attente() == "ok"
    assert attente.last_duration >= 0
    assert any("Durée de" in r.getMessage() for r in caplog.records)


def test_les_decorateurs_gardent_nom_et_documentation():
    @log_call
    @timed
    def fonction_documentee():
        """Ma documentation."""

    assert fonction_documentee.__name__ == "fonction_documentee"
    assert fonction_documentee.__doc__ == "Ma documentation."


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="lancer python -m pipeline.trainer")
def test_la_prediction_est_journalisee_et_chronometree(caplog):
    Predictor.reset()
    with caplog.at_level(logging.INFO, logger="bug_predictor"):
        Predictor.get_instance().predict([SourceFile("a.py", "def f(x):\n    return x\n")])
    messages = " ".join(r.getMessage() for r in caplog.records)
    assert "Predictor.predict" in messages
    assert "Durée de Predictor.predict" in messages
    Predictor.reset()
