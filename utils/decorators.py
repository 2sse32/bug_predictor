"""Décorateurs de journalisation et de chronométrage : design pattern Decorator (issue #18).

Ils ajoutent un comportement (journaliser, mesurer) à une fonction sans modifier son code :

    @log_call
    @timed
    def predict(self, files): ...

Les messages vont dans le logger "bug_predictor" (affichés par Flask et par le trainer).
"""

from __future__ import annotations

import functools
import logging
import time

logger = logging.getLogger("bug_predictor")


def log_call(func):
    """Journalise l'appel, sa fin, ou l'exception levée (puis la relance)."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        logger.info("Début : %s", func.__qualname__)
        try:
            result = func(*args, **kwargs)
        except Exception:
            logger.exception("Échec : %s", func.__qualname__)
            raise
        logger.info("Fin : %s", func.__qualname__)
        return result

    return wrapper


def timed(func):
    """Mesure la durée de chaque appel, la journalise et la garde dans wrapper.last_duration."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            wrapper.last_duration = time.perf_counter() - start
            logger.info("Durée de %s : %.3f s", func.__qualname__, wrapper.last_duration)

    wrapper.last_duration = None
    return wrapper
