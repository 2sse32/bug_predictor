"""Interface commune des modèles : design pattern Strategy.

Le pipeline ne manipule qu'un ModelStrategy. Changer d'algorithme revient à passer un autre objet,
sans aucun if/else dans le pipeline (même idée que l'exercice virus_diag du cours).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class ModelStrategy(ABC):
    """Un algorithme de classification binaire interchangeable."""

    #: Nom court affiché dans les comparaisons et sauvegardé avec le modèle.
    name: str = "model"

    #: Petite grille d'hyperparamètres explorée par core/optimizer.py.
    param_grid: dict = {}

    def __init__(self, random_state: int = 42, **params):
        self.random_state = random_state
        self.params = params
        self.estimator = self._build(random_state=random_state, **params)

    @abstractmethod
    def _build(self, random_state: int, **params):
        """Crée l'estimateur scikit-learn (ou compatible) sous-jacent."""

    def fit(self, X, y) -> "ModelStrategy":
        self.estimator.fit(X, y)
        return self

    def predict_proba(self, X) -> np.ndarray:
        """Probabilité de la classe « défectueuse » (1) pour chaque ligne."""
        return self.estimator.predict_proba(X)[:, 1]

    def predict(self, X, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(params={self.params})"
