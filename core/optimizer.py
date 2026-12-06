"""Recherche d'hyperparamètres légère (grille + validation croisée stratifiée).

Critère par défaut : ROC-AUC, qui mesure la qualité du classement par risque, l'usage de l'outil
(décision D7).
"""

from __future__ import annotations

from sklearn.model_selection import GridSearchCV, StratifiedKFold


class HyperparameterOptimizer:
    """Cherche les meilleurs paramètres du modèle d'un pipeline, sur le train uniquement.

    La validation croisée travaille sur le pipeline complet : le SMOTE est refait dans chaque
    pli d'entraînement, jamais sur le pli de validation.
    """

    def __init__(self, scoring: str = "roc_auc", folds: int = 5, random_state: int = 42):
        self.scoring = scoring
        self.folds = folds
        self.random_state = random_state

    def optimize(self, pipeline, param_grid: dict, X, y, step: str = "model"):
        """Renvoie (pipeline réentraîné avec les meilleurs paramètres, paramètres, score CV)."""
        if not param_grid:
            return pipeline.fit(X, y), {}, None
        search = GridSearchCV(
            pipeline,
            {f"{step}__{name}": values for name, values in param_grid.items()},
            scoring=self.scoring,
            cv=StratifiedKFold(self.folds, shuffle=True, random_state=self.random_state),
            n_jobs=-1,
        )
        search.fit(X, y)
        best = {name.split("__", 1)[1]: value for name, value in search.best_params_.items()}
        return search.best_estimator_, best, float(search.best_score_)
