from sklearn.ensemble import RandomForestClassifier

from core.model import ModelStrategy


class RandomForestModel(ModelStrategy):
    """Forêt d'arbres de décision : capte les relations non linéaires entre métriques."""

    name = "random_forest"
    param_grid = {"max_depth": [None, 8], "min_samples_leaf": [1, 5]}

    def _build(self, random_state, **params):
        params.setdefault("n_estimators", 300)
        params.setdefault("n_jobs", -1)
        return RandomForestClassifier(random_state=random_state, **params)
