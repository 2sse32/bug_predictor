from sklearn.linear_model import LogisticRegression

from core.model import ModelStrategy


class LogisticRegressionModel(ModelStrategy):
    """Modèle de référence : linéaire, rapide, interprétable."""

    name = "logistic_regression"
    param_grid = {"C": [0.01, 0.1, 1.0, 10.0]}

    def _build(self, random_state, **params):
        params.setdefault("max_iter", 1000)
        return LogisticRegression(random_state=random_state, **params)
