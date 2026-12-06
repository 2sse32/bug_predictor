from xgboost import XGBClassifier

from core.model import ModelStrategy


class XGBoostModel(ModelStrategy):
    """Gradient boosting d'arbres (XGBoost)."""

    name = "xgboost"
    param_grid = {"max_depth": [3, 5], "learning_rate": [0.05, 0.1]}

    def _build(self, random_state, **params):
        params.setdefault("n_estimators", 300)
        params.setdefault("max_depth", 4)
        params.setdefault("learning_rate", 0.05)
        params.setdefault("eval_metric", "logloss")
        return XGBClassifier(random_state=random_state, **params)
