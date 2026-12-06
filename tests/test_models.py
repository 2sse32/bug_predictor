"""Tests des stratégies de modèles (issue #8)."""

import numpy as np
import pytest
from sklearn.datasets import make_classification

from core import LogisticRegressionModel, ModelStrategy, RandomForestModel, XGBoostModel

STRATEGIES = [LogisticRegressionModel, RandomForestModel, XGBoostModel]


@pytest.fixture(scope="module")
def data():
    X, y = make_classification(n_samples=300, n_features=18, weights=[0.75], random_state=0)
    return X, y


def train_and_score(model: ModelStrategy, X, y) -> np.ndarray:
    """N'utilise que l'interface ModelStrategy : le pipeline fera exactement pareil."""
    return model.fit(X, y).predict_proba(X)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_chaque_strategie_respecte_l_interface(strategy, data):
    X, y = data
    model = strategy()
    assert isinstance(model, ModelStrategy)
    proba = train_and_score(model, X, y)
    assert proba.shape == (len(X),)
    assert np.all((proba >= 0) & (proba <= 1))
    assert set(model.predict(X)) <= {0, 1}


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_chaque_strategie_apprend_quelque_chose(strategy, data):
    X, y = data
    accuracy = (strategy().fit(X, y).predict(X) == y).mean()
    assert accuracy > 0.8


def test_les_noms_sont_distincts():
    assert len({s.name for s in STRATEGIES}) == len(STRATEGIES)


def test_les_parametres_sont_transmis():
    model = RandomForestModel(n_estimators=10)
    assert model.estimator.n_estimators == 10


def test_meme_graine_meme_resultat(data):
    X, y = data
    a = RandomForestModel(random_state=1).fit(X, y).predict_proba(X)
    b = RandomForestModel(random_state=1).fit(X, y).predict_proba(X)
    np.testing.assert_array_equal(a, b)
