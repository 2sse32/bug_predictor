"""Tests du prétraitement (issue #11)."""

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from data.dataset import FEATURES, TARGET
from data.loader import DataLoader
from utils.preprocessing import build_steps, clean, log_transform, split


def make_frame(rows):
    """rows : liste de (valeur commune à toutes les features, cible)."""
    return pd.DataFrame([{**{f: v for f in FEATURES}, TARGET: t} for v, t in rows])


def test_clean_retire_doublons_et_conflits():
    df = make_frame([(1, 0), (1, 0), (2, 0), (2, 1), (3, 1)])
    cleaned, report = clean(df)
    assert report.duplicates_removed == 1  # la 2e ligne (1, 0)
    assert report.conflicting_removed == 2  # (2, 0) et (2, 1) se contredisent
    assert cleaned[FEATURES[0]].tolist() == [1, 3]
    assert report.final_rows == 2


def test_clean_sur_kc1_donne_les_chiffres_de_la_decision_d3():
    cleaned, report = clean(DataLoader().load())
    assert report.initial_rows == 2107
    assert report.final_rows == 1170
    assert round(report.defective_rate, 3) == 0.251
    assert not cleaned.duplicated().any()


def test_split_stratifie():
    cleaned, _ = clean(DataLoader().load())
    X_train, X_test, y_train, y_test = split(cleaned)
    assert len(X_test) == round(0.2 * len(cleaned))
    assert abs(y_train.mean() - y_test.mean()) < 0.01
    assert list(X_train.columns) == FEATURES


def test_log_transform_borne_les_valeurs_negatives():
    assert np.allclose(log_transform(np.array([-5.0, 0.0, np.e - 1])), [0.0, 0.0, 1.0])


def test_smote_ne_touche_que_le_train():
    rng = np.random.default_rng(0)
    X_train = rng.random((100, 3))
    y_train = np.array([1] * 20 + [0] * 80)
    X_test = rng.random((30, 3))

    smote = dict(build_steps(log=False, scale=False))["smote"]
    X_res, y_res = smote.fit_resample(X_train, y_train)
    assert (y_res == 1).sum() == (y_res == 0).sum() == 80  # train rééquilibré

    pipeline = Pipeline(build_steps() + [("model", LogisticRegression())]).fit(X_train, y_train)
    assert pipeline.predict_proba(X_test).shape == (30, 2)  # le test n'est jamais rééchantillonné


def test_options_desactivables():
    assert [name for name, _ in build_steps(log=False, smote=False)] == ["scale"]
