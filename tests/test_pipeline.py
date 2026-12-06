"""Tests du pipeline ML : Builder, évaluation, entraîneur (issue #12)."""

import joblib
import pandas as pd
import pytest
from imblearn.pipeline import Pipeline

from core import LogisticRegressionModel, RandomForestModel
from core.optimizer import HyperparameterOptimizer
from data.dataset import FEATURES
from pipeline.pipeline_builder import BugPipelineBuilder
from pipeline.trainer import Trainer
from utils.metrics import METRIC_NAMES, compute_metrics


def test_metriques_sur_un_cas_connu():
    m = compute_metrics([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9])
    assert m["confusion_matrix"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    assert m["accuracy"] == m["precision"] == m["recall"] == m["f1"] == 0.5
    assert m["roc_auc"] == 0.75


def test_le_builder_exige_un_modele():
    with pytest.raises(ValueError, match="with_model"):
        BugPipelineBuilder().build()


def test_le_builder_assemble_les_etapes_dans_l_ordre():
    pipeline = (
        BugPipelineBuilder().with_preprocessing(smote=False).with_model(RandomForestModel()).build()
    )
    estimator = pipeline.make_estimator()
    assert isinstance(estimator, Pipeline)
    assert [name for name, _ in estimator.steps] == ["log", "scale", "model"]


def test_execution_complete_sans_optimisation():
    result = BugPipelineBuilder().with_model(LogisticRegressionModel()).build().run()
    assert result.cleaning.final_rows == 1170
    assert len(result.y_test) == 234
    assert set(METRIC_NAMES) <= set(result.metrics)
    assert result.metrics["roc_auc"] > 0.6  # nettement mieux que le hasard (0,5)
    assert result.cv_score is None


def test_entraineur_choisit_sur_la_validation_croisee_et_sauvegarde(tmp_path):
    trainer = Trainer(strategies=[LogisticRegressionModel()])
    trainer.optimizer = HyperparameterOptimizer(folds=3)
    (result,) = trainer.train_all()
    assert result.cv_score is not None
    assert trainer.select_best() is result

    path = trainer.save(result, tmp_path / "model.joblib")
    bundle = joblib.load(path)
    assert bundle["features"] == FEATURES
    assert bundle["model_name"] == "logistic_regression"
    reloaded = bundle["pipeline"].predict_proba(pd.DataFrame(0, index=[0, 1], columns=FEATURES))
    assert reloaded.shape == (2, 2)

    (tmp_path / "figures").mkdir()
    trainer.write_report(result, docs=tmp_path)
    assert (tmp_path / "results.md").exists()
    assert (tmp_path / "metrics.csv").exists()
    assert (tmp_path / "figures" / "roc_curves.png").exists()
