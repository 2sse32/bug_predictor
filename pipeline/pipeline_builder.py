"""Construction du pipeline ML : design pattern Builder.

Le Builder sépare la construction (les étapes, dans un ordre imposé) de l'objet final
(BugPredictionPipeline). On construit des variantes sans constructeur géant :

    pipeline = (
        BugPipelineBuilder()
        .with_data(DataLoader())
        .with_preprocessing(smote=True)
        .with_model(RandomForestModel())
        .with_optimizer(HyperparameterOptimizer())
        .build()
    )
    result = pipeline.run()
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from imblearn.pipeline import Pipeline

from core.model import ModelStrategy
from core.optimizer import HyperparameterOptimizer
from data.dataset import DATASET_PATH, FEATURES
from data.loader import DataLoader
from pipeline.evaluator import Evaluator
from utils.decorators import log_call, timed
from utils.preprocessing import CleaningReport, build_steps, clean, split


@dataclass
class TrainingResult:
    model_name: str
    estimator: Pipeline
    metrics: dict
    best_params: dict
    cv_score: float | None
    cleaning: CleaningReport
    y_test: np.ndarray = field(repr=False)
    proba_test: np.ndarray = field(repr=False)


class BugPredictionPipeline:
    """Produit final du Builder : charge, nettoie, découpe, entraîne et évalue."""

    def __init__(self, loader, data_path, preprocessing, model, optimizer, evaluator, split_opts):
        self.loader = loader
        self.data_path = data_path
        self.preprocessing = preprocessing
        self.model = model
        self.optimizer = optimizer
        self.evaluator = evaluator
        self.split_opts = split_opts

    def make_estimator(self) -> Pipeline:
        return Pipeline(build_steps(**self.preprocessing) + [("model", self.model.estimator)])

    @log_call
    @timed
    def run(self) -> TrainingResult:
        data, report = clean(self.loader.load(self.data_path))
        X_train, X_test, y_train, y_test = split(data, FEATURES, **self.split_opts)

        estimator = self.make_estimator()
        best_params, cv_score = {}, None
        if self.optimizer is not None:
            estimator, best_params, cv_score = self.optimizer.optimize(
                estimator, self.model.param_grid, X_train, y_train
            )
        else:
            estimator.fit(X_train, y_train)

        proba = estimator.predict_proba(X_test)[:, 1]
        return TrainingResult(
            model_name=self.model.name,
            estimator=estimator,
            metrics=self.evaluator.evaluate(y_test, proba),
            best_params=best_params,
            cv_score=cv_score,
            cleaning=report,
            y_test=np.asarray(y_test),
            proba_test=proba,
        )


class BugPipelineBuilder:
    def __init__(self):
        self._loader = DataLoader()
        self._data_path: str | Path = DATASET_PATH
        self._preprocessing = {"log": True, "scale": True, "smote": True, "random_state": 42}
        self._model: ModelStrategy | None = None
        self._optimizer: HyperparameterOptimizer | None = None
        self._evaluator = Evaluator()
        self._split = {"test_size": 0.2, "random_state": 42}

    def with_data(
        self, loader: DataLoader, path: str | Path = DATASET_PATH
    ) -> "BugPipelineBuilder":
        self._loader, self._data_path = loader, path
        return self

    def with_preprocessing(
        self, log: bool = True, scale: bool = True, smote: bool = True
    ) -> "BugPipelineBuilder":
        self._preprocessing.update(log=log, scale=scale, smote=smote)
        return self

    def with_model(self, model: ModelStrategy) -> "BugPipelineBuilder":
        self._model = model
        return self

    def with_optimizer(self, optimizer: HyperparameterOptimizer | None) -> "BugPipelineBuilder":
        self._optimizer = optimizer
        return self

    def with_evaluator(self, evaluator: Evaluator) -> "BugPipelineBuilder":
        self._evaluator = evaluator
        return self

    def with_split(self, test_size: float = 0.2, random_state: int = 42) -> "BugPipelineBuilder":
        self._split = {"test_size": test_size, "random_state": random_state}
        return self

    def build(self) -> BugPredictionPipeline:
        if self._model is None:
            raise ValueError("Aucun modèle : appeler with_model() avant build().")
        return BugPredictionPipeline(
            self._loader,
            self._data_path,
            dict(self._preprocessing),
            self._model,
            self._optimizer,
            self._evaluator,
            dict(self._split),
        )
