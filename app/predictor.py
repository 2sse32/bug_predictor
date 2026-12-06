"""Service de prédiction : design pattern Singleton (issue #14).

Le modèle (~5 Mo) est chargé une seule fois par processus, puis partagé par toutes les requêtes.
Un verrou évite un double chargement si deux requêtes arrivent en même temps au démarrage.
"""

from __future__ import annotations

import threading
from pathlib import Path

import joblib

from app.schemas import FileScore, FunctionScore, PredictResponse, SourceFile
from data.dataset import FEATURES
from utils.decorators import log_call, timed
from utils.features import extract_features

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "best_model.joblib"


class Predictor:
    _instance: "Predictor | None" = None
    _lock = threading.Lock()

    def __init__(self, model_path: str | Path = MODEL_PATH):
        bundle = joblib.load(model_path)
        if bundle["features"] != FEATURES:
            raise ValueError(
                "Le modèle a été entraîné avec d'autres colonnes que celles de data/dataset.py : "
                "relancer python -m pipeline.trainer."
            )
        self.pipeline = bundle["pipeline"]
        self.model_name = bundle["model_name"]
        self.features = bundle["features"]
        self.model_path = Path(model_path)

    @classmethod
    def get_instance(cls, model_path: str | Path = MODEL_PATH) -> "Predictor":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls(model_path)
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        """Oublie l'instance (tests, ou rechargement après un nouvel entraînement)."""
        with cls._lock:
            cls._instance = None

    @log_call
    @timed
    def predict(self, files: list[SourceFile]) -> PredictResponse:
        results = []
        for source in files:
            table = extract_features(source.code, source.filename)
            if table.empty:
                results.append(FileScore(source.filename, 0.0, []))
                continue
            scores = self.pipeline.predict_proba(table[self.features])[:, 1]
            functions = [
                FunctionScore(name=row.function, line=int(row.line), score=round(float(score), 4))
                for row, score in zip(table.itertuples(index=False), scores)
            ]
            results.append(FileScore(source.filename, max(f.score for f in functions), functions))
        return PredictResponse(model=self.model_name, files=results)
