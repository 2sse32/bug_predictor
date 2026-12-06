"""API REST Flask (issues #9 et #15).

create_app() charge le modèle entraîné (models/best_model.joblib) via le Singleton Predictor.
Sans modèle, /predict répond 503 : lancer d'abord python -m pipeline.trainer.

Lancement : flask --app app.api run
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Protocol

from flask import Flask, jsonify, request

from app.predictor import MODEL_PATH, Predictor
from app.schemas import PredictResponse, SourceFile, ValidationError, parse_predict_request


class PredictorLike(Protocol):
    """Ce que l'API attend du prédicteur : une réponse au format du contrat."""

    def predict(self, files: list[SourceFile]) -> PredictResponse: ...


def create_app(
    predictor: PredictorLike | None = None, model_path: str | Path = MODEL_PATH
) -> Flask:
    app = Flask(__name__)
    logging.getLogger("bug_predictor").setLevel(logging.INFO)
    app.json.ensure_ascii = False
    if predictor is None and Path(model_path).exists():
        predictor = Predictor.get_instance(model_path)
    app.config["PREDICTOR"] = predictor

    @app.get("/health")
    def health():
        current = app.config["PREDICTOR"]
        return jsonify(
            status="ok",
            model_loaded=current is not None,
            model=getattr(current, "model_name", None),
        )

    @app.post("/predict")
    def predict():
        try:
            files = parse_predict_request(request.get_json(silent=True))
        except ValidationError as exc:
            return jsonify(error=str(exc)), 400

        current = app.config["PREDICTOR"]
        if current is None:
            return jsonify(error="Modèle pas encore disponible."), 503
        return jsonify(current.predict(files).to_dict())

    return app
