"""API REST Flask (issue #9 : squelette et contrat).

Au jour 1, /predict valide la requête mais renvoie 503 : le modèle n'existe pas encore.
Au jour 2, le prédicteur (app/predictor.py, issue #14) est branché via create_app(predictor=...).

Lancement : flask --app app.api run
"""

from __future__ import annotations

from typing import Protocol

from flask import Flask, jsonify, request

from app.schemas import PredictResponse, SourceFile, ValidationError, parse_predict_request


class Predictor(Protocol):
    """Ce que l'API attend du prédicteur : une réponse au format du contrat."""

    def predict(self, files: list[SourceFile]) -> PredictResponse: ...


def create_app(predictor: Predictor | None = None) -> Flask:
    app = Flask(__name__)
    app.json.ensure_ascii = False
    app.config["PREDICTOR"] = predictor

    @app.get("/health")
    def health():
        return jsonify(status="ok", model_loaded=app.config["PREDICTOR"] is not None)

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
