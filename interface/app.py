"""Application complète : l'interface web et l'API sur le même serveur (issue #16).

Lancement : flask --app interface.app run   puis ouvrir http://127.0.0.1:5000
Mode simulé (sans modèle, pour développer l'interface) : http://127.0.0.1:5000/?mock=1
"""

from __future__ import annotations

from pathlib import Path

from flask import Blueprint, Flask, render_template

from app.api import create_app as create_api
from app.predictor import MODEL_PATH

HERE = Path(__file__).resolve().parent

interface = Blueprint(
    "interface",
    __name__,
    template_folder=str(HERE / "templates"),
    static_folder=str(HERE / "static"),
    static_url_path="/ui",
)


@interface.get("/")
def index():
    return render_template("index.html")


def create_app(model_path: str | Path = MODEL_PATH) -> Flask:
    app = create_api(model_path=model_path)
    app.register_blueprint(interface)
    return app
