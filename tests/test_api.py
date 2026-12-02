"""Tests du squelette de l'API et du contrat JSON (issue #9)."""

import pytest

from app.api import create_app
from app.schemas import MAX_FILES, FileScore, FunctionScore, PredictResponse

VALID = {"files": [{"filename": "a.py", "code": "def f(x):\n    return x + 1\n"}]}


class FakePredictor:
    """Prédicteur factice : vérifie seulement que l'API respecte le contrat."""

    def predict(self, files):
        return PredictResponse(
            model="fake",
            files=[
                FileScore("faible.py", 0.2, [FunctionScore("f", 1, 0.2)]),
                FileScore("fort.py", 0.9, [FunctionScore("g", 1, 0.3), FunctionScore("h", 5, 0.9)]),
            ],
        )


@pytest.fixture
def client():
    return create_app().test_client()


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.get_json() == {"status": "ok", "model_loaded": False}


def test_predict_sans_modele_repond_503(client):
    response = client.post("/predict", json=VALID)
    assert response.status_code == 503


@pytest.mark.parametrize(
    "payload, message",
    [
        (None, "liste"),
        ({"files": []}, "vide"),
        ({"files": ["texte"]}, "objet"),
        ({"files": [{"filename": "a.py", "code": "   "}]}, "vide"),
        ({"files": [{"filename": "a.py", "code": "def f(:\n"}]}, "ligne 1"),
        ({"files": [{"code": "x = 1"}] * (MAX_FILES + 1)}, "Trop de fichiers"),
    ],
)
def test_requetes_invalides_400(client, payload, message):
    response = client.post("/predict", json=payload)
    assert response.status_code == 400
    assert message in response.get_json()["error"]


def test_reponse_conforme_au_contrat_et_triee():
    client = create_app(predictor=FakePredictor()).test_client()
    body = client.post("/predict", json=VALID).get_json()
    assert body["model"] == "fake"
    assert [f["filename"] for f in body["files"]] == ["fort.py", "faible.py"]
    assert [fn["name"] for fn in body["files"][0]["functions"]] == ["h", "g"]
    assert set(body["files"][0]) == {"filename", "score", "functions"}
    assert set(body["files"][0]["functions"][0]) == {"name", "line", "score"}
