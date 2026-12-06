"""Tests de l'API : contrat JSON (issue #9) et prédiction réelle (issue #15)."""

import pytest

from app.api import create_app
from app.predictor import MODEL_PATH, Predictor
from app.schemas import MAX_FILES, FileScore, FunctionScore, PredictResponse

COMPLEX_CODE = """
def traiter(commandes, clients, stock, remise=0.1):
    total = 0
    erreurs = []
    for commande in commandes:
        client = clients.get(commande["client"])
        if client is None:
            erreurs.append(("client inconnu", commande["id"]))
            continue
        for ligne in commande["lignes"]:
            article = stock.get(ligne["article"])
            if not article or article["quantite"] < ligne["quantite"]:
                erreurs.append(("rupture", ligne["article"]))
            elif client.get("vip") and ligne["quantite"] > 10:
                total += ligne["quantite"] * article["prix"] * (1 - remise * 2)
                article["quantite"] -= ligne["quantite"]
            elif ligne["quantite"] > 10 or commande.get("urgent"):
                total += ligne["quantite"] * article["prix"] * (1 - remise)
                article["quantite"] -= ligne["quantite"]
            else:
                total += ligne["quantite"] * article["prix"]
                article["quantite"] -= ligne["quantite"]
    return total, erreurs
"""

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
def client(tmp_path):
    """API sans modèle (chemin inexistant)."""
    return create_app(model_path=tmp_path / "absent.joblib").test_client()


def test_health_sans_modele(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.get_json() == {"status": "ok", "model_loaded": False, "model": None}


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


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="lancer python -m pipeline.trainer")
def test_predict_avec_le_vrai_modele():
    """Bout en bout côté API : code Python -> features -> modèle entraîné -> réponse du contrat."""
    Predictor.reset()
    client = create_app().test_client()
    assert client.get("/health").get_json()["model_loaded"] is True

    payload = {
        "files": [
            {"filename": "simple.py", "code": "def f(x):\n    return x + 1\n"},
            {"filename": "complexe.py", "code": COMPLEX_CODE},
        ]
    }
    body = client.post("/predict", json=payload).get_json()
    scores = {f["filename"]: f for f in body["files"]}
    assert set(scores) == {"simple.py", "complexe.py"}
    for f in body["files"]:
        assert 0.0 <= f["score"] <= 1.0
        assert f["score"] == max(fn["score"] for fn in f["functions"])
    assert scores["complexe.py"]["score"] > scores["simple.py"]["score"]
