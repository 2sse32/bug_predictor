"""Test de bout en bout (issue #20) : l'application complète, comme l'utilise l'interface.

Page d'accueil -> envoi de vrais fichiers du projet -> extraction -> modèle -> classement.
"""

import ast
import time
from pathlib import Path

import pytest

from app.predictor import MODEL_PATH, Predictor
from interface.app import create_app

ROOT = Path(__file__).resolve().parent.parent
PROJECT_FILES = ["data/loader.py", "utils/features.py", "app/schemas.py"]

pytestmark = pytest.mark.skipif(not MODEL_PATH.exists(), reason="lancer python -m pipeline.trainer")


def count_functions(code: str) -> int:
    def walk(body):
        total = 0
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                total += 1
            elif isinstance(node, ast.ClassDef):
                total += walk(node.body)
        return total

    return walk(ast.parse(code).body)


@pytest.fixture(scope="module")
def client():
    Predictor.reset()
    yield create_app().test_client()
    Predictor.reset()


def test_parcours_complet_avec_de_vrais_fichiers(client):
    assert client.get("/").status_code == 200
    assert client.get("/health").get_json()["model_loaded"] is True

    files = [
        {"filename": name, "code": (ROOT / name).read_text(encoding="utf-8")}
        for name in PROJECT_FILES
    ]
    start = time.perf_counter()
    response = client.post("/predict", json={"files": files})
    elapsed = time.perf_counter() - start

    assert response.status_code == 200
    assert elapsed < 2 * len(files)  # moins de 2 s par fichier
    body = response.get_json()
    assert body["model"] == "random_forest"

    by_name = {f["filename"]: f for f in body["files"]}
    assert set(by_name) == set(PROJECT_FILES)
    for source in files:
        result = by_name[source["filename"]]
        assert len(result["functions"]) == count_functions(source["code"])
        scores = [fn["score"] for fn in result["functions"]]
        assert scores == sorted(scores, reverse=True)
        assert result["score"] == scores[0]

    file_scores = [f["score"] for f in body["files"]]
    assert file_scores == sorted(file_scores, reverse=True)


def test_un_fichier_invalide_parmi_d_autres_est_signale(client):
    files = [
        {"filename": "ok.py", "code": "def f():\n    return 1\n"},
        {"filename": "casse.py", "code": "def g(:\n    pass\n"},
    ]
    response = client.post("/predict", json={"files": files})
    assert response.status_code == 400
    assert "casse.py" in response.get_json()["error"]


def test_meme_code_meme_score(client):
    payload = {"files": [{"filename": "a.py", "code": "def f(x):\n    return x * 2\n"}]}
    first = client.post("/predict", json=payload).get_json()
    second = client.post("/predict", json=payload).get_json()
    assert first == second
