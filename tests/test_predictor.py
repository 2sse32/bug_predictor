"""Tests du prédicteur Singleton (issue #14)."""

import time

import joblib
import pytest

from app.predictor import MODEL_PATH, Predictor
from app.schemas import SourceFile

pytestmark = pytest.mark.skipif(not MODEL_PATH.exists(), reason="lancer python -m pipeline.trainer")


@pytest.fixture(autouse=True)
def fresh_singleton():
    Predictor.reset()
    yield
    Predictor.reset()


def test_meme_instance_et_un_seul_chargement(monkeypatch):
    calls = []
    real_load = joblib.load
    monkeypatch.setattr(joblib, "load", lambda path: calls.append(path) or real_load(path))
    first = Predictor.get_instance()
    second = Predictor.get_instance()
    assert first is second
    assert len(calls) == 1


def test_modele_incompatible_refuse(tmp_path):
    bundle = joblib.load(MODEL_PATH)
    bundle["features"] = bundle["features"][:-1]
    path = tmp_path / "ancien.joblib"
    joblib.dump(bundle, path)
    with pytest.raises(ValueError, match="autres colonnes"):
        Predictor(path)


def test_scores_par_fonction_et_par_fichier():
    code = "def a(x):\n    return x\n\n\nclass K:\n    def b(self, y):\n        return y * 2\n"
    response = Predictor.get_instance().predict([SourceFile("k.py", code)]).to_dict()
    (file,) = response["files"]
    assert {fn["name"] for fn in file["functions"]} == {"a", "K.b"}
    assert file["score"] == max(fn["score"] for fn in file["functions"])


def test_fichier_sans_fonction_analyse_comme_un_bloc():
    response = Predictor.get_instance().predict([SourceFile("script.py", "x = 1\nprint(x)\n")])
    (file,) = response.files
    assert [fn.name for fn in file.functions] == ["<module>"]
    assert file.score == file.functions[0].score


def test_moins_de_2_secondes_pour_un_gros_fichier():
    functions = "\n\n".join(
        f"def f{i}(a, b):\n    if a > b:\n        return a - b\n"
        f"    return [x * {i} for x in range(b)]"
        for i in range(300)
    )
    predictor = Predictor.get_instance()
    start = time.perf_counter()
    response = predictor.predict([SourceFile("gros.py", functions)])
    assert time.perf_counter() - start < 2.0
    assert len(response.files[0].functions) == 300
