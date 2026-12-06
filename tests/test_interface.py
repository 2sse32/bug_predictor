"""Tests de l'interface web (issue #16). Le test de bout en bout complet arrive au jour 3 (#20)."""

import pytest

from interface.app import create_app


@pytest.fixture
def client(tmp_path):
    return create_app(model_path=tmp_path / "absent.joblib").test_client()


def test_page_d_accueil(client):
    response = client.get("/")
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert 'id="analyze"' in html
    assert 'id="files"' in html
    assert "/ui/app.js" in html


def test_fichiers_statiques(client):
    assert client.get("/ui/app.js").status_code == 200
    assert client.get("/ui/style.css").status_code == 200
    mock = client.get("/ui/mock_response.json").get_json()
    assert {"model", "files"} <= set(mock)


def test_l_api_est_servie_par_la_meme_application(client):
    assert client.get("/health").status_code == 200
    assert client.post("/predict", json={"files": []}).status_code == 400
