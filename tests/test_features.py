"""Tests de l'extraction des features (issue #13) et de la compatibilité avec le modèle (#17)."""

import warnings
from pathlib import Path

import joblib
import pytest

import utils.features as features_module
from app.predictor import MODEL_PATH
from data.dataset import FEATURES
from data.loader import DataLoader
from utils.features import ID_COLUMNS, MODULE_BLOCK, extract_features, halstead
from utils.preprocessing import clean

EXAMPLE = """
def moyenne(valeurs):
    # moyenne d'une liste
    if not valeurs:
        return 0  # liste vide

    return sum(valeurs) / len(valeurs)


class Panier:
    def total(self, prix, remise=0):
        s = 0
        for p in prix:
            if p > 0:
                s += p
        return s * (1 - remise)

    class Interne:
        def vide(self):
            pass
"""


@pytest.fixture(scope="module")
def table():
    return extract_features(EXAMPLE, "exemple.py").set_index("function")


def test_colonnes_identiques_a_l_entrainement():
    df = extract_features(EXAMPLE)
    assert list(df.columns) == ID_COLUMNS + FEATURES
    assert not df[FEATURES].isna().any().any()


def test_une_ligne_par_fonction_et_methode(table):
    assert list(table.index) == ["moyenne", "Panier.total", "Panier.Interne.vide"]
    assert table.loc["Panier.total", "line"] == 11


def test_metriques_de_lignes_et_complexite(table):
    moyenne = table.loc["moyenne"]
    assert moyenne["LOC_TOTAL"] == 6
    assert moyenne["CYCLOMATIC_COMPLEXITY"] == 2
    assert moyenne["LOC_COMMENTS"] == 1
    assert moyenne["LOC_CODE_AND_COMMENT"] == 1
    assert moyenne["LOC_BLANK"] == 1
    assert table.loc["Panier.total", "CYCLOMATIC_COMPLEXITY"] == 3


def test_halstead_convention_classique():
    h = halstead("x = a + 1\n")
    # opérateurs : = + ; opérandes : x a 1
    assert (h["NUM_UNIQUE_OPERATORS"], h["NUM_OPERATORS"]) == (2, 2)
    assert (h["NUM_UNIQUE_OPERANDS"], h["NUM_OPERANDS"]) == (3, 3)
    assert h["HALSTEAD_LENGTH"] == 5
    assert h["HALSTEAD_VOLUME"] == pytest.approx(5 * 2.321928, rel=1e-5)


def test_mots_cles_operateurs_et_constantes_operandes():
    h = halstead("if x is None:\n    return True\n")
    # opérateurs : if is : return ; opérandes : x None True
    assert h["NUM_OPERATORS"] == 4
    assert h["NUM_OPERANDS"] == 3


def test_relations_derivees_verifiees_sur_kc1():
    h = halstead("def f(a, b):\n    return a * b + a\n")
    assert h["HALSTEAD_LEVEL"] == pytest.approx(1 / h["HALSTEAD_DIFFICULTY"])
    assert h["HALSTEAD_CONTENT"] == pytest.approx(h["HALSTEAD_VOLUME"] / h["HALSTEAD_DIFFICULTY"])
    assert h["HALSTEAD_ERROR_EST"] == pytest.approx(h["HALSTEAD_VOLUME"] / 3000)
    assert h["HALSTEAD_PROG_TIME"] == pytest.approx(h["HALSTEAD_EFFORT"] / 18)


def test_fichier_sans_fonction_analyse_comme_un_bloc():
    df = extract_features("x = 1\nif x:\n    print(x)\n", "script.py")
    assert df["function"].tolist() == [MODULE_BLOCK]
    assert df.loc[0, "CYCLOMATIC_COMPLEXITY"] == 2
    assert df.loc[0, "LOC_TOTAL"] == 3


def test_fichier_vide_aucune_ligne():
    assert extract_features("   \n").empty


def test_code_invalide_leve_syntaxerror():
    with pytest.raises(SyntaxError):
        extract_features("def f(:\n")


# --- Compatibilité entre l'entraînement et l'inférence (issue #17) ----------------------------

MODEL_MISSING = pytest.mark.skipif(
    not MODEL_PATH.exists(), reason="lancer python -m pipeline.trainer"
)


@MODEL_MISSING
def test_le_modele_attend_exactement_les_colonnes_extraites():
    """Échoue si entraînement et extraction n'ont plus les mêmes colonnes, dans le même ordre."""
    bundle = joblib.load(MODEL_PATH)
    extracted = extract_features(EXAMPLE).columns[len(ID_COLUMNS) :].tolist()
    assert bundle["features"] == extracted == FEATURES
    assert list(bundle["pipeline"].feature_names_in_) == FEATURES


@MODEL_MISSING
def test_le_modele_accepte_la_sortie_de_l_extraction_sans_avertissement():
    bundle = joblib.load(MODEL_PATH)
    table = extract_features(EXAMPLE)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # un avertissement sklearn sur les colonnes ferait échouer
        proba = bundle["pipeline"].predict_proba(table[FEATURES])[:, 1]
    assert proba.shape == (len(table),)
    assert ((proba >= 0) & (proba <= 1)).all()


def test_les_features_python_restent_dans_les_plages_de_kc1():
    """Garde-fou de la décision D4 : les médianes Halstead restent du même ordre que KC1."""
    kc1, _ = clean(DataLoader().load())
    table = extract_features(Path(features_module.__file__).read_text(encoding="utf-8"))
    for column in ["NUM_UNIQUE_OPERATORS", "NUM_UNIQUE_OPERANDS", "HALSTEAD_DIFFICULTY"]:
        ratio = table[column].median() / kc1[column].median()
        assert 0.33 < ratio < 3, f"{column} : ratio des médianes {ratio:.2f}"
