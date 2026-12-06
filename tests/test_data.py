"""Tests du chargement des données (issue #7)."""

import pandas as pd
import pytest

from data.dataset import DATASET_PATH, DROPPED_FEATURES, FEATURES, TARGET
from data.loader import ArffAdapter, CsvAdapter, DataLoader, normalize

ARFF_SAMPLE = """@relation sample
@attribute LOC_TOTAL numeric
@attribute CYCLOMATIC_COMPLEXITY numeric
@attribute Defective {Y,N}
@data
10,2,Y
4,1,N
"""


def test_le_dataset_du_projet_se_charge_au_schema_commun():
    df = DataLoader().load(DATASET_PATH)
    assert len(df) == 2107
    assert set(FEATURES + DROPPED_FEATURES) <= set(df.columns)
    assert set(df[TARGET].unique()) == {0, 1}
    assert df[TARGET].sum() == 325


def test_csv_et_arff_donnent_le_meme_resultat(tmp_path):
    arff_path = tmp_path / "sample.arff"
    arff_path.write_text(ARFF_SAMPLE, encoding="utf-8")
    csv_path = tmp_path / "sample.csv"
    csv_path.write_text(
        "LOC_TOTAL,CYCLOMATIC_COMPLEXITY,Defective\n10,2,Y\n4,1,N\n", encoding="utf-8"
    )

    from_arff = ArffAdapter().load(arff_path)
    from_csv = CsvAdapter().load(csv_path)
    pd.testing.assert_frame_equal(from_arff, from_csv, check_dtype=False)
    assert from_csv[TARGET].tolist() == [1, 0]


def test_les_noms_promise_sont_ramenes_aux_noms_mdp():
    raw = pd.DataFrame({"loc": [3], "v(g)": [1], "iv(G)": [1], "N": [7], "defects": ["true"]})
    df = normalize(raw)
    assert list(df.columns) == [
        "LOC_TOTAL",
        "CYCLOMATIC_COMPLEXITY",
        "DESIGN_COMPLEXITY",
        "HALSTEAD_LENGTH",
        TARGET,
    ]
    assert df[TARGET].tolist() == [1]


def test_le_loader_choisit_l_adapter_selon_l_extension(tmp_path):
    path = tmp_path / "sample.arff"
    path.write_text(ARFF_SAMPLE, encoding="utf-8")
    assert len(DataLoader().load(path)) == 2


def test_format_inconnu_refuse(tmp_path):
    path = tmp_path / "data.xlsx"
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="Format non pris en charge"):
        DataLoader().load(path)


def test_cible_absente_refusee():
    with pytest.raises(ValueError, match="Colonne cible introuvable"):
        normalize(pd.DataFrame({"loc": [1]}))


def test_valeur_de_cible_inconnue_refusee():
    with pytest.raises(ValueError, match="Valeurs de cible inconnues"):
        normalize(pd.DataFrame({"loc": [1], "Defective": ["peut-etre"]}))
