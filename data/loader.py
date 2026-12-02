"""Chargement du jeu de données avec le design pattern Adapter.

Problème : les jeux NASA existent en CSV et en ARFF, avec deux conventions de noms de colonnes
(MDP : "CYCLOMATIC_COMPLEXITY" ; PROMISE : "v(g)") et une cible codée Y/N, true/false ou 0/1.
Solution : chaque format a son adapter, qui renvoie toujours le même DataFrame :
colonnes aux noms MDP et cible TARGET en entiers 0/1. Le reste du projet ne connaît que ce format.
"""

from __future__ import annotations

import io
from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd
from scipy.io import arff

from data.dataset import DATASET_PATH, PROMISE_TO_MDP, TARGET, TARGET_ALIASES

_POSITIVE_LABELS = {"y", "yes", "true", "1"}
_NEGATIVE_LABELS = {"n", "no", "false", "0"}


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Ramène un DataFrame brut au schéma commun (noms MDP, cible 0/1)."""
    renamed = {}
    for column in df.columns:
        key = str(column).strip().lower()
        if key in TARGET_ALIASES:
            renamed[column] = TARGET
        elif key in PROMISE_TO_MDP:
            renamed[column] = PROMISE_TO_MDP[key]
        else:
            renamed[column] = str(column).strip().upper()
    df = df.rename(columns=renamed)

    if TARGET not in df.columns:
        raise ValueError(f"Colonne cible introuvable ; noms acceptés : {sorted(TARGET_ALIASES)}")

    labels = df[TARGET].map(lambda v: v.decode() if isinstance(v, bytes) else v)
    labels = labels.astype(str).str.strip().str.lower()
    unknown = set(labels) - _POSITIVE_LABELS - _NEGATIVE_LABELS
    if unknown:
        raise ValueError(f"Valeurs de cible inconnues : {sorted(unknown)}")
    df[TARGET] = labels.isin(_POSITIVE_LABELS).astype(int)
    return df


class DatasetAdapter(ABC):
    """Interface commune : lire un fichier et renvoyer un DataFrame au schéma commun."""

    @abstractmethod
    def read(self, path: Path) -> pd.DataFrame:
        """Lit le fichier dans son format d'origine, sans transformation."""

    def load(self, path: str | Path) -> pd.DataFrame:
        return normalize(self.read(Path(path)))


class CsvAdapter(DatasetAdapter):
    def read(self, path: Path) -> pd.DataFrame:
        return pd.read_csv(path)


class ArffAdapter(DatasetAdapter):
    def read(self, path: Path) -> pd.DataFrame:
        text = path.read_text(encoding="utf-8")
        data, _ = arff.loadarff(io.StringIO(text))
        return pd.DataFrame(data)


class DataLoader:
    """Choisit l'adapter selon l'extension du fichier, ou utilise celui qu'on lui donne."""

    ADAPTERS = {".csv": CsvAdapter, ".arff": ArffAdapter}

    def __init__(self, adapter: DatasetAdapter | None = None):
        self.adapter = adapter

    def load(self, path: str | Path = DATASET_PATH) -> pd.DataFrame:
        path = Path(path)
        adapter = self.adapter or self._adapter_for(path)
        return adapter.load(path)

    @classmethod
    def _adapter_for(cls, path: Path) -> DatasetAdapter:
        try:
            return cls.ADAPTERS[path.suffix.lower()]()
        except KeyError:
            supported = ", ".join(cls.ADAPTERS)
            raise ValueError(f"Format non pris en charge : {path.suffix} (attendu : {supported})")
