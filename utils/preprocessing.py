"""Prétraitement des données (issue #11).

1. clean()       : retire doublons et étiquettes contradictoires AVANT le split (décision D3).
2. split()       : découpage train / test stratifié.
3. build_steps() : étapes log + standardisation + SMOTE, placées dans le pipeline du modèle.

Pourquoi des étapes de pipeline et pas un DataFrame transformé à l'avance : le pipeline imblearn
applique SMOTE uniquement pendant fit(), donc seulement sur le train ; et le modèle sauvegardé
contient la même transformation log + standardisation, réappliquée à l'identique à l'inférence.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from data.dataset import FEATURES, TARGET


@dataclass
class CleaningReport:
    initial_rows: int
    duplicates_removed: int
    conflicting_removed: int
    final_rows: int
    defective_rate: float

    def __str__(self) -> str:
        return (
            f"{self.initial_rows} lignes -> {self.final_rows} "
            f"({self.duplicates_removed} doublons, "
            f"{self.conflicting_removed} en conflit retirés) ; "
            f"{self.defective_rate:.1%} défectueuses"
        )


def clean(df: pd.DataFrame, features: list[str] = FEATURES) -> tuple[pd.DataFrame, CleaningReport]:
    """Garde les features utiles, retire les doublons puis les lignes contradictoires."""
    data = df[features + [TARGET]]
    initial = len(data)

    data = data.drop_duplicates()
    after_dedup = len(data)

    labels_per_group = data.groupby(features)[TARGET].transform("nunique")
    data = data[labels_per_group == 1].reset_index(drop=True)

    report = CleaningReport(
        initial_rows=initial,
        duplicates_removed=initial - after_dedup,
        conflicting_removed=after_dedup - len(data),
        final_rows=len(data),
        defective_rate=float(data[TARGET].mean()),
    )
    return data, report


def split(
    df: pd.DataFrame,
    features: list[str] = FEATURES,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """Split stratifié : même proportion de fonctions défectueuses dans le train et le test."""
    return train_test_split(
        df[features],
        df[TARGET],
        test_size=test_size,
        stratify=df[TARGET],
        random_state=random_state,
    )


def log_transform(X):
    """log(1 + x) : les métriques de code sont très asymétriques (quelques fonctions énormes)."""
    return np.log1p(np.clip(X, 0, None))


def build_steps(
    log: bool = True, scale: bool = True, smote: bool = True, random_state: int = 42
) -> list[tuple[str, object]]:
    """Étapes de prétraitement à placer avant le modèle dans un pipeline imblearn."""
    steps: list[tuple[str, object]] = []
    if log:
        steps.append(("log", FunctionTransformer(log_transform, feature_names_out="one-to-one")))
    if scale:
        steps.append(("scale", StandardScaler()))
    if smote:
        steps.append(("smote", SMOTE(random_state=random_state)))
    return steps
