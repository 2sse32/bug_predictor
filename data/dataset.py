"""Schéma du jeu de données KC1 utilisé par tout le projet.

Les noms de colonnes de référence sont ceux de NASA MDP (fichier data/dataset.csv).
Voir docs/decisions.md, décisions D1 et D2.
"""

from pathlib import Path

DATASET_PATH = Path(__file__).resolve().parent / "dataset.csv"

TARGET = "defective"

# Les 18 features recalculables sur du code Python, dans l'ordre d'entraînement.
FEATURES = [
    "LOC_BLANK",
    "LOC_CODE_AND_COMMENT",
    "LOC_COMMENTS",
    "CYCLOMATIC_COMPLEXITY",
    "LOC_EXECUTABLE",
    "HALSTEAD_CONTENT",
    "HALSTEAD_DIFFICULTY",
    "HALSTEAD_EFFORT",
    "HALSTEAD_ERROR_EST",
    "HALSTEAD_LENGTH",
    "HALSTEAD_LEVEL",
    "HALSTEAD_PROG_TIME",
    "HALSTEAD_VOLUME",
    "NUM_OPERANDS",
    "NUM_OPERATORS",
    "NUM_UNIQUE_OPERANDS",
    "NUM_UNIQUE_OPERATORS",
    "LOC_TOTAL",
]

# Features de KC1 sans équivalent fiable sur du code Python (décision D2).
DROPPED_FEATURES = ["ESSENTIAL_COMPLEXITY", "DESIGN_COMPLEXITY", "BRANCH_COUNT"]

# Noms de la version PROMISE de KC1 -> noms MDP. Les clés sont en minuscules :
# la comparaison ignore la casse (PC1 écrit par exemple "iv(G)" et "N").
PROMISE_TO_MDP = {
    "loc": "LOC_TOTAL",
    "v(g)": "CYCLOMATIC_COMPLEXITY",
    "ev(g)": "ESSENTIAL_COMPLEXITY",
    "iv(g)": "DESIGN_COMPLEXITY",
    "n": "HALSTEAD_LENGTH",
    "v": "HALSTEAD_VOLUME",
    "l": "HALSTEAD_LEVEL",
    "d": "HALSTEAD_DIFFICULTY",
    "i": "HALSTEAD_CONTENT",
    "e": "HALSTEAD_EFFORT",
    "b": "HALSTEAD_ERROR_EST",
    "t": "HALSTEAD_PROG_TIME",
    "locode": "LOC_EXECUTABLE",
    "locomment": "LOC_COMMENTS",
    "loblank": "LOC_BLANK",
    "loccodeandcomment": "LOC_CODE_AND_COMMENT",
    "uniq_op": "NUM_UNIQUE_OPERATORS",
    "uniq_opnd": "NUM_UNIQUE_OPERANDS",
    "total_op": "NUM_OPERATORS",
    "total_opnd": "NUM_OPERANDS",
    "branchcount": "BRANCH_COUNT",
}

# Noms possibles de la colonne cible selon la source.
TARGET_ALIASES = {"defective", "defects", "problems"}
