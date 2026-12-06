"""Contrat JSON de l'API (issue #9). Exemples complets : docs/api_contract.md.

Requête POST /predict :
    {"files": [{"filename": "panier.py", "code": "def total(...): ..."}]}
Réponse 200 :
    {"model": "random_forest",
     "files": [{"filename": "panier.py", "score": 0.81,
                "functions": [{"name": "Panier.total", "line": 3, "score": 0.81}]}]}
Fichiers et fonctions sont triés du plus risqué au moins risqué.
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, field

MAX_FILES = 20
MAX_TOTAL_CHARS = 500_000


class ValidationError(ValueError):
    """Requête invalide : l'API répond 400 avec ce message."""


@dataclass(frozen=True)
class SourceFile:
    filename: str
    code: str


@dataclass
class FunctionScore:
    name: str
    line: int
    score: float


@dataclass
class FileScore:
    filename: str
    score: float
    functions: list[FunctionScore] = field(default_factory=list)


@dataclass
class PredictResponse:
    model: str
    files: list[FileScore]

    def to_dict(self) -> dict:
        files = sorted(self.files, key=lambda f: f.score, reverse=True)
        for f in files:
            f.functions.sort(key=lambda fn: fn.score, reverse=True)
        return {"model": self.model, "files": [asdict(f) for f in files]}


def parse_predict_request(payload) -> list[SourceFile]:
    """Valide le corps de POST /predict et renvoie les fichiers à analyser."""
    if not isinstance(payload, dict) or not isinstance(payload.get("files"), list):
        raise ValidationError('Le corps doit être un objet JSON avec une liste "files".')
    items = payload["files"]
    if not items:
        raise ValidationError('La liste "files" est vide.')
    if len(items) > MAX_FILES:
        raise ValidationError(f"Trop de fichiers : {len(items)} (maximum {MAX_FILES}).")

    files, total = [], 0
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValidationError(f"files[{index}] doit être un objet.")
        filename = item.get("filename") or f"code_{index + 1}.py"
        code = item.get("code")
        if not isinstance(filename, str) or not isinstance(code, str):
            raise ValidationError(f'files[{index}] : "filename" et "code" doivent être du texte.')
        if not code.strip():
            raise ValidationError(f"{filename} : le code est vide.")
        total += len(code)
        if total > MAX_TOTAL_CHARS:
            raise ValidationError(f"Code trop volumineux (maximum {MAX_TOTAL_CHARS} caractères).")
        try:
            ast.parse(code)
        except SyntaxError as exc:
            raise ValidationError(
                f"{filename} : code Python invalide, ligne {exc.lineno} ({exc.msg})."
            )
        files.append(SourceFile(filename=filename, code=code))
    return files
