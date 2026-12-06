"""Extraction des 18 features KC1 depuis du code Python (issue #13).

- radon : complexité cyclomatique et comptage des lignes ;
- comptage Halstead classique par tokens (module standard tokenize), car les métriques Halstead
  de radon ne suivent pas la convention de KC1 (décision D4, notebook 02).

Unité : une fonction de premier niveau ou une méthode de classe (les fonctions imbriquées restent
comptées dans leur parente). Un fichier sans aucune fonction est analysé comme un seul bloc
"<module>" (décision D5).
"""

from __future__ import annotations

import ast
import io
import keyword
import math
import textwrap
import token
import tokenize

import pandas as pd
from radon.complexity import cc_visit
from radon.raw import analyze
from radon.visitors import ComplexityVisitor

from data.dataset import FEATURES

ID_COLUMNS = ["file", "function", "line"]
MODULE_BLOCK = "<module>"

_CLOSING = {")", "]", "}"}
_CONSTANTS = {"True", "False", "None"}
_LAYOUT = {
    tokenize.COMMENT,
    tokenize.NL,
    tokenize.NEWLINE,
    tokenize.INDENT,
    tokenize.DEDENT,
    tokenize.ENCODING,
    tokenize.ENDMARKER,
}
# Python >= 3.12 découpe les f-strings en plusieurs tokens : une f-string compte comme une opérande.
_FSTRING_START = getattr(token, "FSTRING_START", None)
_FSTRING_REST = {getattr(token, n) for n in ("FSTRING_MIDDLE", "FSTRING_END") if hasattr(token, n)}


def halstead(source: str) -> dict[str, float]:
    """Les 12 features Halstead, convention classique (tous les tokens)."""
    operators, operands = [], []
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type in _LAYOUT or tok.type in _FSTRING_REST:
            continue
        if tok.type == tokenize.OP:
            if tok.string not in _CLOSING:
                operators.append(tok.string)
        elif tok.type == tokenize.NAME:
            if keyword.iskeyword(tok.string) and tok.string not in _CONSTANTS:
                operators.append(tok.string)
            else:
                operands.append(tok.string)
        elif tok.type in (tokenize.NUMBER, tokenize.STRING) or tok.type == _FSTRING_START:
            operands.append(tok.string)

    h1, h2 = len(set(operators)), len(set(operands))
    n1, n2 = len(operators), len(operands)
    vocabulary, length = h1 + h2, n1 + n2
    volume = length * math.log2(vocabulary) if vocabulary > 1 else 0.0
    difficulty = (h1 / 2) * (n2 / h2) if h2 else 0.0
    effort = difficulty * volume
    return {
        "NUM_UNIQUE_OPERATORS": h1,
        "NUM_UNIQUE_OPERANDS": h2,
        "NUM_OPERATORS": n1,
        "NUM_OPERANDS": n2,
        "HALSTEAD_LENGTH": length,
        "HALSTEAD_VOLUME": volume,
        "HALSTEAD_DIFFICULTY": difficulty,
        "HALSTEAD_EFFORT": effort,
        "HALSTEAD_PROG_TIME": effort / 18,
        "HALSTEAD_ERROR_EST": volume / 3000,
        "HALSTEAD_LEVEL": 1 / difficulty if difficulty else 0.0,
        "HALSTEAD_CONTENT": volume / difficulty if difficulty else 0.0,
    }


def _line_metrics(source: str) -> dict[str, int]:
    raw = analyze(source)
    return {
        "LOC_EXECUTABLE": raw.sloc,
        "LOC_COMMENTS": raw.single_comments,
        "LOC_CODE_AND_COMMENT": raw.comments - raw.single_comments,
        "LOC_BLANK": raw.blank,
    }


def function_metrics(func_source: str) -> dict[str, float]:
    """Les 18 features pour le code source d'UNE fonction, dans l'ordre FEATURES."""
    block = cc_visit(func_source)[0]
    metrics = {
        "LOC_TOTAL": block.endline - block.lineno + 1,
        "CYCLOMATIC_COMPLEXITY": block.complexity,
        **_line_metrics(func_source),
        **halstead(func_source),
    }
    return {name: metrics[name] for name in FEATURES}


def module_metrics(source: str) -> dict[str, float]:
    """Les 18 features pour un fichier sans fonction, traité comme un seul bloc."""
    metrics = {
        "LOC_TOTAL": len(source.splitlines()),
        "CYCLOMATIC_COMPLEXITY": ComplexityVisitor.from_code(source).complexity,
        **_line_metrics(source),
        **halstead(source),
    }
    return {name: metrics[name] for name in FEATURES}


def _iter_functions(body, prefix: str = ""):
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield f"{prefix}{node.name}", node
        elif isinstance(node, ast.ClassDef):
            yield from _iter_functions(node.body, f"{prefix}{node.name}.")


def extract_features(source: str, filename: str = "<code>") -> pd.DataFrame:
    """Une ligne par fonction : colonnes ID_COLUMNS puis FEATURES (ordre de l'entraînement).

    Lève SyntaxError si le code ne se parse pas.
    """
    tree = ast.parse(source)
    lines = source.splitlines()
    rows = []
    for name, node in _iter_functions(tree.body):
        func_source = textwrap.dedent("\n".join(lines[node.lineno - 1 : node.end_lineno]))
        rows.append(
            {
                "file": filename,
                "function": name,
                "line": node.lineno,
                **function_metrics(func_source),
            }
        )
    if not rows and source.strip():
        rows.append(
            {
                "file": filename,
                "function": MODULE_BLOCK,
                "line": 1,
                **module_metrics(source),
            }
        )
    return pd.DataFrame(rows, columns=ID_COLUMNS + FEATURES)
