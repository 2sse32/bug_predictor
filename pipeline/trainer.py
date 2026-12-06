"""Entraîne les 3 modèles, les compare, sauvegarde le meilleur et écrit les résultats.

Lancement :  python -m pipeline.trainer
Sorties :
    models/best_model.joblib   modèle retenu (pipeline complet + métadonnées)
    docs/results.md            tableau comparatif et choix du modèle
    docs/metrics.csv           mêmes chiffres, pour le rapport
    docs/figures/              matrices de confusion et courbes ROC
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import sklearn

from core import LogisticRegressionModel, RandomForestModel, XGBoostModel
from core.model import ModelStrategy
from core.optimizer import HyperparameterOptimizer
from data.dataset import FEATURES
from pipeline.evaluator import Evaluator
from pipeline.pipeline_builder import BugPipelineBuilder, TrainingResult
from utils.decorators import log_call, timed
from utils.metrics import METRIC_NAMES

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "best_model.joblib"
DOCS = ROOT / "docs"


class Trainer:
    def __init__(self, strategies: list[ModelStrategy] | None = None, optimize: bool = True):
        self.strategies = strategies or [
            LogisticRegressionModel(),
            RandomForestModel(),
            XGBoostModel(),
        ]
        self.optimizer = HyperparameterOptimizer() if optimize else None
        self.evaluator = Evaluator()
        self.results: list[TrainingResult] = []

    @log_call
    @timed
    def train_all(self) -> list[TrainingResult]:
        self.results = [
            BugPipelineBuilder()
            .with_model(strategy)
            .with_optimizer(self.optimizer)
            .with_evaluator(self.evaluator)
            .build()
            .run()
            for strategy in self.strategies
        ]
        return self.results

    def comparison(self) -> pd.DataFrame:
        rows = []
        for r in self.results:
            cm = r.metrics["confusion_matrix"]
            rows.append(
                {
                    "modele": r.model_name,
                    **{m: round(r.metrics[m], 3) for m in METRIC_NAMES},
                    "roc_auc_cv": None if r.cv_score is None else round(r.cv_score, 3),
                    "tp": cm["tp"],
                    "fn": cm["fn"],
                    "fp": cm["fp"],
                    "tn": cm["tn"],
                    "parametres": r.best_params,
                }
            )
        return pd.DataFrame(rows)

    def select_best(self) -> TrainingResult:
        """Meilleur ROC-AUC en validation croisée sur le train (décision D7).

        Le jeu de test ne sert qu'à mesurer : choisir le modèle sur le test gonflerait les
        résultats annoncés.
        """
        return max(self.results, key=lambda r: r.cv_score if r.cv_score is not None else -1.0)

    def save(self, result: TrainingResult, path: Path = MODEL_PATH) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        bundle = {
            "pipeline": result.estimator,
            "model_name": result.model_name,
            "features": list(FEATURES),
            "threshold": self.evaluator.threshold,
            "metrics": {m: float(result.metrics[m]) for m in METRIC_NAMES},
            "best_params": result.best_params,
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "sklearn_version": sklearn.__version__,
        }
        joblib.dump(bundle, path)
        return path

    def write_report(self, best: TrainingResult, docs: Path = DOCS) -> None:
        figures = docs / "figures"
        table = self.comparison()
        table.drop(columns="parametres").to_csv(docs / "metrics.csv", index=False)

        for r in self.results:
            self.evaluator.plot_confusion_matrix(
                r.metrics,
                figures / f"confusion_{r.model_name}.png",
                f"Matrice de confusion — {r.model_name}",
            )
        self.evaluator.plot_roc_curves(
            [(r.model_name, r.y_test, r.proba_test) for r in self.results],
            figures / "roc_curves.png",
        )

        c = best.cleaning
        lines = [
            "# Résultats de l'entraînement",
            "",
            f"Généré par `python -m pipeline.trainer` le {datetime.now():%d/%m/%Y à %H:%M}.",
            "",
            f"- Données : {c}.",
            "- Split stratifié 80 / 20 (graine 42) ; SMOTE sur le train uniquement ;"
            " grille d'hyperparamètres en validation croisée 5 plis sur le train (ROC-AUC).",
            f"- Jeu de test : {len(best.y_test)} fonctions, "
            f"dont {int(best.y_test.sum())} défectueuses.",
            "",
            "| Modèle | ROC-AUC (CV, train) | Accuracy | Precision | Recall | F1 | ROC-AUC "
            "| Paramètres retenus |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for _, row in table.iterrows():
            params = ", ".join(f"{k}={v}" for k, v in row["parametres"].items()) or "défaut"
            lines.append(
                f"| {row['modele']} | {row['roc_auc_cv']:.3f} | {row['accuracy']:.3f} | "
                f"{row['precision']:.3f} | {row['recall']:.3f} | {row['f1']:.3f} | "
                f"{row['roc_auc']:.3f} | {params} |"
            )
        lines += [
            "",
            f"**Modèle retenu : {best.model_name}** (meilleur ROC-AUC en validation croisée sur le"
            " train), sauvegardé dans `models/best_model.joblib`. Les colonnes Accuracy à ROC-AUC"
            " sont mesurées sur le jeu de test, qui n'a servi à aucun choix.",
            "",
            "Precision, recall et F1 concernent la classe défectueuse, au seuil de 0,5.",
            "",
            "Figures : `docs/figures/roc_curves.png` et `docs/figures/confusion_<modèle>.png`.",
        ]
        (docs / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    trainer = Trainer()
    trainer.train_all()
    best = trainer.select_best()
    trainer.save(best)
    trainer.write_report(best)
    print(trainer.comparison().drop(columns="parametres").to_string(index=False))
    print(f"\nModèle retenu : {best.model_name} -> {MODEL_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
