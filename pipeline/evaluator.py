"""Évaluation d'un modèle et figures (matrice de confusion, courbes ROC)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from utils.metrics import compute_metrics  # noqa: E402


class Evaluator:
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def evaluate(self, y_true, proba) -> dict:
        return compute_metrics(y_true, proba, self.threshold)

    def plot_confusion_matrix(self, metrics: dict, path: str | Path, title: str) -> Path:
        cm = metrics["confusion_matrix"]
        values = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
        fig, ax = plt.subplots(figsize=(4.2, 3.8))
        ax.imshow(values, cmap="Blues")
        for i in range(2):
            for j in range(2):
                color = "white" if values[i][j] > max(map(max, values)) / 2 else "black"
                ax.text(j, i, values[i][j], ha="center", va="center", fontsize=14, color=color)
        ax.set_xticks([0, 1], ["Non défectueuse", "Défectueuse"])
        ax.set_yticks([0, 1], ["Non défectueuse", "Défectueuse"])
        ax.set_xlabel("Prédiction")
        ax.set_ylabel("Réalité")
        ax.set_title(title)
        return _save(fig, path)

    def plot_roc_curves(self, curves: list[tuple[str, object, object]], path: str | Path) -> Path:
        """curves : liste de (nom du modèle, y_true, probabilités)."""
        fig, ax = plt.subplots(figsize=(5, 4.5))
        for name, y_true, proba in curves:
            fpr, tpr, _ = roc_curve(y_true, proba)
            auc = compute_metrics(y_true, proba, self.threshold)["roc_auc"]
            ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")
        ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Hasard")
        ax.set_xlabel("Taux de faux positifs")
        ax.set_ylabel("Taux de vrais positifs (recall)")
        ax.set_title("Courbes ROC sur le jeu de test")
        ax.legend(loc="lower right", fontsize=8)
        return _save(fig, path)


def _save(fig, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
