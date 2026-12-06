# Résultats de l'entraînement

Généré par `python -m pipeline.trainer` le 06/12/2026 à 02:11.

- Données : 2107 lignes -> 1170 (897 doublons, 40 en conflit retirés) ; 25.1% défectueuses.
- Split stratifié 80 / 20 (graine 42) ; SMOTE sur le train uniquement ; grille d'hyperparamètres en validation croisée 5 plis sur le train (ROC-AUC).
- Jeu de test : 234 fonctions, dont 59 défectueuses.

| Modèle | ROC-AUC (CV, train) | Accuracy | Precision | Recall | F1 | ROC-AUC | Paramètres retenus |
| --- | --- | --- | --- | --- | --- | --- | --- |
| logistic_regression | 0.712 | 0.603 | 0.356 | 0.712 | 0.475 | 0.706 | C=0.1 |
| random_forest | 0.712 | 0.778 | 0.556 | 0.593 | 0.574 | 0.786 | max_depth=None, min_samples_leaf=1 |
| xgboost | 0.711 | 0.765 | 0.534 | 0.525 | 0.530 | 0.760 | learning_rate=0.05, max_depth=5 |

**Modèle retenu : random_forest** (meilleur ROC-AUC en validation croisée sur le train), sauvegardé dans `models/best_model.joblib`. Les colonnes Accuracy à ROC-AUC sont mesurées sur le jeu de test, qui n'a servi à aucun choix.

Precision, recall et F1 concernent la classe défectueuse, au seuil de 0,5.

Figures : `docs/figures/roc_curves.png` et `docs/figures/confusion_<modèle>.png`.
