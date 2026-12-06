# Bug Predictor

![CI](https://github.com/2sse32/bug_predictor/actions/workflows/ci.yml/badge.svg)

Application qui estime le risque de bug de chaque fonction, puis de chaque fichier, d'un code Python,
à partir d'un modèle de Machine Learning entraîné sur le jeu public NASA KC1.

Mini-projet du module Génie Logiciel & IA — FSSM, année universitaire 2026–2027.

> **Version 1.0.** Application complète : modèle entraîné, API de prédiction, interface web,
> 65 tests automatisés (couverture 97 %), intégration continue et image Docker.

## Résultats

Modèle retenu : **Random Forest**, choisi en validation croisée sur le train (ROC-AUC).
Sur le jeu de test (234 fonctions, dont 59 défectueuses) : ROC-AUC de **0,786**, F1 de **0,574**.
Détail : [`docs/results.md`](docs/results.md). Les scores sont un classement relatif des fonctions par
risque, pas une probabilité absolue de bug (le modèle est entraîné sur du code NASA, pas sur du Python).

## Équipe

| Membre | Rôle | Compte GitHub |
| --- | --- | --- |
| M1 — Achraf Mentagui | Data engineer, Product Owner | à compléter |
| M2 — Zakariaa Battahi | ML engineer | à compléter |
| M3 — Hassan Azaouy | Développeur backend | à compléter |
| M4 — Yassine Zahid | Frontend, DevOps, Scrum Master | à compléter |

## Principe

1. Le code soumis est découpé en fonctions.
2. Pour chaque fonction, on calcule 18 métriques de code (lignes, complexité cyclomatique, métriques de Halstead),
   avec les mêmes définitions que le jeu d'entraînement KC1.
3. Le modèle donne un score de risque par fonction ; le score d'un fichier est le maximum de ses fonctions.

Les choix techniques et leurs justifications chiffrées sont dans [`docs/decisions.md`](docs/decisions.md).

**Limite :** KC1 provient de code industriel NASA, pas de code Python. Les scores servent à classer les
fonctions d'un projet par risque relatif, pas à donner une probabilité absolue de bug.

## Installation

```bash
git clone <url-du-depot>
cd bug_predictor
python3.11 -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements-dev.txt   # application + outils de test et de qualité
```

`requirements.txt` ne contient que ce qu'il faut pour exécuter l'application (utilisé par Docker).

## Docker

```bash
docker build -t bug-predictor .
docker run --rm -p 8000:8000 bug-predictor     # puis ouvrir http://localhost:8000
```

L'image contient le modèle entraîné et sert l'interface et l'API avec gunicorn.

## Utilisation

```bash
python -m pipeline.trainer       # entraîne et compare les 3 modèles (~20 s), sauvegarde le meilleur
flask --app interface.app run    # interface + API sur http://127.0.0.1:5000
pytest --cov                     # tests et couverture
```

Le modèle entraîné (`models/best_model.joblib`) est versionné : l'application démarre sans réentraîner.
Résultats chiffrés et figures : [`docs/results.md`](docs/results.md) et `docs/figures/`.

L'interface a un mode simulé, sans modèle : http://127.0.0.1:5000/?mock=1

- `01_validation_dataset.ipynb` : télécharge KC1, le valide et écrit `data/dataset.csv`.
- `02_prototype_radon.ipynb` : prototype de l'extraction des 18 features et comparaison avec KC1.

Le format des requêtes et réponses de l'API est décrit dans [`docs/api_contract.md`](docs/api_contract.md).

## Structure

```
bug_predictor/
├── data/          schéma du jeu (dataset.py), chargement CSV/ARFF (loader.py, Adapter), dataset.csv
├── utils/         prétraitement + SMOTE, extraction des features, métriques, décorateurs
├── core/          interface ModelStrategy, 3 modèles (Strategy), recherche d'hyperparamètres
├── pipeline/      Builder du pipeline, entraînement, évaluation
├── models/        modèle retenu (best_model.joblib)
├── app/           API Flask, contrat JSON, prédicteur (Singleton)
├── interface/     page web (HTML, CSS, JavaScript)
├── tests/         tests pytest
├── notebooks/     validation du jeu et prototype des features
└── docs/          décisions, résultats, contrat de l'API, UML (Mermaid), maquette
```

## Contribuer

Voir [`CONTRIBUTING.md`](CONTRIBUTING.md) : une issue par tâche, une branche par issue, une PR relue par
un autre membre, Conventional Commits.

## Données

NASA MDP KC1 — M. Shepperd, Q. Song, Z. Sun, C. Mair, « Data Quality: Some Comments on the NASA Software
Defect Datasets », *IEEE TSE*, 39(9), 2013. Copie utilisée : https://github.com/klainfo/NASADefectDataset
