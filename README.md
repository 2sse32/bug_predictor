# Bug Predictor

Application qui estime le risque de bug de chaque fonction, puis de chaque fichier, d'un code Python,
à partir d'un modèle de Machine Learning entraîné sur le jeu public NASA KC1.

Mini-projet du module Génie Logiciel & IA — FSSM, année universitaire 2026–2027.

> **État : jour 1 sur 4.** Le jeu de données est validé, l'extraction des features prototypée,
> le chargement des données, les 3 modèles et le squelette de l'API sont en place et testés.
> L'entraînement, la prédiction réelle et l'interface arrivent aux jours 2 et 3.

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
pip install -r requirements.txt
```

## Utilisation (jour 1)

```bash
pytest --cov                     # tests et couverture
flask --app app.api run          # API : GET /health, POST /predict (503 tant que le modèle n'existe pas)
jupyter notebook notebooks/      # notebooks de validation
```

- `01_validation_dataset.ipynb` : télécharge KC1, le valide et écrit `data/dataset.csv`.
- `02_prototype_radon.ipynb` : prototype de l'extraction des 18 features et comparaison avec KC1.

Le format des requêtes et réponses de l'API est décrit dans [`docs/api_contract.md`](docs/api_contract.md).

## Structure

```
bug_predictor/
├── data/          schéma du jeu (dataset.py), chargement CSV/ARFF (loader.py, Adapter), dataset.csv
├── core/          interface ModelStrategy et 3 modèles (Strategy)
├── app/           API Flask et contrat JSON
├── tests/         tests pytest
├── notebooks/     validation du jeu et prototype des features
└── docs/          décisions techniques, contrat de l'API, UML, maquette
```

`pipeline/`, `utils/` et `interface/` arrivent aux jours 2 et 3.

## Contribuer

Voir [`CONTRIBUTING.md`](CONTRIBUTING.md) : une issue par tâche, une branche par issue, une PR relue par
un autre membre, Conventional Commits.

## Données

NASA MDP KC1 — M. Shepperd, Q. Song, Z. Sun, C. Mair, « Data Quality: Some Comments on the NASA Software
Defect Datasets », *IEEE TSE*, 39(9), 2013. Copie utilisée : https://github.com/klainfo/NASADefectDataset
