# Bug Predictor

Application qui estime le risque de bug de chaque fonction, puis de chaque fichier, d'un code Python,
à partir d'un modèle de Machine Learning entraîné sur le jeu public NASA KC1.

Mini-projet du module Génie Logiciel & IA — FSSM, année universitaire 2026–2027.

> **État : sprint 1 (fondations) en cours.** Le jeu de données est validé et l'extraction des features
> est prototypée. Le pipeline, l'API et l'interface arrivent aux sprints 2 et 3.

## Équipe

| Membre | Rôle | Compte GitHub |
| --- | --- | --- |
| M1 | Data engineer, Product Owner | à compléter |
| M2 | ML engineer | à compléter |
| M3 | Développeur backend | à compléter |
| M4 | Frontend, DevOps, Scrum Master | à compléter |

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

## Utilisation (sprint 1)

```bash
jupyter notebook notebooks/
```

- `01_validation_dataset.ipynb` : télécharge KC1, le valide et écrit `data/dataset.csv`.
- `02_prototype_radon.ipynb` : prototype de l'extraction des 18 features et comparaison avec KC1.

## Structure

```
bug_predictor/
├── data/          jeu de données (dataset.csv) et chargement
├── notebooks/     exploration et validations
└── docs/          décisions techniques, UML, maquette
```

La structure complète (pipeline, core, app, interface, tests) est ajoutée au fil des sprints.

## Contribuer

Voir [`CONTRIBUTING.md`](CONTRIBUTING.md) : une issue par tâche, une branche par issue, une PR relue par
un autre membre, Conventional Commits.

## Données

NASA MDP KC1 — M. Shepperd, Q. Song, Z. Sun, C. Mair, « Data Quality: Some Comments on the NASA Software
Defect Datasets », *IEEE TSE*, 39(9), 2013. Copie utilisée : https://github.com/klainfo/NASADefectDataset
