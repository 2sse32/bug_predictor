# Journal des décisions techniques

Chaque décision indique le contexte, le choix, la preuve et le responsable.
Les chiffres viennent des notebooks `notebooks/01_validation_dataset.ipynb` et
`notebooks/02_prototype_radon.ipynb`, exécutés le 29/11/2026.

---

## D1 — Jeu de données : NASA KC1, version MDP originale

- **Responsable :** M1 — issue #3
- **Choix :** KC1, version « originale » des jeux NASA MDP, téléchargée depuis la copie de sauvegarde
  publiée sur GitHub (`klainfo/NASADefectDataset`, dossier `OriginalData/MDP/KC1.arff`) des jeux
  diffusés par Shepperd et al. (2013). Le fichier est converti tel quel en `data/dataset.csv`.
- **Pourquoi :** jeu public très utilisé en prédiction de défauts ; une ligne = une fonction ;
  21 métriques McCabe et Halstead, qui peuvent être recalculées sur du code Python.
- **Validation (notebook 01) :**

| Contrôle | Résultat |
| --- | --- |
| Lignes (fonctions) | 2 107 |
| Features | 21 + étiquette `Defective` (Y/N) |
| Fonctions défectueuses | 325 (15,4 %) |
| Valeurs manquantes | 0 |
| Valeurs négatives, `LOC_TOTAL = 0` | 0 |
| Doublons exacts | 897 lignes (42,6 %) |
| Groupes identiques à étiquettes contradictoires | 20 |

- **Remarque :** les noms de colonnes sont ceux de NASA MDP (`CYCLOMATIC_COMPLEXITY`…), pas ceux de la
  version PROMISE (`v(g)`…). Le chargeur (`data/loader.py`, pattern Adapter) ramène les deux à un schéma unique.

## D2 — 18 features retenues sur 21

- **Responsable :** M1 + M2 — issues #3 et #4
- **Écartées :** `ESSENTIAL_COMPLEXITY`, `DESIGN_COMPLEXITY`, `BRANCH_COUNT` — aucun calcul équivalent
  fiable sur du code Python.
- **Gardées après vérification :** `HALSTEAD_LEVEL` et `HALSTEAD_CONTENT`. Dans KC1,
  `LEVEL ≈ 1 / DIFFICULTY` pour 99,9 % des lignes et `CONTENT ≈ VOLUME / DIFFICULTY` pour 100 % :
  on peut donc les recalculer.
  Vérifiés aussi : `LENGTH = OPERATORS + OPERANDS`, `ERROR_EST ≈ VOLUME / 3000`, `PROG_TIME ≈ EFFORT / 18` (100 %).

## D3 — Supprimer les doublons avant le découpage train / test

- **Responsable :** M1 — issue #11
- **Problème :** 42,6 % de doublons. S'ils sont répartis entre train et test, le modèle « reconnaît »
  des lignes déjà vues et les scores sont gonflés.
- **Choix :** supprimer les doublons exacts, puis les groupes à étiquettes contradictoires, **avant** le split.
- **Contrôle :** cela donne 1 170 lignes, dont 25,1 % défectueuses. La version nettoyée D'' publiée par
  Shepperd et al. donne 1 162 lignes et 25,3 % : notre nettoyage est cohérent avec la référence.

## D4 — Métriques Halstead calculées par tokens, pas avec radon

- **Responsable :** M2 — issue #4
- **Problème :** radon calcule des métriques Halstead, mais avec une autre convention que KC1 : il ne compte
  comme opérateurs que les opérations arithmétiques, booléennes et de comparaison. Sur 5 937 fonctions de la
  bibliothèque standard Python, la médiane d'opérateurs distincts vaut 1 avec radon contre 9 dans KC1, et le
  volume médian 4,75 contre 186,74. Entraîner sur KC1 et prédire avec radon donnerait des scores sans sens.
- **Choix :** comptage Halstead classique avec le module standard `tokenize` : symboles et mots-clés =
  opérateurs ; identifiants, nombres, chaînes et `True` / `False` / `None` = opérandes.
  radon reste utilisé pour la complexité cyclomatique et le comptage des lignes.
- **Preuve (même corpus) :**

| Médiane | KC1 | radon | tokens (choix) |
| --- | --- | --- | --- |
| Opérateurs distincts | 9 | 1 | 9 |
| Opérandes distinctes | 10 | 2 | 9 |
| Volume | 186,74 | 4,75 | 140,62 |
| Difficulté | 7,50 | 0,50 | 7,43 |

## D5 — Prédiction par fonction, score du fichier = maximum

- **Responsable :** M2 — issues #13 et #15
- **Pourquoi :** KC1 étiquette des fonctions, pas des fichiers.
- **Limite connue :** les fonctions Python sont plus courtes que celles de KC1 (médiane de `LOC_TOTAL` :
  7 contre 19). Le modèle est entraîné sur du code industriel NASA, pas sur du Python. Le score sert à
  **classer** les fonctions d'un projet par risque relatif, pas à donner une probabilité absolue de bug.
  Cette limite doit figurer dans le rapport et la présentation.

## D6 — API en Flask

- **Responsable :** M3 — issue #9
- **Pourquoi :** une seule technologie pour l'API et l'interface, prise en main rapide pour un délai de 4 jours.

---

## Références

- M. Shepperd, Q. Song, Z. Sun, C. Mair, « Data Quality: Some Comments on the NASA Software Defect
  Datasets », *IEEE Transactions on Software Engineering*, vol. 39, n° 9, p. 1208–1215, 2013.
- Copie des jeux NASA MDP : https://github.com/klainfo/NASADefectDataset (consulté le 29/11/2026).
- Fiche OpenML de KC1 : https://www.openml.org/d/1067 (consulté le 29/11/2026).
- radon 6.0.1 : https://radon.readthedocs.io (consulté le 29/11/2026).
