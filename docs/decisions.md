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

## D7 — Prétraitement dans le modèle, choix du modèle en validation croisée

- **Responsables :** Achraf (prétraitement, issue #11) et Zakariaa (entraînement, issue #12)
- **Pipeline sauvegardé :** log(1 + x) → standardisation → SMOTE → modèle, dans un pipeline imblearn.
  Le SMOTE n'est appliqué que pendant `fit`, donc seulement sur le train, y compris dans chaque pli de
  validation croisée. La même transformation log + standardisation est réappliquée telle quelle à
  l'inférence, car elle est enregistrée dans `models/best_model.joblib`.
- **Choix du modèle :** sur le ROC-AUC moyen en validation croisée à 5 plis **sur le train**, jamais sur le
  test. Le ROC-AUC mesure la qualité du classement par risque, qui est l'usage de l'outil (décision D5).
  Une première version choisissait sur le F1 du jeu de test : écartée, car elle gonflait les résultats annoncés.
- **Résultats** (`python -m pipeline.trainer`, test de 234 fonctions dont 59 défectueuses) :

| Modèle | ROC-AUC (CV, train) | Accuracy | Precision | Recall | F1 | ROC-AUC (test) |
| --- | --- | --- | --- | --- | --- | --- |
| Régression logistique | 0,712 | 0,603 | 0,356 | 0,712 | 0,475 | 0,706 |
| Random Forest | 0,712 | 0,778 | 0,556 | 0,593 | 0,574 | 0,786 |
| XGBoost | 0,711 | 0,765 | 0,534 | 0,525 | 0,530 | 0,760 |

- **Lecture honnête :** en validation croisée, les 3 modèles sont à égalité (écart de 0,001). Random Forest
  est retenu (0,7124 contre 0,7120 et 0,7112), et c'est aussi le meilleur sur le test. Avec un ROC-AUC de 0,79,
  le modèle classe nettement mieux que le hasard (0,5) mais reste imparfait : il manque 24 des 59 fonctions
  défectueuses du test au seuil de 0,5.

## D8 — Interface fonctionnelle sans réseau

- **Responsable :** Yassine (issue #16)
- **Problème constaté au test :** sans accès à internet, Bootstrap (chargé depuis un CDN) ne se charge pas ;
  la page affichait alors à tort le bandeau « mode simulé », les onglets ne marchaient plus et les barres de
  risque perdaient leurs couleurs. Risque réel pour la démonstration.
- **Choix :** Bootstrap ne sert qu'à l'apparence. Onglets, affichage et masquage, couleurs du risque :
  gérés par `app.js` et `style.css`. Vérifié dans un navigateur sans réseau.
- **Même serveur pour l'interface et l'API** (`flask --app interface.app run`) : pas de configuration CORS.

## D9 — UML final en Mermaid

- **Responsable :** Hassan (UML final, jour 3)
- **Problème :** les diagrammes PlantUML du jour 1 demandent un outil externe pour être affichés, et ils
  ne correspondaient plus au code (par exemple, les classes `Preprocessor` et `FeatureExtractor` sont
  devenues des fonctions).
- **Choix :** diagramme de classes et diagrammes de séquence réécrits en Mermaid d'après le code réel
  (`docs/uml/classes.md`, `docs/uml/sequences.md`). GitHub les affiche directement ; les images PNG sont
  exportées pour le rapport. Le diagramme de cas d'utilisation PlantUML du jour 1 reste valable.

## D10 — Dépendances séparées et image Docker

- **Responsable :** Yassine (issue #19)
- **Choix :** `requirements.txt` ne contient que l'exécution (dont gunicorn) ; `requirements-dev.txt`
  ajoute tests, qualité et Jupyter. L'image Docker installe seulement le premier, ce qui la garde légère ;
  la CI installe le second.
- **Image :** `python:3.11-slim`, bibliothèque OpenMP (`libgomp1`) requise par XGBoost, utilisateur non
  administrateur, gunicorn sur le port 8000, vérification de santé sur `/health`.

---

## Références

- M. Shepperd, Q. Song, Z. Sun, C. Mair, « Data Quality: Some Comments on the NASA Software Defect
  Datasets », *IEEE Transactions on Software Engineering*, vol. 39, n° 9, p. 1208–1215, 2013.
- Copie des jeux NASA MDP : https://github.com/klainfo/NASADefectDataset (consulté le 29/11/2026).
- Fiche OpenML de KC1 : https://www.openml.org/d/1067 (consulté le 29/11/2026).
- radon 6.0.1 : https://radon.readthedocs.io (consulté le 29/11/2026).
