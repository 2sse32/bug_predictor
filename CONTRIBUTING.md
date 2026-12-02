# Règles de contribution

## Cycle d'une tâche

1. Chaque tâche a une **issue GitHub**, assignée à **un seul** membre.
2. Créer une branche depuis `develop` :
   - `feature/<n°-issue>-<nom-court>` (ex. `feature/7-loader-adapter`)
   - `fix/<nom-court>` pour une correction
3. Coder **et** écrire les tests correspondants.
4. Ouvrir une Pull Request vers `develop`, avec `Closes #<n°>` dans la description.
5. Un autre membre relit la PR (binômes de revue : M1 ↔ M2, M3 ↔ M4).
6. Merge seulement si la CI est verte et la revue approuvée.

`main` ne reçoit que des versions stables, depuis `develop`, avec un tag (`v1.0`).

## Messages de commit (Conventional Commits)

| Préfixe | Usage |
| --- | --- |
| `feat:` | nouvelle fonctionnalité |
| `fix:` | correction de bug |
| `test:` | ajout ou modification de tests |
| `docs:` | documentation, rapport, UML |
| `refactor:` | restructuration sans changement de comportement |

Exemple : `feat(data): chargement ARFF et CSV via un Adapter`

Commits petits et fréquents. Un commit = un changement cohérent.

## Authenticité de l'historique

Chaque membre committe **depuis son propre compte GitHub**, sur ses propres issues.
Pas de commit au nom d'un autre membre, pas de réécriture d'auteur.

## Qualité

- Style : `black` puis `flake8` avant chaque commit.
- Tests : `pytest` doit passer localement avant d'ouvrir une PR.
- Objectif de couverture : ≥ 70 %.
