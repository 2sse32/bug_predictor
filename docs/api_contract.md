# Contrat de l'API

Figé au jour 1 (issue #9, Hassan). L'interface (Yassine) se code contre ce contrat avant que le modèle existe.
Toute modification se discute en équipe et met à jour ce fichier et `app/schemas.py`.

## `GET /health`

```json
{"status": "ok", "model_loaded": true}
```

## `POST /predict`

Requête, `Content-Type: application/json`. Le code collé et les fichiers téléversés utilisent le même format :
l'interface lit le contenu des fichiers `.py` et l'envoie comme texte.

```json
{
  "files": [
    {"filename": "panier.py", "code": "class Panier:\n    def total(self, prix):\n        return sum(prix)\n"},
    {"filename": "stats.py", "code": "def moyenne(v):\n    return sum(v) / len(v)\n"}
  ]
}
```

`filename` est facultatif (par défaut `code_1.py`, `code_2.py`…). Limites : 20 fichiers, 500 000 caractères au total.

Réponse 200 — fichiers et fonctions triés du plus risqué au moins risqué ; le score d'un fichier est le
maximum de ses fonctions (décision D5) :

```json
{
  "model": "random_forest",
  "files": [
    {
      "filename": "panier.py",
      "score": 0.81,
      "functions": [{"name": "Panier.total", "line": 2, "score": 0.81}]
    },
    {
      "filename": "stats.py",
      "score": 0.34,
      "functions": [{"name": "moyenne", "line": 1, "score": 0.34}]
    }
  ]
}
```

Les scores de cet exemple sont fictifs. Ils servent à classer les fonctions par risque relatif.

## Erreurs

| Code | Cas | Corps |
| --- | --- | --- |
| 400 | Corps invalide, liste vide, code vide, trop de fichiers, code Python qui ne se parse pas | `{"error": "stats.py : code Python invalide, ligne 3 (invalid syntax)."}` |
| 503 | Modèle pas encore chargé | `{"error": "Modèle pas encore disponible."}` |

## Essai rapide

```bash
flask --app app.api run
curl -X POST http://127.0.0.1:5000/predict -H "Content-Type: application/json" \
     -d '{"files": [{"filename": "a.py", "code": "def f(x):\n    return x + 1\n"}]}'
```
