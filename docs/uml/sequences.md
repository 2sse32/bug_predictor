# Diagrammes de séquence

Version finale (jour 3), conforme au code. Responsable : Hassan.

## Prédiction (POST /predict)

```mermaid
sequenceDiagram
    actor U as Utilisateur
    participant I as Interface (app.js)
    participant A as API Flask
    participant S as schemas
    participant P as Predictor (Singleton)
    participant F as utils.features
    participant M as Modèle (pipeline)

    U->>I: colle du code ou choisit des fichiers .py
    I->>A: POST /predict {files}
    A->>S: parse_predict_request(corps)
    alt requête invalide (vide, trop de fichiers, syntaxe)
        S-->>A: ValidationError
        A-->>I: 400 {error}
        I-->>U: message d'erreur
    else requête valide
        S-->>A: liste de SourceFile
        A->>P: predict(files)
        loop pour chaque fichier
            P->>F: extract_features(code)
            F-->>P: une ligne par fonction, 18 features
            P->>M: predict_proba(features)
            M-->>P: score de chaque fonction
        end
        P-->>A: PredictResponse (score fichier = max des fonctions)
        A-->>I: 200, JSON trié par risque
        I-->>U: tableau des fichiers et fonctions classés
    end
```

## Entraînement (python -m pipeline.trainer)

```mermaid
sequenceDiagram
    participant T as Trainer
    participant B as BugPipelineBuilder
    participant BP as BugPredictionPipeline
    participant L as DataLoader (Adapter)
    participant PR as preprocessing
    participant O as HyperparameterOptimizer
    participant E as Evaluator

    loop pour chaque stratégie (LogReg, Random Forest, XGBoost)
        T->>B: with_model(stratégie).with_optimizer(...).build()
        B-->>T: BugPredictionPipeline
        T->>BP: run()
        BP->>L: load(dataset.csv)
        L-->>BP: DataFrame au schéma commun
        BP->>PR: clean() puis split() stratifié 80/20
        BP->>O: optimize(pipeline, param_grid, X_train, y_train)
        Note over O: validation croisée 5 plis,<br/>SMOTE refait dans chaque pli
        O-->>BP: meilleur pipeline, ROC-AUC moyen
        BP->>E: evaluate(y_test, probabilités)
        E-->>BP: métriques du test
        BP-->>T: TrainingResult
    end
    T->>T: select_best() sur le ROC-AUC en validation croisée
    T->>T: save() vers models/best_model.joblib
    T->>T: write_report() : results.md, metrics.csv, figures
```
