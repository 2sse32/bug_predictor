# Diagramme de classes

Version finale (jour 3), conforme au code. Responsable : Hassan. GitHub affiche ce diagramme directement.

```mermaid
classDiagram
    direction TB

    class DatasetAdapter {
        <<abstract>>
        +read(path) DataFrame
        +load(path) DataFrame
    }
    class CsvAdapter
    class ArffAdapter
    class DataLoader {
        -adapter : DatasetAdapter
        +load(path) DataFrame
    }
    DatasetAdapter <|-- CsvAdapter
    DatasetAdapter <|-- ArffAdapter
    DataLoader o-- DatasetAdapter : Adapter

    class ModelStrategy {
        <<abstract>>
        +name : str
        +param_grid : dict
        +fit(X, y) ModelStrategy
        +predict_proba(X) ndarray
        +predict(X) ndarray
    }
    class LogisticRegressionModel
    class RandomForestModel
    class XGBoostModel
    ModelStrategy <|-- LogisticRegressionModel
    ModelStrategy <|-- RandomForestModel
    ModelStrategy <|-- XGBoostModel

    class HyperparameterOptimizer {
        +scoring : str
        +optimize(pipeline, param_grid, X, y) tuple
    }
    class BugPipelineBuilder {
        +with_data(loader, path) BugPipelineBuilder
        +with_preprocessing(log, scale, smote) BugPipelineBuilder
        +with_model(model) BugPipelineBuilder
        +with_optimizer(optimizer) BugPipelineBuilder
        +with_evaluator(evaluator) BugPipelineBuilder
        +with_split(test_size, random_state) BugPipelineBuilder
        +build() BugPredictionPipeline
    }
    class BugPredictionPipeline {
        +make_estimator() Pipeline
        +run() TrainingResult
    }
    class TrainingResult {
        +model_name : str
        +estimator : Pipeline
        +metrics : dict
        +cv_score : float
    }
    class Evaluator {
        +threshold : float
        +evaluate(y_true, proba) dict
        +plot_confusion_matrix(metrics, path, title)
        +plot_roc_curves(curves, path)
    }
    class Trainer {
        +train_all() list
        +select_best() TrainingResult
        +save(result, path)
        +write_report(best)
    }
    BugPipelineBuilder ..> BugPredictionPipeline : Builder
    BugPredictionPipeline --> DataLoader
    BugPredictionPipeline --> ModelStrategy : Strategy
    BugPredictionPipeline --> HyperparameterOptimizer
    BugPredictionPipeline --> Evaluator
    BugPredictionPipeline ..> TrainingResult
    Trainer --> BugPipelineBuilder

    class Predictor {
        <<Singleton>>
        -_instance : Predictor$
        +get_instance(model_path)$ Predictor
        +reset()$
        +predict(files) PredictResponse
    }
    class SourceFile {
        +filename : str
        +code : str
    }
    class PredictResponse {
        +model : str
        +files : list~FileScore~
        +to_dict() dict
    }
    class FileScore {
        +filename : str
        +score : float
    }
    class FunctionScore {
        +name : str
        +line : int
        +score : float
    }
    Predictor ..> SourceFile
    Predictor ..> PredictResponse
    PredictResponse *-- FileScore
    FileScore *-- FunctionScore
    Trainer ..> Predictor : best_model.joblib
```

Les fonctions sans classe n'apparaissent pas ci-dessus : `utils/preprocessing.py` (`clean`, `split`,
`build_steps`), `utils/features.py` (`extract_features`, `halstead`), les décorateurs `log_call` et `timed`
(`utils/decorators.py`), et l'application Flask (`app/api.py`, `interface/app.py`).
