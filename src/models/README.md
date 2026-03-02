# src/models/

Model training, hyperparameter tuning, and evaluation scripts.

## Responsibilities

- Training classification models (Logistic Regression, XGBoost, etc.)
- Cross-validation and threshold optimization
- Evaluation metrics: AUPRC, F1, precision/recall at various thresholds
- Serialization of trained models to `models/`

## Planned Modules

| Module | Purpose |
|--------|---------|
| `train.py` | Main training entry point |
| `evaluate.py` | Evaluation and metric reporting |
| `predict.py` | Inference on new data |
