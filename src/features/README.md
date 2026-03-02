# src/features/

Feature engineering pipelines and transformers.

## Responsibilities

- Scaling and normalization (e.g., `Amount`, `Time`)
- Derived feature construction
- Scikit-learn compatible `Pipeline` / `ColumnTransformer` definitions
- SMOTE / resampling wrappers for handling class imbalance

## Planned Modules

| Module | Purpose |
|--------|---------|
| `build_features.py` | End-to-end feature pipeline construction |
| `transformers.py` | Custom scikit-learn transformers |
