# models/

Serialized pipeline and model artifacts. Files here are produced by `src/models/train.py`.

## Conventions

- Use `.joblib` for scikit-learn pipelines (preferred over `.pkl`)
- Include a version or timestamp in filenames (e.g., `xgb_v1_20240101.joblib`)
- Do not commit large binary files to version control

## Example Contents (generated)

```
models/
├── baseline_lr_v1.joblib
└── xgboost_tuned_v2.joblib
```
