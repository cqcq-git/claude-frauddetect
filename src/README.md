# src/

All Python source code for the fraud detection project. Modules here are importable and tested.

## Structure

```
src/
├── features/   # Feature engineering pipelines and transformers
├── models/     # Model training, tuning, and evaluation scripts
└── monitor/    # Drift detection and production performance monitoring
```

## Conventions

- Each subpackage should contain an `__init__.py`
- Keep notebooks out of `src/` — exploratory work belongs in `notebooks/`
- All public functions should have unit tests in `tests/`
