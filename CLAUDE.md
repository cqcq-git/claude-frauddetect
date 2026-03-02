# CLAUDE.md — Credit Card Fraud Detection

## Project Goal
Build a production-style fraud detection ML pipeline on the Kaggle Credit Card Fraud dataset.
Focus: reliable identification of rare fraud cases under severe class imbalance.

## Dataset
- **Path**: `data/raw/creditcard.csv`
- **Source**: [Kaggle — mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud/data)
- **Size**: 284,807 transactions × 31 features
- **Period**: Two days in September 2013, European cardholders
- **Features**:
  - `V1`–`V28`: PCA-transformed (original features withheld for confidentiality) — already scaled
  - `Time`: seconds since first transaction in dataset — needs scaling
  - `Amount`: transaction amount in EUR — needs scaling (right-skewed; consider log or robust scaling)
  - `Class`: target — `1` = fraud, `0` = genuine
- **Class imbalance**: 492 fraud / 284,315 genuine — **577.9:1 ratio**
- **Missing values**: none

## Evaluation Metric
**Primary: Area Under the Precision-Recall Curve (AUPRC)**
- Mandated by dataset creators due to severe class imbalance
- Confusion-matrix accuracy and ROC-AUC alone are misleading — do not rely on them
- Also track: F1, precision/recall at chosen operating threshold

## Project Structure
```
claude-fraud/
├── data/
│   └── raw/
│       └── creditcard.csv          # immutable — never modify directly
├── src/
│   ├── eda.py                      # EDA script (complete)
│   ├── data/
│   │   └── clean.py                # clean_data() — dtype enforcement, null checks
│   ├── features/
│   │   ├── engineer.py             # engineer_features() — cyclical hour encoding
│   │   └── preprocess.py           # build_pipeline(), FEATURE_COLS
│   ├── models/
│   │   ├── train_baseline.py       # LR baseline (AUPRC 0.7203)
│   │   ├── train_xgb_smote.py      # XGB + SMOTE (AUPRC 0.8748)
│   │   ├── train_lgbm_smote.py     # LGBM + SMOTE (AUPRC 0.8466)
│   │   ├── train_xgb_classweight.py# XGB scale_pos_weight=577 (AUPRC 0.8815) ← selected
│   │   ├── tune_xgb_classweight.py # RandomizedSearchCV tuning (AUPRC 0.8804)
│   │   ├── train_final.py          # Final fit on train+val, evaluate on test
│   │   └── evaluate_final.py       # Figures + model_evaluation.md report
│   └── monitor/                    # drift detection, performance monitoring (pending)
├── notebooks/
│   └── fraud_data.ipynb
├── reports/
│   ├── eda/                        # eda_summary.md + plots
│   ├── figures/                    # pr_curve, roc_curve, feature_importance, shap_*
│   ├── model_leaderboard.md        # all-model comparison table
│   └── model_evaluation.md         # full evaluation report (final model)
├── models/
│   ├── lr_baseline_v1_20260228.joblib
│   ├── xgb_smote_v1_20260301.joblib
│   ├── lgbm_smote_v1_20260301.joblib
│   ├── xgb_classweight_v1_20260301.joblib
│   ├── xgb_classweight_tuned_v1_20260301.joblib
│   └── xgb_final_v1_20260301.joblib  ← production artifact
├── tests/
└── requirements.txt
```

## Conventions
- **`src/`** is for production code only — importable, tested, no notebooks
- **`notebooks/`** is for exploration only — never imported by `src/`
- Use `.joblib` for serialized sklearn pipelines (not `.pkl`)
- Include version or date in model artifact filenames (e.g., `xgb_v1_20260227.joblib`)
- Run scripts from the project root: `python src/eda.py`
- Virtual environment: `.venv/` — activate with `source .venv/bin/activate`

## Tech Stack (confirmed in requirements.txt)
- **Data**: pandas, numpy
- **ML**: scikit-learn, xgboost, lightgbm, imbalanced-learn (SMOTE), shap
- **Experiment tracking**: mlflow (experiment: `fraud-detection`)
- **Plotting**: matplotlib, seaborn, missingno
- **Testing**: pytest
- **Notebooks**: jupyterlab

## Modelling Notes
- `Amount` and `Time` must be scaled before training (`V1`–`V28` are already PCA-scaled)
- Cyclical sin/cos encoding of hour-of-day is derived from `Time` in `engineer_features()`
- **SMOTE was evaluated and underperforms class weighting on AUPRC** — prefer `scale_pos_weight=577`
- Tune classification threshold after training — default 0.5 is not appropriate here
- Serialized models go in `models/`; pipeline must include fitted preprocessor + classifier

## Data Split
Stratified 80/20, `random_state=42`, applied consistently across all runs.
- Train+val: 227,845 rows (394 fraud)
- Test: 56,962 rows (98 fraud) — used exactly once for final evaluation

## Final Model
- **Artifact**: `models/xgb_final_v1_20260301.joblib`
- **Algorithm**: XGBoost, `scale_pos_weight=577`, `n_estimators=300`, `max_depth=6`, `lr=0.1`
- **Test AUPRC**: **0.8815** | ROC-AUC: 0.9797 | F1: 0.8710 | Prec: 0.920 | Recall: 0.827
- **Confusion matrix** (threshold=0.849): TP=81, FP=7, FN=17, TN=56,857
- **MLflow run**: `xgb_final_v1` under experiment `fraud-detection`
- No overfitting signal: test AUPRC equals selection AUPRC (Δ=0.000)
- Full evaluation report: `reports/model_evaluation.md`

## EDA Status
Complete — see `reports/eda/eda_summary.md` for findings and plots.

## Modelling Status
Complete — see `reports/model_leaderboard.md` and `reports/model_evaluation.md`.
Next: `src/monitor/` — drift detection and performance monitoring.
