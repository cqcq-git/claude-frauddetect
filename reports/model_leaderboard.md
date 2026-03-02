# Model Leaderboard — Credit Card Fraud Detection

**Primary metric:** AUPRC (Area Under Precision-Recall Curve)
**Dataset:** Kaggle Credit Card Fraud — 284,807 transactions, 492 fraud (577.9:1 imbalance)
**Test set:** Stratified 80/20 split, `random_state=42` — 56,962 rows, 98 fraud cases
**Last updated:** 2026-03-01

---

## Results

| Rank | Model | AUPRC | ROC-AUC | F1 | Precision | Recall | FP | FN | MLflow run |
|------|-------|------:|--------:|---:|----------:|-------:|---:|---:|------------|
| 1 | XGB class weight (untuned) | **0.8815** | 0.9797 | 0.8710 | 0.920 | 0.827 | 7 | 17 | `xgb_classweight_v1` |
| 2 | XGB class weight (tuned) | 0.8804 | 0.9810 | 0.8791 | **0.952** | 0.816 | **4** | 18 | `xgb_classweight_tuned` |
| 3 | XGB + SMOTE | 0.8748 | **0.9810** | **0.8925** | 0.943 | **0.847** | 5 | **15** | `xgb_smote` |
| 4 | LGBM + SMOTE | 0.8466 | 0.9585 | 0.8603 | 0.951 | 0.786 | 4 | 21 | `lgbm_smote` |
| 5 | LR baseline | 0.7203 | 0.9742 | 0.8247 | 0.833 | 0.816 | 16 | 18 | `lr_baseline` |

*F1 and Precision/Recall are reported at the per-model best threshold (argmax F1 over PR-curve). FP/FN are at the same threshold.*

---

## Model Details

| Model | Imbalance strategy | Key params | Artifact |
|-------|--------------------|------------|----------|
| LR baseline | `class_weight="balanced"` | `solver=lbfgs`, `max_iter=1000` | `lr_baseline_v1_20260228.joblib` |
| XGB + SMOTE | SMOTE (`sampling_strategy="auto"`) | `n_estimators=300`, `max_depth=6`, `lr=0.1`, `subsample=0.8`, `colsample=0.8` | `xgb_smote_v1_20260301.joblib` |
| LGBM + SMOTE | SMOTE (`sampling_strategy="auto"`) | `n_estimators=300`, `num_leaves=31`, `lr=0.1`, `subsample=0.8`, `colsample=0.8` | `lgbm_smote_v1_20260301.joblib` |
| XGB class weight | `scale_pos_weight=577` | `n_estimators=300`, `max_depth=6`, `lr=0.1`, `subsample=0.8`, `colsample=0.8` | `xgb_classweight_v1_20260301.joblib` |
| XGB class weight (tuned) | `scale_pos_weight=577` | `n_estimators=500`, `max_depth=4`, `lr=0.1`, `subsample=0.8`, `colsample=0.6`, `gamma=0.5`, `reg_alpha=0.1`, `min_child_weight=3` | `xgb_classweight_tuned_v1_20260301.joblib` |

---

## Findings

**SMOTE vs class weighting (XGBoost, controlled experiment)**

XGBoost with `scale_pos_weight=577` outperforms XGBoost + SMOTE on AUPRC (0.8815 vs 0.8748).
SMOTE yields marginally better recall (0.847 vs 0.827) and fewer false negatives (15 vs 17),
but at higher AUPRC cost. For this dataset, class weighting is the better-justified default.

**Tuning impact**

RandomizedSearchCV (30 candidates, 3-fold CV, `scoring="average_precision"`) produced no
meaningful AUPRC gain over untuned defaults (-0.001). The search converged toward shallower
trees with stronger regularization (`max_depth` 6→4, `gamma=0.5`, `colsample_bytree` 0.8→0.6)
and more estimators (300→500). The tuned model achieves higher precision (0.952 vs 0.920) and
fewer FP (4 vs 7), making it preferable if false-alarm cost dominates.

**Current best model for deployment**

- **Maximise AUPRC / balanced:** XGB class weight untuned (`xgb_classweight_v1_20260301.joblib`)
- **Minimise false positives:** XGB class weight tuned (`xgb_classweight_tuned_v1_20260301.joblib`)
- **Maximise fraud recall:** XGB + SMOTE (`xgb_smote_v1_20260301.joblib`)
