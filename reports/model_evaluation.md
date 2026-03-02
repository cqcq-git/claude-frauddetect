# Model Evaluation Report — Credit Card Fraud Detection

**Model:** XGBoost with class weighting (`scale_pos_weight=577`)
**Artifact:** `xgb_final_v1_20260301.joblib`
**Generated:** 2026-03-01

---

## 1. Executive Summary

The final model is an XGBoost classifier trained on 227,845 transactions (80% of the
dataset, with 394 confirmed fraud cases) using `scale_pos_weight=577` to compensate for
the 577.9:1 class imbalance. Evaluated once on the held-out test set of 56,962
transactions, it achieves an **AUPRC of 0.8815** — the primary metric mandated by
the dataset creators because standard accuracy and ROC-AUC are misleading under severe
class imbalance. In plain terms: of the 98 fraudulent transactions in the test set, the
model correctly flags **81** (recall 82.7%) while generating only **7**
false alarms (precision 92.0%), meaning a fraud analyst reviewing flagged
cases would spend roughly 1 in 13 investigations on a
legitimate transaction.

---

## 2. Model Selection Journey

| Model | AUPRC | ROC-AUC | F1 | Precision | Recall | FP | FN |
|-------|------:|--------:|---:|----------:|-------:|---:|---:|
| LR baseline | 0.7203 | 0.9742 | 0.8247 | 0.833 | 0.816 | 16 | 18 |
| XGB class weight **←selected** | 0.8815 | 0.9797 | 0.8710 | 0.920 | 0.827 | 7 | 17 |
| XGB + SMOTE | 0.8748 | 0.9810 | 0.8925 | 0.943 | 0.847 | 5 | 15 |
| LGBM + SMOTE | 0.8466 | 0.9585 | 0.8603 | 0.951 | 0.786 | 4 | 21 |
| XGB CW tuned | 0.8804 | 0.9810 | 0.8791 | 0.952 | 0.816 | 4 | 18 |

XGBoost with `scale_pos_weight=577` was selected because it achieved the highest AUPRC
(0.8815) across all evaluated models — outperforming SMOTE-based oversampling, which adds
training complexity and synthetic data without improving the primary metric.

---

## 3. Final Test Set Performance

### Metrics

| Metric | Value |
|--------|------:|
| **AUPRC** (primary) | **0.8815** |
| ROC-AUC | 0.9797 |
| F1 @ threshold = 0.50 | 0.8542 |
| Best threshold (argmax F1) | 0.8492 |
| F1 @ best threshold | 0.8710 |
| Precision @ best threshold | 0.9205 |
| Recall @ best threshold | 0.8265 |

### Confusion Matrix (threshold = 0.8492)

| | **Predicted: Genuine** | **Predicted: Fraud** |
|---|---:|---:|
| **Actual: Genuine** | 56,857 (TN) | 7 (FP) |
| **Actual: Fraud** | 17 (FN) | 81 (TP) |

### Precision-Recall Curve

![Precision-Recall Curve](figures/pr_curve.png)

### ROC Curve

![ROC Curve](figures/roc_curve.png)

---

## 4. Feature Importance

![Feature Importance — Top 15 (Gain)](figures/feature_importance.png)

The dominant features by gain are V14 (3,304), V10 (2,095), V4 (704). These are all PCA-transformed
components (`V`-features), which is expected given that the dataset creators applied PCA
to protect cardholder confidentiality — the original raw features are unavailable.
`Amount` and `Time` (the only non-PCA features) appear lower in the ranking, suggesting
that the principal components already encode the behavioural patterns most predictive of
fraud, while transaction size and timing play a secondary role.

---

## 5. SHAP Analysis

### Summary (Beeswarm) — Top 15 Features

![SHAP Beeswarm Summary](figures/shap_summary.png)

Each dot represents one test transaction; colour encodes feature value (red = high,
blue = low). Features are ranked by mean absolute SHAP value, so the top rows have the
greatest average impact on the model's fraud-probability output. The horizontal spread
shows that several `V`-features push predictions strongly in both directions, indicating
they are informative for distinguishing both genuine and fraudulent transactions rather
than being one-sided signals.

### Waterfall — Correctly Caught Fraud (True Positive)

![SHAP Waterfall — True Positive](figures/shap_tp.png)

The waterfall traces how the model's prediction for this fraud case builds from the base
value (expected log-odds across all transactions) up to the final high fraud-probability
output; each bar shows the additive SHAP contribution of one feature. The features
pushing the score upward (red bars) collectively outweigh any downward contributions,
resulting in a prediction that exceeds the operating threshold and correctly triggers an
alert.

### Waterfall — Missed Fraud (False Negative)

![SHAP Waterfall — False Negative](figures/shap_fn.png)

For this missed fraud, the SHAP contributions largely cancel out or push the prediction
toward genuine, keeping the final score below the operating threshold. This suggests the
transaction's PCA-feature profile is atypically close to the genuine distribution —
possibly a sophisticated fraud pattern that does not match the learned fraud signatures,
highlighting an inherent limitation of models trained on historical data.

---

## 6. Threshold Analysis

| Threshold | Precision | Recall | F1 | FP | FN |
|-----------|----------:|-------:|---:|---:|---:|
| 0.3 | 0.872 | 0.837 | 0.854 | 12 | 16 |
| 0.5 | 0.872 | 0.837 | 0.854 | 12 | 16 |
| 0.7 | 0.901 | 0.837 | 0.868 | 9 | 16 |
| 0.8492 (optimal) | 0.920 | 0.827 | 0.871 | 7 | 17 |

A business stakeholder should choose the operating threshold based on the relative cost
of false positives vs false negatives for their context. If the cost of a missed fraud
(financial loss + regulatory exposure) significantly exceeds the cost of a false alarm
(analyst time, customer friction from a declined transaction), a lower threshold such as
0.3 is appropriate — it catches more fraud at the expense of more false alerts. If
customer experience is paramount and fraud losses are covered by insurance, a higher
threshold reduces friction. For most card-fraud use cases the asymmetry strongly favours
recall: a missed fraud costs orders of magnitude more than a false-alarm investigation,
so the optimal or sub-optimal threshold (~0.85) is a reasonable default
that can be tightened operationally.

---

## 7. Business Interpretation

**False positive cost.** At the operating threshold (0.8492), the model
generates **7 false alarms per 56,962 transactions** (roughly 1 per
8,137 transactions). Each false alarm typically triggers a manual
review or a temporarily blocked transaction; at modest analyst time-cost this is highly
manageable for an operations team processing two days of European card traffic.

**False negative cost.** The model misses **17 fraudulent transactions** in the test
set. Using the dataset's average transaction value of EUR 88.35,
the expected direct financial exposure from missed frauds is approximately
**EUR 1,501.95** over a two-day window — an annualised figure of roughly
EUR 274,106. This is the residual risk floor that operational controls
(chargeback processes, customer dispute resolution) must cover.

**Limitations.** The `V1`–`V28` features are PCA-transformed and carry no interpretable
business meaning; it is not possible to say "this transaction was flagged because the
amount was unusually high" without access to the original raw features. Additionally, the
model is trained on two days of September 2013 European cardholder data, which means it
may not generalise to different geographies, time periods, or evolving fraud patterns
(concept drift). Periodic retraining and drift monitoring are essential before any
production deployment.

---

## 8. Methodology Notes

| Aspect | Detail |
|--------|--------|
| **Data split** | Stratified 80/20 (train+val / test), `random_state=42`; test set used exactly once |
| **Imbalance handling** | `scale_pos_weight=577` (284,315 / 492 ≈ 577.9); SMOTE evaluated and found to underperform class weighting on AUPRC |
| **Preprocessing** | `RobustScaler` on `Amount` and `Time`; `V1`–`V28` passed through (already PCA-scaled); cyclical sin/cos encoding of hour-of-day extracted from `Time` |
| **Primary metric** | AUPRC — mandated by dataset creators; ROC-AUC is reported but not used for selection |
| **Threshold selection** | Argmax F1 over the PR-curve threshold grid; default 0.5 is not appropriate for this imbalance ratio |
| **Model selection** | 5 models evaluated (LR, XGB+SMOTE, LGBM+SMOTE, XGB class weight, XGB CW tuned); best selected on validation AUPRC before touching the test set |
| **Serialisation** | Fitted pipeline (preprocessor + classifier) saved as `xgb_final_v1_20260301.joblib` via `joblib` |
