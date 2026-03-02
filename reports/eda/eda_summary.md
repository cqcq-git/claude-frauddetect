# EDA Summary — Credit Card Fraud Detection

## Dataset Overview
- **Source**: Kaggle — [mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud/data)
- **Period**: Two days in September 2013, European cardholders
- **Shape**: 284,807 transactions × 31 features
- **Missing values**: 0 (dataset is complete)

## Features
- **V1–V28**: PCA-transformed features (original features withheld for confidentiality)
- **Time**: Seconds elapsed since the first transaction (max ≈ 48.0 hours ≈ 2 days)
- **Amount**: Transaction amount in EUR
- **Class**: Target — 1 = fraud, 0 = genuine

## Class Imbalance

![Class Balance](class_balance.png)

| Class | Count | Percentage |
|-------|-------|-----------|
| Genuine (0) | 284,315 | 99.827% |
| Fraud (1) | 492 | 0.173% |
| **Total** | **284,807** | |

- **Imbalance ratio**: 577.9:1 (genuine:fraud)
- Standard accuracy is **not a meaningful metric** for this dataset.
- Recommended evaluation metric: **Area Under the Precision-Recall Curve (AUPRC)**

## Transaction Amount
| Statistic | Value (EUR) |
|-----------|------------|
| Min | 0.00 |
| Mean | 88.35 |
| Median | 22.00 |
| Max | 25691.16 |
| Std | 250.12 |

## Feature Distributions

![Feature Distributions](distributions.png)

## Features Most Correlated with Fraud (|Pearson|)

![Correlation Heatmap](correlations.png)
  - V17: 0.3265
  - V14: 0.3025
  - V12: 0.2606
  - V10: 0.2169
  - V16: 0.1965
  - V3: 0.1930
  - V7: 0.1873
  - V11: 0.1549
  - V4: 0.1334
  - V18: 0.1115

## Missing Values

![Missing Values](missing_values.png)

## Key Findings
1. **Severe class imbalance** (≈577:1 ratio) demands resampling or cost-sensitive methods.
2. **No missing values** — the dataset is complete and requires no imputation.
3. **PCA features are orthogonal** by construction — near-zero inter-feature correlations
   are expected; the heatmap confirms this.
4. **Amount is right-skewed** (median ≈ EUR 22.00, max ≈ EUR 25691) —
   log-transformation or robust scaling is advisable.
5. **Time spans ≈ 48 hours** (2 days); cyclical encoding or time-of-day
   binning may capture temporal fraud patterns.

## Modelling Recommendations
- Use **AUPRC** (not accuracy or ROC-AUC alone) as the primary metric.
- Apply **SMOTE** or **class weighting** to handle imbalance.
- Scale `Amount` and `Time` before training (V1–V28 are already PCA-scaled).
- Investigate threshold tuning to balance precision/recall for the business use case.
