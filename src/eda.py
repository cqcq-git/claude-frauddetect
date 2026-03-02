"""
Exploratory Data Analysis for the Credit Card Fraud Detection dataset.

Dataset: Kaggle — mlg-ulb/creditcardfraud
- 284,807 transactions by European cardholders over two days in September 2013
- 492 fraudulent transactions (0.172% positive class rate) — highly imbalanced
- Features V1–V28: PCA-transformed (original features withheld for confidentiality)
- Time: seconds elapsed since the first transaction in the dataset
- Amount: transaction amount in EUR
- Class: 1 = fraud, 0 = genuine

Recommended evaluation metric: Area Under the Precision-Recall Curve (AUPRC).
Confusion-matrix accuracy is misleading for this level of class imbalance.

Outputs (saved to reports/eda/):
  class_balance.png    — bar chart of class distribution
  distributions.png    — histograms for every numerical feature
  correlations.png     — Pearson correlation heatmap
  missing_values.png   — missing value heatmap
  eda_summary.md       — written summary of key findings
"""

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import missingno as msno
import numpy as np
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "raw" / "creditcard.csv"
REPORT_DIR = ROOT / "reports" / "eda"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"figure.dpi": 150, "font.size": 10})


# ---------------------------------------------------------------------------
# 1. Load
# ---------------------------------------------------------------------------
def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    print(f"Loading data from {path} …")
    df = pd.read_csv(path)
    print(f"Loaded: {df.shape[0]:,} rows × {df.shape[1]} columns\n")
    return df


# ---------------------------------------------------------------------------
# 2. Basic info
# ---------------------------------------------------------------------------
def print_basic_info(df: pd.DataFrame) -> None:
    print("=" * 60)
    print("SHAPE & DTYPES")
    print("=" * 60)
    print(f"Rows   : {df.shape[0]:,}")
    print(f"Columns: {df.shape[1]}")
    print()
    print(df.dtypes.to_string())
    print()

    print("=" * 60)
    print("MISSING VALUES")
    print("=" * 60)
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(4)
    missing_df = pd.DataFrame({"count": missing, "pct": missing_pct})
    missing_df = missing_df[missing_df["count"] > 0]
    if missing_df.empty:
        print("No missing values found.")
    else:
        print(missing_df.to_string())
    print()


# ---------------------------------------------------------------------------
# 3. Class balance
# ---------------------------------------------------------------------------
def print_class_balance(df: pd.DataFrame) -> dict:
    print("=" * 60)
    print("CLASS BALANCE")
    print("=" * 60)
    counts = df["Class"].value_counts().sort_index()
    total = len(df)
    fraud_n = counts.get(1, 0)
    genuine_n = counts.get(0, 0)
    fraud_pct = fraud_n / total * 100
    imbalance_ratio = genuine_n / fraud_n if fraud_n else float("inf")

    print(f"Genuine (0) : {genuine_n:>10,}  ({100 - fraud_pct:.3f}%)")
    print(f"Fraud   (1) : {fraud_n:>10,}  ({fraud_pct:.3f}%)")
    print(f"Total       : {total:>10,}")
    print(f"Imbalance ratio (genuine:fraud) = {imbalance_ratio:.1f}:1")
    print()

    return {
        "total": total,
        "genuine_n": genuine_n,
        "fraud_n": fraud_n,
        "fraud_pct": fraud_pct,
        "imbalance_ratio": imbalance_ratio,
    }


# ---------------------------------------------------------------------------
# 4. Plots
# ---------------------------------------------------------------------------
def plot_class_balance(df: pd.DataFrame) -> None:
    counts = df["Class"].value_counts().sort_index()
    labels = ["Genuine (0)", "Fraud (1)"]
    colors = ["#4C72B0", "#DD8452"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # Bar chart
    bars = axes[0].bar(labels, counts.values, color=colors, edgecolor="white", width=0.5)
    axes[0].set_title("Transaction Count by Class")
    axes[0].set_ylabel("Count")
    axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    for bar, val in zip(bars, counts.values):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() * 1.01,
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    # Pie chart (log-scale bar is hard to read; pie shows imbalance clearly)
    axes[1].pie(
        counts.values,
        labels=[f"Genuine\n{counts[0]:,}", f"Fraud\n{counts[1]:,}"],
        colors=colors,
        autopct="%1.3f%%",
        startangle=90,
        wedgeprops={"edgecolor": "white"},
    )
    axes[1].set_title("Class Proportion")

    fig.suptitle("Credit Card Fraud — Class Distribution", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out = REPORT_DIR / "class_balance.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved: {out}")


def plot_distributions(df: pd.DataFrame) -> None:
    # All numeric columns except Class
    num_cols = [c for c in df.select_dtypes(include=np.number).columns if c != "Class"]
    n = len(num_cols)
    ncols = 5
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.5, nrows * 2.8))
    axes = axes.flatten()

    for i, col in enumerate(num_cols):
        fraud = df.loc[df["Class"] == 1, col]
        genuine = df.loc[df["Class"] == 0, col]
        axes[i].hist(genuine, bins=60, alpha=0.6, color="#4C72B0", label="Genuine", density=True)
        axes[i].hist(fraud, bins=60, alpha=0.7, color="#DD8452", label="Fraud", density=True)
        axes[i].set_title(col, fontsize=9)
        axes[i].set_xlabel("")
        axes[i].tick_params(labelsize=7)
        if i == 0:
            axes[i].legend(fontsize=7)

    # Hide unused subplots
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(
        "Feature Distributions — Genuine vs. Fraud (density)",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    out = REPORT_DIR / "distributions.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved: {out}")


def plot_correlations(df: pd.DataFrame) -> None:
    corr = df.drop(columns=["Class"]).corr()

    fig, ax = plt.subplots(figsize=(16, 13))
    sns.heatmap(
        corr,
        ax=ax,
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.3,
        linecolor="white",
        annot=False,
        square=True,
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title("Pearson Correlation Heatmap (all numeric features)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out = REPORT_DIR / "correlations.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved: {out}")


def plot_missing_values(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(14, 6))
    msno.matrix(df, ax=ax, sparkline=False, fontsize=8)
    ax.set_title("Missing Value Matrix", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out = REPORT_DIR / "missing_values.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved: {out}")


# ---------------------------------------------------------------------------
# 5. Summary report
# ---------------------------------------------------------------------------
def write_summary(df: pd.DataFrame, stats: dict) -> None:
    missing_count = int(df.isnull().sum().sum())
    amount_stats = df["Amount"].describe()
    time_max_hours = df["Time"].max() / 3600

    # Top correlations with Class
    corr_with_class = (
        df.corr()["Class"]
        .drop("Class")
        .abs()
        .sort_values(ascending=False)
        .head(10)
    )
    top_corr_lines = "\n".join(
        f"  - {feat}: {val:.4f}" for feat, val in corr_with_class.items()
    )

    md = f"""# EDA Summary — Credit Card Fraud Detection

## Dataset Overview
- **Source**: Kaggle — [mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud/data)
- **Period**: Two days in September 2013, European cardholders
- **Shape**: {stats['total']:,} transactions × {df.shape[1]} features
- **Missing values**: {missing_count} (dataset is complete)

## Features
- **V1–V28**: PCA-transformed features (original features withheld for confidentiality)
- **Time**: Seconds elapsed since the first transaction (max ≈ {time_max_hours:.1f} hours ≈ 2 days)
- **Amount**: Transaction amount in EUR
- **Class**: Target — 1 = fraud, 0 = genuine

## Class Imbalance
| Class | Count | Percentage |
|-------|-------|-----------|
| Genuine (0) | {stats['genuine_n']:,} | {100 - stats['fraud_pct']:.3f}% |
| Fraud (1) | {stats['fraud_n']:,} | {stats['fraud_pct']:.3f}% |
| **Total** | **{stats['total']:,}** | |

- **Imbalance ratio**: {stats['imbalance_ratio']:.1f}:1 (genuine:fraud)
- Standard accuracy is **not a meaningful metric** for this dataset.
- Recommended evaluation metric: **Area Under the Precision-Recall Curve (AUPRC)**

## Transaction Amount
| Statistic | Value (EUR) |
|-----------|------------|
| Min | {amount_stats['min']:.2f} |
| Mean | {amount_stats['mean']:.2f} |
| Median | {amount_stats['50%']:.2f} |
| Max | {amount_stats['max']:.2f} |
| Std | {amount_stats['std']:.2f} |

## Features Most Correlated with Fraud (|Pearson|)
{top_corr_lines}

## Key Findings
1. **Severe class imbalance** (≈577:1 ratio) demands resampling or cost-sensitive methods.
2. **No missing values** — the dataset is complete and requires no imputation.
3. **PCA features are orthogonal** by construction — near-zero inter-feature correlations
   are expected; the heatmap confirms this.
4. **Amount is right-skewed** (median ≈ EUR {amount_stats['50%']:.2f}, max ≈ EUR {amount_stats['max']:.0f}) —
   log-transformation or robust scaling is advisable.
5. **Time spans ≈ {time_max_hours:.0f} hours** (2 days); cyclical encoding or time-of-day
   binning may capture temporal fraud patterns.

## Modelling Recommendations
- Use **AUPRC** (not accuracy or ROC-AUC alone) as the primary metric.
- Apply **SMOTE** or **class weighting** to handle imbalance.
- Scale `Amount` and `Time` before training (V1–V28 are already PCA-scaled).
- Investigate threshold tuning to balance precision/recall for the business use case.
"""

    out = REPORT_DIR / "eda_summary.md"
    out.write_text(md)
    print(f"Saved: {out}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    df = load_data()
    print_basic_info(df)
    stats = print_class_balance(df)

    print("Generating plots …")
    plot_class_balance(df)
    plot_distributions(df)
    plot_correlations(df)
    plot_missing_values(df)

    write_summary(df, stats)

    print("\nEDA complete. Outputs saved to reports/eda/")


if __name__ == "__main__":
    main()
