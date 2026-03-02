"""
src/features/engineer.py
------------------------
Add cyclical time-of-day features.

Fraud patterns vary by hour of day. `Time` is seconds elapsed since the first
transaction in the dataset (~48 hours total). Taking `% 86400` extracts the
position within a calendar day; sin/cos encoding avoids false ordinal
relationships across the midnight boundary.

No scaling is applied here — that is handled downstream by the ColumnTransformer
in preprocess.py.  `Time` and `Amount` are retained for the same reason.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent  # engineer.py -> features/ -> src/ -> project root


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add cyclical hour-of-day features derived from the `Time` column.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataframe (output of clean_data).

    Returns
    -------
    pd.DataFrame
        Copy of df with three new columns:
        - hour_of_day : int 0–23
        - hour_sin    : sin encoding of hour_of_day
        - hour_cos    : cos encoding of hour_of_day
    """
    df = df.copy()
    df["hour_of_day"] = (df["Time"] % 86400) // 3600  # int 0–23
    df["hour_sin"] = np.sin(2 * np.pi * df["hour_of_day"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour_of_day"] / 24)
    return df


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    from src.data.clean import clean_data

    csv_path = ROOT / "data" / "raw" / "creditcard.csv"
    print(f"Loading {csv_path} ...")
    raw = pd.read_csv(csv_path)
    df = clean_data(raw)
    df = engineer_features(df)

    new_cols = ["hour_of_day", "hour_sin", "hour_cos"]
    print("\nFirst 3 rows of new features:")
    print(df[new_cols].head(3).to_string())
    print(f"\nNull count in new columns: {df[new_cols].isnull().sum().sum()}")
