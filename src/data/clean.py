"""
src/data/clean.py
-----------------
Structural cleaning step: enforce dtypes and assert integrity.
The dataset has no missing values; this module makes that guarantee explicit.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent  # clean.py -> data/ -> src/ -> project root

V_COLS = [f"V{i}" for i in range(1, 29)]
FLOAT_COLS = V_COLS + ["Amount", "Time"]
INT_COLS = ["Class"]


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Enforce column dtypes and assert no missing values.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataframe loaded from creditcard.csv.

    Returns
    -------
    pd.DataFrame
        Copy of df with enforced dtypes.

    Raises
    ------
    ValueError
        If any missing values are found after casting.
    """
    df = df.copy()
    df[FLOAT_COLS] = df[FLOAT_COLS].astype("float64")
    df[INT_COLS] = df[INT_COLS].astype("int8")
    n_missing = df.isnull().sum().sum()
    if n_missing > 0:
        raise ValueError(f"Found {n_missing} missing values after cleaning.")
    return df


if __name__ == "__main__":
    csv_path = ROOT / "data" / "raw" / "creditcard.csv"
    print(f"Loading {csv_path} ...")
    raw = pd.read_csv(csv_path)
    df = clean_data(raw)

    print(f"Shape       : {df.shape}")
    print(f"Missing vals: {df.isnull().sum().sum()}")
    print("\nDtypes:")
    print(df.dtypes.to_string())
