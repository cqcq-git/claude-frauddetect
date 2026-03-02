"""
src/features/preprocess.py
--------------------------
Define a reusable, **unfitted** preprocessing pipeline.

`build_pipeline()` returns an ImbPipeline whose preprocessor step is a
ColumnTransformer. The pipeline is NEVER fitted here — fitting happens
exclusively in the training script to prevent data leakage.

ColumnTransformer layout
------------------------
| name            | columns            | transformer    | out cols |
|-----------------|--------------------|----------------|----------|
| scale_features  | Amount, Time       | RobustScaler() |        2 |
| cyclic_features | hour_sin, hour_cos | passthrough    |        2 |
| pca_features    | V1–V28 (28 cols)   | passthrough    |       28 |
| (dropped)       | Class, hour_of_day | remainder=drop |        0 |

Total: 32 input feature columns → 32 output columns.
"""

from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import RobustScaler

# Ordered list of feature columns consumed by the pipeline.
# Class and hour_of_day are intentionally excluded (dropped by ColumnTransformer).
FEATURE_COLS: list = (
    ["Amount", "Time", "hour_sin", "hour_cos"]
    + [f"V{i}" for i in range(1, 29)]
)


def build_pipeline(classifier) -> ImbPipeline:
    """Return an unfitted ImbPipeline with preprocessing + given classifier.

    Parameters
    ----------
    classifier :
        Any scikit-learn compatible estimator (e.g. LogisticRegression,
        XGBClassifier). Must not be pre-fitted.

    Returns
    -------
    ImbPipeline
        Steps: [("preprocessor", ColumnTransformer), ("classifier", classifier)]
    """
    preprocessor = ColumnTransformer(
        [
            ("scale_features", RobustScaler(), ["Amount", "Time"]),
            ("cyclic_features", "passthrough", ["hour_sin", "hour_cos"]),
            ("pca_features", "passthrough", [f"V{i}" for i in range(1, 29)]),
        ],
        remainder="drop",
    )
    return ImbPipeline(
        [
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


if __name__ == "__main__":
    pipeline = build_pipeline(LogisticRegression())
    print("Pipeline steps:")
    for name, step in pipeline.steps:
        print(f"  {name}: {step}")
    print(f"\nlen(FEATURE_COLS) = {len(FEATURE_COLS)}  (expect 32)")
    print(f"FEATURE_COLS = {FEATURE_COLS}")
