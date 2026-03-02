"""
src/models/train_xgb_smote.py
------------------------------
Train an XGBoost model with SMOTE oversampling for credit card fraud detection.

SMOTE is inserted as a pipeline step between preprocessing and the classifier so
it only ever sees training data — the test set is never touched by the sampler.

Run from project root:
    source .venv/bin/activate && python src/models/train_xgb_smote.py

Outputs
-------
- MLflow run logged under experiment "fraud-detection", run name "xgb_smote"
- Serialized pipeline: models/xgb_smote_v1_<YYYYMMDD>.joblib
"""

import sys
from datetime import date
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.data.clean import clean_data
from src.features.engineer import engineer_features
from src.features.preprocess import FEATURE_COLS

TEST_SIZE = 0.20
RANDOM_STATE = 42

XGB_PARAMS = dict(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    eval_metric="aucpr",
)
SMOTE_SAMPLING_STRATEGY = "auto"  # oversample minority to match majority


def build_xgb_smote_pipeline() -> ImbPipeline:
    """Return an unfitted ImbPipeline: preprocessor → SMOTE → XGBClassifier.

    SMOTE must come after preprocessing so synthetic samples are generated in
    the scaled feature space, not raw space. ImbPipeline ensures the sampler
    step is only applied during fit(), not transform() or predict().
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
            ("smote", SMOTE(sampling_strategy=SMOTE_SAMPLING_STRATEGY,
                            random_state=RANDOM_STATE)),
            ("classifier", XGBClassifier(**XGB_PARAMS)),
        ]
    )


def main() -> None:
    # ------------------------------------------------------------------
    # 1. Load + prepare data
    # ------------------------------------------------------------------
    csv_path = ROOT / "data" / "raw" / "creditcard.csv"
    print(f"Loading {csv_path} ...")
    raw = pd.read_csv(csv_path)
    df = clean_data(raw)
    df = engineer_features(df)

    X = df[FEATURE_COLS]
    y = df["Class"]

    print(f"\nDataset shape : {df.shape}")
    print(f"Feature cols  : {len(FEATURE_COLS)}")
    fraud_count = int(y.sum())
    genuine_count = int((y == 0).sum())
    print(f"Class dist    : {genuine_count} genuine / {fraud_count} fraud "
          f"({genuine_count / fraud_count:.1f}:1 ratio)")

    # ------------------------------------------------------------------
    # 2. Train / test split (stratified)
    # ------------------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    print(f"\nTrain size    : {len(X_train):,}  "
          f"(fraud: {int(y_train.sum())}, genuine: {int((y_train == 0).sum())})")
    print(f"Test size     : {len(X_test):,}  "
          f"(fraud: {int(y_test.sum())}, genuine: {int((y_test == 0).sum())})")

    # ------------------------------------------------------------------
    # 3. Build + fit pipeline  (SMOTE only applied during fit)
    # ------------------------------------------------------------------
    pipeline = build_xgb_smote_pipeline()

    print("\nFitting pipeline (preprocessing → SMOTE → XGBoost) ...")
    pipeline.fit(X_train, y_train)

    # ------------------------------------------------------------------
    # 4. Evaluate on test set
    # ------------------------------------------------------------------
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    auprc = average_precision_score(y_test, y_proba)
    roc_auc = roc_auc_score(y_test, y_proba)
    f1_default = f1_score(y_test, pipeline.predict(X_test))

    # Best threshold: argmax F1 over PR-curve thresholds
    precisions, recalls, thresholds = precision_recall_curve(y_test, y_proba)
    f1s = (
        2 * precisions[:-1] * recalls[:-1]
        / (precisions[:-1] + recalls[:-1] + 1e-9)
    )
    best_idx = int(np.argmax(f1s))
    best_threshold = float(thresholds[best_idx])
    best_f1 = float(f1s[best_idx])
    best_precision = float(precisions[best_idx])
    best_recall = float(recalls[best_idx])

    y_pred_best = (y_proba >= best_threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred_best)

    # ------------------------------------------------------------------
    # 5. Console summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 55)
    print("  XGB + SMOTE RESULTS")
    print("=" * 55)
    print(f"  AUPRC (primary)        : {auprc:.4f}")
    print(f"  ROC-AUC                : {roc_auc:.4f}")
    print(f"  F1 @ threshold=0.50    : {f1_default:.4f}")
    print(f"  Best threshold         : {best_threshold:.4f}")
    print(f"  F1  @ best threshold   : {best_f1:.4f}")
    print(f"  Prec@ best threshold   : {best_precision:.4f}")
    print(f"  Rec @ best threshold   : {best_recall:.4f}")
    print("\n  Confusion matrix (rows=actual, cols=predicted):")
    print(f"    TN={cm[0,0]:>6}  FP={cm[0,1]:>5}")
    print(f"    FN={cm[1,0]:>6}  TP={cm[1,1]:>5}")
    print("=" * 55)

    # Comparison against LR baseline
    LR_AUPRC = 0.7203
    delta = auprc - LR_AUPRC
    sign = "+" if delta >= 0 else ""
    print(f"\n  vs LR baseline AUPRC  : {sign}{delta:.4f}  "
          f"({'improvement' if delta >= 0 else 'regression'})")

    # ------------------------------------------------------------------
    # 6. Serialize model
    # ------------------------------------------------------------------
    models_dir = ROOT / "models"
    models_dir.mkdir(exist_ok=True)
    fname = f"xgb_smote_v1_{date.today().strftime('%Y%m%d')}.joblib"
    model_path = models_dir / fname
    joblib.dump(pipeline, model_path)
    print(f"\nModel saved   : {model_path}")

    # ------------------------------------------------------------------
    # 7. MLflow tracking
    # ------------------------------------------------------------------
    mlflow.set_tracking_uri(f"file://{ROOT / 'mlruns'}")
    mlflow.set_experiment("fraud-detection")

    with mlflow.start_run(run_name="xgb_smote") as run:
        mlflow.log_params({
            "model_type": "XGBClassifier",
            "n_estimators": XGB_PARAMS["n_estimators"],
            "max_depth": XGB_PARAMS["max_depth"],
            "learning_rate": XGB_PARAMS["learning_rate"],
            "subsample": XGB_PARAMS["subsample"],
            "colsample_bytree": XGB_PARAMS["colsample_bytree"],
            "smote_sampling_strategy": SMOTE_SAMPLING_STRATEGY,
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
        })
        mlflow.log_metrics({
            "auprc": auprc,
            "roc_auc": roc_auc,
            "f1_default_threshold": f1_default,
            "best_threshold": best_threshold,
            "f1_best_threshold": best_f1,
            "precision_best_threshold": best_precision,
            "recall_best_threshold": best_recall,
        })
        mlflow.log_artifact(str(model_path))
        print(f"MLflow run ID : {run.info.run_id}")


if __name__ == "__main__":
    main()
