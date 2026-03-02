"""
src/models/train_final.py
--------------------------
Step 11: Promote XGBoost class weight model to final.

Fits a fresh pipeline on the full train+val set (80% of data — the same
partition used in all previous runs via the 80/20 stratified split).  The
test set (20%) is used exactly once for final evaluation and never revisited.

Hyperparameters are identical to the untuned XGB class weight run
(train_xgb_classweight.py) — scale_pos_weight=577, n_estimators=300,
max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8.

Run from project root:
    source .venv/bin/activate && python src/models/train_final.py

Outputs
-------
- MLflow run: experiment "fraud-detection", run name "xgb_final_v1"
- Serialized pipeline: models/xgb_final_v1_<YYYYMMDD>.joblib
"""

import sys
from datetime import date
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.data.clean import clean_data
from src.features.engineer import engineer_features
from src.features.preprocess import FEATURE_COLS, build_pipeline

# Identical to all previous runs — test set never touched during model selection
TEST_SIZE = 0.20
RANDOM_STATE = 42

# Identical to train_xgb_classweight.py — untuned, class weight only
XGB_PARAMS = dict(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=577,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    eval_metric="aucpr",
)

# Validation-set AUPRC from model selection phase (xgb_classweight_v1 run)
SELECTION_AUPRC = 0.8815
OVERFIT_THRESHOLD = 0.02  # flag if test AUPRC drops more than this vs selection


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

    fraud_count = int(y.sum())
    genuine_count = int((y == 0).sum())
    print(f"Dataset: {df.shape[0]:,} rows | "
          f"{genuine_count:,} genuine / {fraud_count} fraud ({genuine_count / fraud_count:.1f}:1)")

    # ------------------------------------------------------------------
    # 2. Stratified split — identical seed and ratio as all previous runs
    #    X_train = train + val (80%)   |   X_test = held-out test (20%)
    # ------------------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    print(f"\nTrain+val : {len(X_train):,}  "
          f"(fraud: {int(y_train.sum())}, genuine: {int((y_train == 0).sum())})")
    print(f"Test      : {len(X_test):,}  "
          f"(fraud: {int(y_test.sum())}, genuine: {int((y_test == 0).sum())})")

    # ------------------------------------------------------------------
    # 3. Fit fresh pipeline on full train+val — no data leakage from test
    # ------------------------------------------------------------------
    clf = XGBClassifier(**XGB_PARAMS)
    pipeline = build_pipeline(clf)

    print("\nFitting final pipeline on train+val ...")
    pipeline.fit(X_train, y_train)

    # ------------------------------------------------------------------
    # 4. Evaluate once on held-out test set
    # ------------------------------------------------------------------
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    auprc    = average_precision_score(y_test, y_proba)
    roc_auc  = roc_auc_score(y_test, y_proba)
    f1_05    = f1_score(y_test, pipeline.predict(X_test))

    precisions, recalls, thresholds = precision_recall_curve(y_test, y_proba)
    f1s = (
        2 * precisions[:-1] * recalls[:-1]
        / (precisions[:-1] + recalls[:-1] + 1e-9)
    )
    best_idx       = int(np.argmax(f1s))
    best_threshold = float(thresholds[best_idx])
    best_f1        = float(f1s[best_idx])
    best_precision = float(precisions[best_idx])
    best_recall    = float(recalls[best_idx])

    y_pred_best = (y_proba >= best_threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred_best)

    # ------------------------------------------------------------------
    # 5. Print final test-set results
    # ------------------------------------------------------------------
    print("\n" + "=" * 58)
    print("  FINAL MODEL — TEST SET RESULTS  (used exactly once)")
    print("=" * 58)
    print(f"  AUPRC (primary)        : {auprc:.4f}")
    print(f"  ROC-AUC                : {roc_auc:.4f}")
    print(f"  F1 @ threshold=0.50    : {f1_05:.4f}")
    print(f"  Best threshold         : {best_threshold:.4f}")
    print(f"  F1  @ best threshold   : {best_f1:.4f}")
    print(f"  Precision @ best thr   : {best_precision:.4f}")
    print(f"  Recall    @ best thr   : {best_recall:.4f}")
    print("\n  Confusion matrix (rows=actual, cols=predicted):")
    print(f"                  Pred 0   Pred 1")
    print(f"    Actual 0  :  {cm[0,0]:>6}   {cm[0,1]:>5}   (TN / FP)")
    print(f"    Actual 1  :  {cm[1,0]:>6}   {cm[1,1]:>5}   (FN / TP)")
    print("=" * 58)

    gap = auprc - SELECTION_AUPRC
    sign = "+" if gap >= 0 else ""
    flag = "  *** OVERFITTING SIGNAL — gap > 0.02 ***" if gap < -OVERFIT_THRESHOLD else ""
    print(f"\n  Selection AUPRC (model selection phase) : {SELECTION_AUPRC:.4f}")
    print(f"  Final test AUPRC                        : {auprc:.4f}")
    print(f"  Delta                                   : {sign}{gap:.4f}{flag}")

    # ------------------------------------------------------------------
    # 6. Save final pipeline (preprocessor + classifier, fully fitted)
    # ------------------------------------------------------------------
    models_dir = ROOT / "models"
    models_dir.mkdir(exist_ok=True)
    fname = f"xgb_final_v1_{date.today().strftime('%Y%m%d')}.joblib"
    model_path = models_dir / fname
    joblib.dump(pipeline, model_path)
    print(f"\nFinal model saved : {model_path}")

    # ------------------------------------------------------------------
    # 7. MLflow
    # ------------------------------------------------------------------
    mlflow.set_tracking_uri(f"file://{ROOT / 'mlruns'}")
    mlflow.set_experiment("fraud-detection")

    with mlflow.start_run(run_name="xgb_final_v1") as run:
        mlflow.log_params({
            "model_type": "XGBClassifier",
            "imbalance_method": "scale_pos_weight",
            "scale_pos_weight": XGB_PARAMS["scale_pos_weight"],
            "n_estimators": XGB_PARAMS["n_estimators"],
            "max_depth": XGB_PARAMS["max_depth"],
            "learning_rate": XGB_PARAMS["learning_rate"],
            "subsample": XGB_PARAMS["subsample"],
            "colsample_bytree": XGB_PARAMS["colsample_bytree"],
            "train_size": 1 - TEST_SIZE,
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "stage": "final",
        })
        mlflow.log_metrics({
            "auprc": auprc,
            "roc_auc": roc_auc,
            "f1_default_threshold": f1_05,
            "best_threshold": best_threshold,
            "f1_best_threshold": best_f1,
            "precision_best_threshold": best_precision,
            "recall_best_threshold": best_recall,
            "auprc_gap_vs_selection": gap,
        })
        mlflow.log_artifact(str(model_path))
        print(f"MLflow run ID     : {run.info.run_id}")


if __name__ == "__main__":
    main()
