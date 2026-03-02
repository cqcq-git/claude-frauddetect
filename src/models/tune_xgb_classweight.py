"""
src/models/tune_xgb_classweight.py
------------------------------------
Hyperparameter search for XGBoost + scale_pos_weight=577.

Strategy
--------
RandomizedSearchCV over 9 XGBoost hyperparameters, 30 candidates,
3-fold StratifiedKFold, scoring=average_precision (AUPRC).
scale_pos_weight=577 is fixed throughout — this is the variable under test.
The held-out test set is only touched once, after refitting on the full
training set with the best params.

Run from project root:
    source .venv/bin/activate && python src/models/tune_xgb_classweight.py

Outputs
-------
- MLflow run: experiment "fraud-detection", run name "xgb_classweight_tuned"
- Serialized pipeline: models/xgb_classweight_tuned_v1_<YYYYMMDD>.joblib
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
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.data.clean import clean_data
from src.features.engineer import engineer_features
from src.features.preprocess import FEATURE_COLS, build_pipeline

TEST_SIZE = 0.20
RANDOM_STATE = 42
N_ITER = 30
CV_FOLDS = 3

# Fixed — this is the variable under study; not part of the search
SCALE_POS_WEIGHT = 577

PARAM_DIST = {
    "classifier__n_estimators":     [200, 300, 500],
    "classifier__max_depth":        [3, 4, 5, 6, 7],
    "classifier__learning_rate":    [0.01, 0.05, 0.1, 0.15],
    "classifier__subsample":        [0.6, 0.7, 0.8, 0.9],
    "classifier__colsample_bytree": [0.6, 0.7, 0.8, 0.9],
    "classifier__min_child_weight": [1, 3, 5, 7],
    "classifier__gamma":            [0, 0.1, 0.2, 0.5],
    "classifier__reg_alpha":        [0, 0.01, 0.1, 1.0],
    "classifier__reg_lambda":       [0.5, 1.0, 5.0, 10.0],
}

# Previous run results for leaderboard
PREV_RESULTS = {
    "LR baseline":        dict(auprc=0.7203, roc_auc=0.9742, f1=0.8247, prec=0.833, rec=0.816, fp=16, fn=18),
    "XGB class weight":   dict(auprc=0.8815, roc_auc=0.9797, f1=0.8710, prec=0.920, rec=0.827, fp=7,  fn=17),
    "XGB+SMOTE":          dict(auprc=0.8748, roc_auc=0.9810, f1=0.8925, prec=0.943, rec=0.847, fp=5,  fn=15),
    "LGBM+SMOTE":         dict(auprc=0.8466, roc_auc=0.9585, f1=0.8603, prec=0.951, rec=0.786, fp=4,  fn=21),
}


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

    # ------------------------------------------------------------------
    # 2. Train / test split — identical to all previous runs
    # ------------------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Train: {len(X_train):,}  |  Test: {len(X_test):,}  "
          f"(fraud in test: {int(y_test.sum())})")

    # ------------------------------------------------------------------
    # 3. Randomized search over training set only
    # ------------------------------------------------------------------
    base_clf = XGBClassifier(
        scale_pos_weight=SCALE_POS_WEIGHT,
        eval_metric="aucpr",
        random_state=RANDOM_STATE,
        n_jobs=-1,          # XGBoost parallelises within each fit
    )
    base_pipeline = build_pipeline(base_clf)

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    search = RandomizedSearchCV(
        estimator=base_pipeline,
        param_distributions=PARAM_DIST,
        n_iter=N_ITER,
        scoring="average_precision",
        cv=cv,
        refit=True,         # refit best params on full X_train after search
        n_jobs=1,           # sequential — XGBoost already parallelises internally
        random_state=RANDOM_STATE,
        verbose=2,
    )

    print(f"\nStarting RandomizedSearchCV: {N_ITER} candidates × {CV_FOLDS} folds "
          f"= {N_ITER * CV_FOLDS} fits ...\n")
    search.fit(X_train, y_train)

    best_params = search.best_params_
    best_cv_auprc = search.best_score_

    print(f"\nBest CV AUPRC : {best_cv_auprc:.4f}")
    print("Best params   :")
    for k, v in sorted(best_params.items()):
        print(f"  {k:<40} {v}")

    # ------------------------------------------------------------------
    # 4. Evaluate best pipeline on held-out test set
    # ------------------------------------------------------------------
    pipeline = search.best_estimator_   # already refit on full X_train

    y_proba = pipeline.predict_proba(X_test)[:, 1]

    auprc = average_precision_score(y_test, y_proba)
    roc_auc = roc_auc_score(y_test, y_proba)
    f1_default = f1_score(y_test, pipeline.predict(X_test))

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
    # 5. Console summary + leaderboard
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("  XGB CLASS WEIGHT — TUNED RESULTS")
    print("=" * 60)
    print(f"  CV AUPRC (3-fold, train set)   : {best_cv_auprc:.4f}")
    print(f"  AUPRC (primary, test set)      : {auprc:.4f}")
    print(f"  ROC-AUC                        : {roc_auc:.4f}")
    print(f"  F1 @ threshold=0.50            : {f1_default:.4f}")
    print(f"  Best threshold                 : {best_threshold:.4f}")
    print(f"  F1  @ best threshold           : {best_f1:.4f}")
    print(f"  Prec@ best threshold           : {best_precision:.4f}")
    print(f"  Rec @ best threshold           : {best_recall:.4f}")
    print("\n  Confusion matrix (rows=actual, cols=predicted):")
    print(f"    TN={cm[0,0]:>6}  FP={cm[0,1]:>5}")
    print(f"    FN={cm[1,0]:>6}  TP={cm[1,1]:>5}")
    print("=" * 60)

    this_run = dict(
        auprc=auprc, roc_auc=roc_auc, f1=best_f1,
        prec=best_precision, rec=best_recall,
        fp=int(cm[0, 1]), fn=int(cm[1, 0]),
    )
    all_results = {**PREV_RESULTS, "XGB CW tuned": this_run}

    print("\n" + "=" * 72)
    print("  LEADERBOARD")
    print("=" * 72)
    print(f"  {'Model':<22} {'AUPRC':>7} {'ROC-AUC':>8} {'F1':>7} "
          f"{'Prec':>7} {'Rec':>7} {'FP':>5} {'FN':>5}")
    print("-" * 72)
    for name, r in all_results.items():
        marker = " <--" if name == "XGB CW tuned" else ""
        print(f"  {name:<22} {r['auprc']:>7.4f} {r['roc_auc']:>8.4f} "
              f"{r['f1']:>7.4f} {r['prec']:>7.3f} {r['rec']:>7.3f} "
              f"{r['fp']:>5} {r['fn']:>5}{marker}")
    print("=" * 72)

    untuned_auprc = PREV_RESULTS["XGB class weight"]["auprc"]
    delta = auprc - untuned_auprc
    sign = "+" if delta >= 0 else ""
    print(f"\n  Tuning gain vs untuned XGB CW : {sign}{delta:.4f}")

    # ------------------------------------------------------------------
    # 6. Serialize model
    # ------------------------------------------------------------------
    models_dir = ROOT / "models"
    models_dir.mkdir(exist_ok=True)
    fname = f"xgb_classweight_tuned_v1_{date.today().strftime('%Y%m%d')}.joblib"
    model_path = models_dir / fname
    joblib.dump(pipeline, model_path)
    print(f"\nModel saved   : {model_path}")

    # ------------------------------------------------------------------
    # 7. MLflow tracking
    # ------------------------------------------------------------------
    mlflow.set_tracking_uri(f"file://{ROOT / 'mlruns'}")
    mlflow.set_experiment("fraud-detection")

    with mlflow.start_run(run_name="xgb_classweight_tuned") as run:
        mlflow.log_params({
            "model_type": "XGBClassifier",
            "imbalance_method": "scale_pos_weight",
            "scale_pos_weight": SCALE_POS_WEIGHT,
            "search_n_iter": N_ITER,
            "search_cv_folds": CV_FOLDS,
            "search_scoring": "average_precision",
            **{k.replace("classifier__", ""): v for k, v in best_params.items()},
        })
        mlflow.log_metrics({
            "cv_auprc": best_cv_auprc,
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
