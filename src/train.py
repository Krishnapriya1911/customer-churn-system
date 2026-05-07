"""
src/train.py
────────────
End-to-end model training script.

Steps
─────
  1. Load raw CSV (generate it first if missing)
  2. Preprocess (clean → encode → scale → split)
  3. Apply SMOTE on the training fold only
  4. 5-fold stratified cross-validation (AUC)
  5. Train final XGBoost on full resampled train set
  6. Evaluate on held-out test set
  7. Print feature importances
  8. Save model + preprocessing artefacts

Run
───
    python src/train.py
"""

import os
import pickle
import sys
import time
from typing import Dict

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from xgboost import XGBClassifier

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.generate_data import generate, save
from src.preprocess import ChurnPreprocessor
from utils.helpers import (
    CV_FOLDS,
    FEATURE_IMP_PATH,
    MODEL_PATH,
    N_SAMPLES,
    RANDOM_STATE,
    RAW_DATA_PATH,
    SMOTE_K_NEIGHBORS,
    SMOTE_SAMPLING_STRATEGY,
    XGB_PARAMS,
    ensure_models_dir,
    get_logger,
)

logger = get_logger(__name__)


def _banner(msg: str) -> None:
    print(f"\n{'═'*62}\n  {msg}\n{'═'*62}")


def load_data() -> pd.DataFrame:
    """Load CSV; auto-generate the dataset if the file doesn't exist yet."""
    if not os.path.exists(RAW_DATA_PATH):
        logger.info("Raw data not found — generating %d rows…", N_SAMPLES)
        df = generate(n_samples=N_SAMPLES)
        save(df)
    else:
        df = pd.read_csv(RAW_DATA_PATH)
        logger.info("Loaded %d rows from %s", len(df), RAW_DATA_PATH)
    return df


def apply_smote(
    X_train: np.ndarray, y_train: np.ndarray
) -> tuple:
    """Oversample minority class with SMOTE (training set only)."""
    smote = SMOTE(
        sampling_strategy=SMOTE_SAMPLING_STRATEGY,
        k_neighbors=SMOTE_K_NEIGHBORS,
        random_state=RANDOM_STATE,
    )
    X_res, y_res = smote.fit_resample(X_train, y_train)
    logger.info(
        "SMOTE → %d samples | churn rate = %.2f%%",
        len(y_res), y_res.mean() * 100,
    )
    return X_res, y_res


def cross_validate(model: XGBClassifier, X: np.ndarray, y: np.ndarray) -> None:
    """Run stratified k-fold CV and report mean AUC."""
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(model, X, y, cv=skf, scoring="roc_auc", n_jobs=-1)
    logger.info(
        "CV AUC (%d-fold): %.4f ± %.4f  [min=%.4f  max=%.4f]",
        CV_FOLDS, scores.mean(), scores.std(), scores.min(), scores.max(),
    )


def evaluate(
    model: XGBClassifier,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Dict[str, float]:
    """Compute and print test-set metrics."""
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    auc  = roc_auc_score(y_test, y_proba)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)

    print("\n  ── Evaluation (Test Set) " + "─"*35)
    print(f"  ROC-AUC   : {auc:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1-Score  : {f1:.4f}")
    print()
    print(classification_report(y_test, y_pred, target_names=["Stay", "Churn"]))
    cm = confusion_matrix(y_test, y_pred)
    print(f"  Confusion matrix:\n  TN={cm[0,0]}  FP={cm[0,1]}\n  FN={cm[1,0]}  TP={cm[1,1]}")

    return {"roc_auc": round(auc,4), "precision": round(prec,4),
            "recall": round(rec,4), "f1_score": round(f1,4)}


def save_feature_importance(
    model: XGBClassifier, feature_names: list
) -> None:
    """Persist feature importance to models/ for the dashboard to load."""
    fi = pd.DataFrame({
        "feature":    feature_names,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    ensure_models_dir()
    fi.to_csv(FEATURE_IMP_PATH, index=False)

    print("\n  ── Top-12 Feature Importances " + "─"*28)
    for _, row in fi.head(12).iterrows():
        bar = "█" * int(row["importance"] * 250)
        print(f"  {row['feature']:<25}  {row['importance']:.4f}  {bar}")
    print()


def train() -> Dict[str, float]:
    """Run the full training pipeline; return final metrics dict."""
    t0 = time.time()
    _banner("Customer Churn Prediction — Training Pipeline")

    # 1. Data
    df = load_data()

    # 2. Preprocess
    preprocessor = ChurnPreprocessor()
    X_train, X_test, y_train, y_test = preprocessor.fit_transform(df)

    # 3. SMOTE
    X_res, y_res = apply_smote(X_train, y_train)

    # 4. Cross-validate (using a fresh model instance)
    logger.info("Running %d-fold CV…", CV_FOLDS)
    cross_validate(XGBClassifier(**XGB_PARAMS), X_res, y_res)

    # 5. Train final model
    model = XGBClassifier(**XGB_PARAMS)
    logger.info("Training final XGBoost on %d samples…", len(y_res))
    model.fit(
        X_res, y_res,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )

    # 6. Evaluate
    metrics = evaluate(model, X_test, y_test)

    # 7. Feature importance
    save_feature_importance(model, preprocessor.feature_names)

    # 8. Save artefacts
    ensure_models_dir()
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    preprocessor.save()

    elapsed = time.time() - t0
    _banner(f"Training complete in {elapsed:.1f}s")
    print(f"  Model     → {MODEL_PATH}")
    print(f"  Scaler    → from utils.helpers.SCALER_PATH")
    print(f"  Encoders  → from utils.helpers.ENCODERS_PATH")
    print()
    return metrics


if __name__ == "__main__":
    metrics = train()
    print("Final metrics:", metrics)
