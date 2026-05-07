"""
src/preprocess.py
─────────────────
Feature engineering, encoding, and scaling pipeline.

Design
──────
• Uses a sklearn Pipeline internally for clean, composable transforms.
• LabelEncoders and StandardScaler are persisted separately so the API
  can reload them without re-fitting on every request.
• Missing values: median for numerics, mode for categoricals.
"""

import os
import pickle
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.helpers import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    ENCODERS_PATH,
    NUMERICAL_FEATURES,
    RANDOM_STATE,
    SCALER_PATH,
    TARGET_COLUMN,
    TEST_SIZE,
    ensure_models_dir,
    get_logger,
)

logger = get_logger(__name__)


class ChurnPreprocessor:
    """
    Fit-transform pipeline for the churn dataset.

    Attributes
    ----------
    scaler         : fitted StandardScaler (numerical cols only)
    label_encoders : {col_name: fitted LabelEncoder}
    feature_names  : ordered list of feature columns fed to the model
    """

    def __init__(self) -> None:
        self.scaler:         StandardScaler            = StandardScaler()
        self.label_encoders: Dict[str, LabelEncoder]  = {}
        self.feature_names:  List[str]                = []

    # ── Public ────────────────────────────────────────────────────────────────

    def fit_transform(
        self, df: pd.DataFrame
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Full preprocessing for training time.

        Returns
        -------
        X_train, X_test, y_train, y_test  — numpy arrays ready for XGBoost.
        """
        df = self._clean(df)
        df = self._encode(df, fit=True)
        df = self._scale(df, fit=True)

        self.feature_names = [c for c in df.columns if c != TARGET_COLUMN]
        X = df[self.feature_names].values
        y = df[TARGET_COLUMN].values

        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y,
        )
        logger.info(
            "Split → train=%d  test=%d  pos_rate=%.2f%%",
            len(y_tr), len(y_te), y_tr.mean() * 100,
        )
        return X_tr, X_te, y_tr, y_te

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform unseen data using fitted encoder/scaler (inference time)."""
        df = self._clean(df)
        df = self._encode(df, fit=False)
        df = self._scale(df, fit=False)

        # Align columns — add any missing with zeros
        for col in self.feature_names:
            if col not in df.columns:
                df[col] = 0.0
        return df[self.feature_names].values

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self) -> None:
        """Persist scaler and label-encoders to models/."""
        ensure_models_dir()
        with open(SCALER_PATH, "wb") as f:
            pickle.dump(self.scaler, f)
        with open(ENCODERS_PATH, "wb") as f:
            pickle.dump(
                {"label_encoders": self.label_encoders,
                 "feature_names":  self.feature_names},
                f,
            )
        logger.info("Preprocessing artefacts saved.")

    def load(self) -> None:
        """Reload persisted artefacts for inference."""
        with open(SCALER_PATH, "rb") as f:
            self.scaler = pickle.load(f)
        with open(ENCODERS_PATH, "rb") as f:
            payload = pickle.load(f)
            self.label_encoders = payload["label_encoders"]
            self.feature_names  = payload["feature_names"]
        logger.info("Preprocessing artefacts loaded.")

    # ── Private helpers ───────────────────────────────────────────────────────

    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop id column; impute missing values."""
        df = df.copy()
        df.drop(columns=["customer_id"], errors="ignore", inplace=True)

        for col in NUMERICAL_FEATURES:
            if col in df.columns and df[col].isna().any():
                df[col].fillna(df[col].median(), inplace=True)

        for col in CATEGORICAL_FEATURES:
            if col in df.columns and df[col].isna().any():
                df[col].fillna(df[col].mode()[0], inplace=True)

        return df

    def _encode(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        """Label-encode every categorical column."""
        df = df.copy()
        for col in CATEGORICAL_FEATURES:
            if col not in df.columns:
                continue
            if fit:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
            else:
                le = self.label_encoders[col]
                known = set(le.classes_)
                df[col] = (
                    df[col].astype(str)
                           .apply(lambda x: x if x in known else le.classes_[0])
                )
                df[col] = le.transform(df[col])
        return df

    def _scale(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        """StandardScale numerical columns."""
        df   = df.copy()
        cols = [c for c in NUMERICAL_FEATURES if c in df.columns]
        if fit:
            df[cols] = self.scaler.fit_transform(df[cols])
        else:
            df[cols] = self.scaler.transform(df[cols])
        return df
