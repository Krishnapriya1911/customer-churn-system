"""
src/predict.py
──────────────
Inference utilities — single record and batch prediction.

Usage
─────
    from src.predict import ChurnPredictor

    predictor = ChurnPredictor()          # loads model + artefacts from disk

    # Single
    result = predictor.predict_one({
        "tenure": 12, "monthly_charges": 79.5, ...
    })
    # → {"churn_probability": 0.82, "risk_level": "High", "churn_prediction": 1}

    # Batch
    results_df = predictor.predict_batch(dataframe)
"""

import os
import pickle
import sys
from typing import Any, Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.preprocess import ChurnPreprocessor
from utils.helpers import (
    MODEL_PATH,
    categorise_risk,
    get_logger,
    model_exists,
)

logger = get_logger(__name__)


class ChurnPredictor:
    """
    Load trained artefacts and expose prediction methods.

    Raises
    ------
    FileNotFoundError  if any of the three artefact files are missing.
                       Run `python src/train.py` to generate them.
    """

    def __init__(self) -> None:
        if not model_exists():
            raise FileNotFoundError(
                "Trained model artefacts not found. "
                "Run  `python src/train.py`  first."
            )
        with open(MODEL_PATH, "rb") as f:
            self.model = pickle.load(f)

        self.preprocessor = ChurnPreprocessor()
        self.preprocessor.load()
        logger.info("ChurnPredictor ready — model loaded.")

    # ── Public API ────────────────────────────────────────────────────────────

    def predict_one(self, customer: Dict[str, Any]) -> Dict[str, Any]:
        """
        Score a single customer dict.

        Returns
        -------
        dict with keys:
            churn_probability : float [0, 1]
            risk_level        : "High" | "Medium" | "Low"
            churn_prediction  : 0 | 1
        """
        df    = pd.DataFrame([customer])
        proba = self._infer(df)[0]
        return {
            "churn_probability": round(float(proba), 4),
            "risk_level":        categorise_risk(proba),
            "churn_prediction":  int(proba >= 0.5),
        }

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Score a DataFrame of customers.

        Returns the input DataFrame with three appended columns:
            churn_probability, risk_level, churn_prediction
        """
        probas = self._infer(df)
        result = df.copy()
        result["churn_probability"] = np.round(probas, 4)
        result["risk_level"]        = [categorise_risk(p) for p in probas]
        result["churn_prediction"]  = (probas >= 0.5).astype(int)
        return result

    def feature_importance(self) -> pd.DataFrame:
        """Return DataFrame of XGBoost feature importances (sorted desc)."""
        return (
            pd.DataFrame({
                "feature":    self.preprocessor.feature_names,
                "importance": self.model.feature_importances_,
            })
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    # ── Private ───────────────────────────────────────────────────────────────

    def _infer(self, df: pd.DataFrame) -> np.ndarray:
        """Transform → predict_proba → return probability of churn."""
        X = self.preprocessor.transform(df)
        return self.model.predict_proba(X)[:, 1]
