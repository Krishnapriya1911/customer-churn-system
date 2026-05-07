"""
utils/helpers.py
────────────────
Central configuration hub and shared utility functions.

All project-wide constants live here so every module imports from one place —
no hardcoding, no config files to keep in sync.
"""

import logging
import os
import sys
from typing import List

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT_DIR, "models")
DATA_DIR   = os.path.join(ROOT_DIR, "data")

MODEL_PATH         = os.path.join(MODELS_DIR, "churn_model.pkl")
SCALER_PATH        = os.path.join(MODELS_DIR, "scaler.pkl")
ENCODERS_PATH      = os.path.join(MODELS_DIR, "label_encoders.pkl")
FEATURE_IMP_PATH   = os.path.join(MODELS_DIR, "feature_importance.csv")
RAW_DATA_PATH      = os.path.join(DATA_DIR,   "churn_data.csv")

# ── Dataset ───────────────────────────────────────────────────────────────────
N_SAMPLES    = 10_000
CHURN_RATE   = 0.27        # ~27 % minority class
RANDOM_STATE = 42

# ── Features ──────────────────────────────────────────────────────────────────
NUMERICAL_FEATURES: List[str] = [
    "tenure",
    "monthly_charges",
    "total_charges",
    "num_products",
    "support_calls",
    "usage_gb",
    "avg_call_duration",
    "payment_delay_days",
]

CATEGORICAL_FEATURES: List[str] = [
    "contract_type",
    "payment_method",
    "internet_service",
    "gender",
]

ALL_FEATURES: List[str] = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "churn"

# ── Allowed categorical values (used for Pydantic validation) ─────────────────
CONTRACT_TYPES    = ["Month-to-Month", "One-Year", "Two-Year"]
PAYMENT_METHODS   = ["Electronic Check", "Mailed Check", "Bank Transfer", "Credit Card"]
INTERNET_SERVICES = ["DSL", "Fiber Optic", "No"]
GENDERS           = ["Male", "Female"]

# ── Model hyper-parameters ────────────────────────────────────────────────────
XGB_PARAMS = dict(
    n_estimators       = 300,
    max_depth          = 6,
    learning_rate      = 0.05,
    subsample          = 0.8,
    colsample_bytree   = 0.8,
    min_child_weight   = 3,
    gamma              = 0.1,
    reg_alpha          = 0.1,
    reg_lambda         = 1.0,
    eval_metric        = "auc",
    random_state       = RANDOM_STATE,
    n_jobs             = -1,
)

TEST_SIZE     = 0.20
CV_FOLDS      = 5

# SMOTE settings
SMOTE_SAMPLING_STRATEGY = 0.5
SMOTE_K_NEIGHBORS       = 5

# ── Risk thresholds ───────────────────────────────────────────────────────────
HIGH_RISK_THRESHOLD   = 0.65   # prob >= 0.65  → High
MEDIUM_RISK_THRESHOLD = 0.35   # prob >= 0.35  → Medium
                                # prob <  0.35  → Low

# ── API ───────────────────────────────────────────────────────────────────────
API_HOST    = "0.0.0.0"
API_PORT    = 8000
API_VERSION = "1.0.0"
API_TITLE   = "Customer Churn Prediction API"

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
LOG_DATE   = "%Y-%m-%d %H:%M:%S"


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """
    Return a configured logger for the given module name.

    Usage
    -----
        from utils.helpers import get_logger
        logger = get_logger(__name__)
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE))
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


def categorise_risk(probability: float) -> str:
    """
    Map a churn probability to a business risk label.

    Parameters
    ----------
    probability : float in [0, 1]

    Returns
    -------
    "High" | "Medium" | "Low"
    """
    if probability >= HIGH_RISK_THRESHOLD:
        return "High"
    if probability >= MEDIUM_RISK_THRESHOLD:
        return "Medium"
    return "Low"


def ensure_models_dir() -> None:
    """Create the models/ directory if it doesn't exist."""
    os.makedirs(MODELS_DIR, exist_ok=True)


def model_exists() -> bool:
    """Return True only when all three artefact files are present."""
    return all(
        os.path.exists(p)
        for p in (MODEL_PATH, SCALER_PATH, ENCODERS_PATH)
    )
