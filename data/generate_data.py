"""
data/generate_data.py
─────────────────────
Generates a realistic synthetic customer churn dataset and saves it to
data/churn_data.csv.

Business context
────────────────
Simulates a telecom / SaaS company with ~27 % annual churn.
All inter-feature correlations are deliberately realistic:
  • Long-tenure + annual contract      → rarely churn
  • Month-to-month + high charges      → likely churn
  • Many support calls + payment delay → strong churn signal

Run standalone
──────────────
    python data/generate_data.py
    python data/generate_data.py --n 5000
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

# Make project root importable when running standalone
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.helpers import (
    CHURN_RATE,
    CONTRACT_TYPES,
    GENDERS,
    INTERNET_SERVICES,
    N_SAMPLES,
    PAYMENT_METHODS,
    RANDOM_STATE,
    RAW_DATA_PATH,
    get_logger,
)

logger = get_logger(__name__)


def generate(
    n_samples: int = N_SAMPLES,
    churn_rate: float = CHURN_RATE,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """
    Build a synthetic churn dataset with realistic feature correlations.

    Returns
    -------
    pd.DataFrame  — n_samples rows, 14 columns including binary 'churn'.
    """
    rng = np.random.default_rng(random_state)

    # ── Categorical base ──────────────────────────────────────────────────────
    contract      = rng.choice(CONTRACT_TYPES,    n_samples, p=[0.55, 0.25, 0.20])
    payment       = rng.choice(PAYMENT_METHODS,   n_samples, p=[0.35, 0.20, 0.25, 0.20])
    internet      = rng.choice(INTERNET_SERVICES, n_samples, p=[0.35, 0.45, 0.20])
    gender        = rng.choice(GENDERS,           n_samples)

    # ── Tenure: contract type drives length-of-stay ───────────────────────────
    tenure_params = {
        "Month-to-Month": (18, 14),
        "One-Year":        (36, 16),
        "Two-Year":        (52, 18),
    }
    tenure = np.array([
        max(1, int(rng.normal(*tenure_params[c]))) for c in contract
    ])

    # ── Monthly charges ───────────────────────────────────────────────────────
    monthly_charges = (
        40
        + (internet == "Fiber Optic") * rng.uniform(20, 50, n_samples)
        + (internet == "DSL")         * rng.uniform(5,  20, n_samples)
        + (contract == "Month-to-Month") * rng.uniform(0, 15, n_samples)
        + rng.normal(0, 5, n_samples)
    ).clip(18, 120)

    total_charges = (
        monthly_charges * tenure + rng.normal(0, 50, n_samples)
    ).clip(20)

    # ── Behavioural features ──────────────────────────────────────────────────
    num_products = rng.integers(1, 7, n_samples)

    support_calls = (
        rng.poisson(1.5, n_samples)
        + (contract == "Month-to-Month") * rng.poisson(0.8, n_samples)
    ).clip(0, 15).astype(int)

    usage_gb = (
        rng.normal(30, 15, n_samples)
        + (internet == "Fiber Optic") * 20
    ).clip(0, 150)

    avg_call_duration  = rng.uniform(1, 45, n_samples)

    payment_delay_days = (
        rng.exponential(3, n_samples)
        + (payment == "Electronic Check") * rng.exponential(2, n_samples)
    ).clip(0, 60).astype(int)

    # ── Churn score (rule-based + noise) ─────────────────────────────────────
    score = (
          0.28 * (contract == "Month-to-Month").astype(float)
        - 0.22 * (tenure / tenure.max())
        + 0.16 * (monthly_charges / monthly_charges.max())
        + 0.16 * (support_calls / 15)
        + 0.10 * (payment_delay_days / 60)
        - 0.08 * (num_products / 6)
        + 0.04 * rng.normal(0, 1, n_samples)
    )
    score = (score - score.min()) / (score.max() - score.min())
    threshold = np.percentile(score, (1 - churn_rate) * 100)
    churn = (score >= threshold).astype(int)

    # ── Assemble ──────────────────────────────────────────────────────────────
    df = pd.DataFrame({
        "customer_id":        [f"C{i:06d}" for i in range(n_samples)],
        "gender":             gender,
        "tenure":             tenure,
        "contract_type":      contract,
        "payment_method":     payment,
        "internet_service":   internet,
        "monthly_charges":    monthly_charges.round(2),
        "total_charges":      total_charges.round(2),
        "num_products":       num_products,
        "support_calls":      support_calls,
        "usage_gb":           usage_gb.round(2),
        "avg_call_duration":  avg_call_duration.round(2),
        "payment_delay_days": payment_delay_days,
        "churn":              churn,
    })

    # Inject ~2 % missing values (realistic)
    for col in ["total_charges", "monthly_charges", "usage_gb"]:
        mask = rng.random(n_samples) < 0.02
        df.loc[mask, col] = np.nan

    actual_rate = df["churn"].mean()
    logger.info(
        "Generated %d rows | churn rate = %.2f%%", n_samples, actual_rate * 100
    )
    return df


def save(df: pd.DataFrame, path: str = RAW_DATA_PATH) -> None:
    """Persist dataset to CSV."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    logger.info("Saved → %s  (%d rows)", path, len(df))


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic churn dataset")
    parser.add_argument("--n",      type=int, default=N_SAMPLES, help="Number of rows")
    parser.add_argument("--output", default=RAW_DATA_PATH,       help="Output CSV path")
    args = parser.parse_args()

    df = generate(n_samples=args.n)
    save(df, path=args.output)

    print("\n── Dataset Summary ─────────────────────────────")
    print(f"  Rows       : {len(df):,}")
    print(f"  Churn rate : {df['churn'].mean():.2%}")
    print(f"  Saved to   : {args.output}")
    print(f"  Columns    : {list(df.columns)}")
    print("────────────────────────────────────────────────\n")


if __name__ == "__main__":
    main()
