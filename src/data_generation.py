import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_FILE, RANDOM_SEED


def _sample_categories(rng: np.random.Generator, n: int) -> dict:
    return {
        "region": rng.choice(["Urban", "Suburban", "Rural"], size=n, p=[0.42, 0.38, 0.20]),
        "vehicle_type": rng.choice(["Sedan", "SUV", "Truck", "Sports"], size=n, p=[0.45, 0.30, 0.18, 0.07]),
        "coverage": rng.choice(["Basic", "Standard", "Premium"], size=n, p=[0.34, 0.46, 0.20]),
        "credit_score_band": rng.choice(["Low", "Medium", "High"], size=n, p=[0.22, 0.50, 0.28]),
    }


def create_synthetic_insurance_data(n_policies: int = 12000, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age = np.clip(rng.normal(44, 14, n_policies).round(), 18, 85).astype(int)
    vehicle_age = np.clip(rng.gamma(3.0, 2.2, n_policies).round(), 0, 25).astype(int)
    vehicle_value = np.clip(rng.lognormal(mean=np.log(26000), sigma=0.45, size=n_policies), 4500, 90000).round(2)
    annual_mileage = np.clip(rng.normal(11800, 3900, n_policies), 2500, 32000).round().astype(int)
    exposure = rng.choice([0.25, 0.50, 0.75, 1.00], size=n_policies, p=[0.06, 0.12, 0.16, 0.66])
    prior_claims = rng.poisson(lam=np.clip(0.09 + (annual_mileage - 8000) / 95000 + (age < 25) * 0.10, 0.02, 0.65))
    cats = _sample_categories(rng, n_policies)

    df = pd.DataFrame(
        {
            "policy_id": np.arange(100000, 100000 + n_policies),
            "exposure": exposure,
            "age": age,
            "vehicle_age": vehicle_age,
            "vehicle_value": vehicle_value,
            "annual_mileage": annual_mileage,
            "prior_claims": prior_claims,
            **cats,
        }
    )

    region_freq = df["region"].map({"Urban": 0.23, "Suburban": 0.00, "Rural": -0.14}).astype(float)
    vehicle_freq = df["vehicle_type"].map({"Sedan": 0.00, "SUV": 0.08, "Truck": 0.17, "Sports": 0.42}).astype(float)
    coverage_freq = df["coverage"].map({"Basic": -0.08, "Standard": 0.00, "Premium": 0.12}).astype(float)
    credit_freq = df["credit_score_band"].map({"Low": 0.25, "Medium": 0.06, "High": -0.10}).astype(float)

    log_annual_frequency = (
        -2.35
        + 0.32 * (df["age"] < 25).astype(float)
        + 0.11 * (df["age"] > 70).astype(float)
        + 0.018 * df["vehicle_age"]
        + 0.000022 * (df["annual_mileage"] - 11000)
        + 0.36 * df["prior_claims"]
        + region_freq
        + vehicle_freq
        + coverage_freq
        + credit_freq
    )
    annual_frequency = np.exp(log_annual_frequency)
    expected_claim_count = annual_frequency * df["exposure"]
    claim_count = rng.poisson(expected_claim_count)

    region_sev = df["region"].map({"Urban": 0.12, "Suburban": 0.00, "Rural": 0.05}).astype(float)
    vehicle_sev = df["vehicle_type"].map({"Sedan": 0.00, "SUV": 0.13, "Truck": 0.20, "Sports": 0.44}).astype(float)
    coverage_sev = df["coverage"].map({"Basic": -0.12, "Standard": 0.00, "Premium": 0.23}).astype(float)
    credit_sev = df["credit_score_band"].map({"Low": 0.08, "Medium": 0.03, "High": -0.04}).astype(float)

    log_mean_severity = (
        np.log(4200)
        + 0.0000065 * (df["vehicle_value"] - 26000)
        + 0.015 * df["vehicle_age"]
        + 0.05 * (df["age"] < 25).astype(float)
        + region_sev
        + vehicle_sev
        + coverage_sev
        + credit_sev
    )
    mean_severity = np.exp(log_mean_severity)

    total_claim_cost = np.zeros(n_policies)
    claim_severity_shape = 2.1
    for i, count in enumerate(claim_count):
        if count > 0:
            claim_sizes = rng.gamma(shape=claim_severity_shape, scale=mean_severity.iloc[i] / claim_severity_shape, size=count)
            total_claim_cost[i] = claim_sizes.sum()

    df["claim_count"] = claim_count.astype(int)
    df["total_claim_cost"] = total_claim_cost.round(2)
    df["avg_claim_cost"] = np.where(df["claim_count"] > 0, df["total_claim_cost"] / df["claim_count"], np.nan).round(2)
    df["loss_cost_per_exposure"] = (df["total_claim_cost"] / df["exposure"]).round(2)

    return df


def save_dataset(path: Path = DATA_FILE, n_policies: int = 12000, seed: int = RANDOM_SEED) -> pd.DataFrame:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = create_synthetic_insurance_data(n_policies=n_policies, seed=seed)
    df.to_csv(path, index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a policy-level insurance pricing dataset.")
    parser.add_argument("--rows", type=int, default=12000, help="Number of policies to generate.")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed.")
    parser.add_argument("--output", type=Path, default=DATA_FILE, help="CSV output path.")
    args = parser.parse_args()
    df = save_dataset(path=args.output, n_policies=args.rows, seed=args.seed)
    print(f"Saved {len(df):,} policies to {args.output}")


if __name__ == "__main__":
    main()
