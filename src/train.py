from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.metrics import mean_absolute_error, mean_gamma_deviance, mean_poisson_deviance, mean_squared_error
from sklearn.model_selection import train_test_split

from src.config import (
    CALIBRATION_FILE,
    DATA_FILE,
    FIGURE_DIR,
    FORMULA_TERMS,
    FREQUENCY_MODEL_FILE,
    METRICS_FILE,
    OUTPUT_DIR,
    PREDICTIONS_FILE,
    RANDOM_SEED,
    REPORT_DIR,
    SEVERITY_MODEL_FILE,
)
from src.data_generation import save_dataset
from src.visualize import create_all_plots


def load_or_create_dataset(path: Path = DATA_FILE) -> pd.DataFrame:
    if not path.exists():
        return save_dataset(path=path)
    return pd.read_csv(path)


def fit_frequency_model(train_df: pd.DataFrame):
    formula = f"claim_count ~ {FORMULA_TERMS}"
    offset = np.log(train_df["exposure"].clip(lower=1e-6))
    model = smf.glm(
        formula=formula,
        data=train_df,
        family=sm.families.Poisson(),
        offset=offset,
    ).fit()
    return model


def fit_severity_model(train_df: pd.DataFrame):
    severity_train = train_df.loc[train_df["claim_count"] > 0].copy()
    formula = f"avg_claim_cost ~ {FORMULA_TERMS}"
    model = smf.glm(
        formula=formula,
        data=severity_train,
        family=sm.families.Gamma(link=sm.families.links.Log()),
        freq_weights=severity_train["claim_count"],
    ).fit()
    return model


def add_predictions(df: pd.DataFrame, frequency_model, severity_model) -> pd.DataFrame:
    scored = df.copy()
    offset = np.log(scored["exposure"].clip(lower=1e-6))
    scored["predicted_claim_count"] = frequency_model.predict(scored, offset=offset)
    scored["predicted_annual_frequency"] = scored["predicted_claim_count"] / scored["exposure"].clip(lower=1e-6)
    scored["predicted_severity"] = severity_model.predict(scored)
    scored["predicted_expected_loss"] = scored["predicted_claim_count"] * scored["predicted_severity"]
    scored["predicted_pure_premium"] = scored["predicted_annual_frequency"] * scored["predicted_severity"]
    scored["indicated_premium_30pct_load"] = scored["predicted_pure_premium"] / 0.70
    return scored


def build_calibration_table(scored_test: pd.DataFrame) -> pd.DataFrame:
    calibration = scored_test.copy()
    calibration["pricing_decile"] = pd.qcut(
        calibration["predicted_pure_premium"].rank(method="first"),
        q=10,
        labels=False,
    ) + 1
    table = (
        calibration.groupby("pricing_decile", observed=True)
        .agg(
            policies=("policy_id", "count"),
            exposure=("exposure", "sum"),
            actual_claims=("claim_count", "sum"),
            predicted_claims=("predicted_claim_count", "sum"),
            actual_loss=("total_claim_cost", "sum"),
            predicted_loss=("predicted_expected_loss", "sum"),
            avg_predicted_pure_premium=("predicted_pure_premium", "mean"),
        )
        .reset_index()
    )
    table["actual_frequency"] = table["actual_claims"] / table["exposure"]
    table["predicted_frequency"] = table["predicted_claims"] / table["exposure"]
    table["actual_loss_cost"] = table["actual_loss"] / table["exposure"]
    table["predicted_loss_cost"] = table["predicted_loss"] / table["exposure"]
    return table.round(4)


def evaluate(scored_test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    y_count = scored_test["claim_count"].to_numpy()
    pred_count = scored_test["predicted_claim_count"].clip(lower=1e-8).to_numpy()

    frequency_metrics = {
        "model": "frequency_poisson_glm",
        "target": "claim_count",
        "mae": mean_absolute_error(y_count, pred_count),
        "rmse": np.sqrt(mean_squared_error(y_count, pred_count)),
        "deviance": mean_poisson_deviance(y_count, pred_count),
    }

    severity_test = scored_test.loc[scored_test["claim_count"] > 0].copy()
    y_severity = severity_test["avg_claim_cost"].clip(lower=1e-8).to_numpy()
    pred_severity = severity_test["predicted_severity"].clip(lower=1e-8).to_numpy()
    severity_metrics = {
        "model": "severity_gamma_glm",
        "target": "avg_claim_cost",
        "mae": mean_absolute_error(y_severity, pred_severity),
        "rmse": np.sqrt(mean_squared_error(y_severity, pred_severity)),
        "deviance": mean_gamma_deviance(y_severity, pred_severity),
    }

    y_loss = scored_test["total_claim_cost"].to_numpy()
    pred_loss = scored_test["predicted_expected_loss"].clip(lower=1e-8).to_numpy()
    premium_metrics = {
        "model": "combined_pure_premium",
        "target": "total_claim_cost",
        "mae": mean_absolute_error(y_loss, pred_loss),
        "rmse": np.sqrt(mean_squared_error(y_loss, pred_loss)),
        "deviance": np.nan,
    }

    metrics = pd.DataFrame([frequency_metrics, severity_metrics, premium_metrics]).round(4)
    calibration = build_calibration_table(scored_test)
    return metrics, calibration


def save_model_summaries(frequency_model, severity_model) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORT_DIR / "frequency_model_summary.txt", "w", encoding="utf-8") as f:
        f.write(frequency_model.summary().as_text())
    with open(REPORT_DIR / "severity_model_summary.txt", "w", encoding="utf-8") as f:
        f.write(severity_model.summary().as_text())


def save_project_report(metrics: pd.DataFrame, calibration: pd.DataFrame, train_rows: int, test_rows: int) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report = f"""# Insurance Pricing Model Report

## Objective

This project estimates expected insurance cost at the policy level by modeling claim frequency and claim severity separately, then combining the two predictions into a pure premium.

## Modeling Design

- Frequency model: Poisson generalized linear model with log link and an exposure offset.
- Severity model: Gamma generalized linear model with log link, trained only on policies with positive claim counts.
- Pure premium: predicted annual claim frequency multiplied by predicted average claim severity.
- Validation method: 80/20 train-test split using a fixed random seed.

## Data Split

- Training rows: {train_rows:,}
- Test rows: {test_rows:,}

## Out-of-Sample Metrics

{metrics.to_markdown(index=False)}

## Calibration by Predicted Pricing Decile

{calibration.to_markdown(index=False)}

## Included Outputs

- `outputs/policy_pricing_predictions.csv`: scored policy-level test set.
- `outputs/model_metrics.csv`: validation metrics.
- `outputs/pricing_calibration_by_decile.csv`: actual vs. predicted results by pricing decile.
- `outputs/figures/`: diagnostic charts and pricing visuals.
- `reports/frequency_model_summary.txt`: Poisson GLM summary.
- `reports/severity_model_summary.txt`: Gamma GLM summary.
"""
    (REPORT_DIR / "model_report.md").write_text(report, encoding="utf-8")


def run_training(data_path: Path = DATA_FILE) -> tuple[pd.DataFrame, pd.DataFrame]:
    for directory in [OUTPUT_DIR, FIGURE_DIR, REPORT_DIR, FREQUENCY_MODEL_FILE.parent, SEVERITY_MODEL_FILE.parent]:
        directory.mkdir(parents=True, exist_ok=True)

    df = load_or_create_dataset(data_path)
    train_df, test_df = train_test_split(df, test_size=0.20, random_state=RANDOM_SEED)

    frequency_model = fit_frequency_model(train_df)
    severity_model = fit_severity_model(train_df)

    scored_test = add_predictions(test_df, frequency_model, severity_model)
    metrics, calibration = evaluate(scored_test)

    scored_test.sort_values("policy_id").to_csv(PREDICTIONS_FILE, index=False)
    metrics.to_csv(METRICS_FILE, index=False)
    calibration.to_csv(CALIBRATION_FILE, index=False)

    frequency_model.save(FREQUENCY_MODEL_FILE)
    severity_model.save(SEVERITY_MODEL_FILE)
    save_model_summaries(frequency_model, severity_model)
    create_all_plots(scored_test, calibration, frequency_model, severity_model)
    save_project_report(metrics, calibration, len(train_df), len(test_df))

    return metrics, calibration


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the insurance pricing model and write outputs.")
    parser.add_argument("--data", type=Path, default=DATA_FILE, help="Input policy claims CSV.")
    args = parser.parse_args()
    metrics, calibration = run_training(args.data)
    print("Training complete. Metrics:")
    print(metrics.to_string(index=False))
    print("\nCalibration by decile:")
    print(calibration.to_string(index=False))


if __name__ == "__main__":
    main()
