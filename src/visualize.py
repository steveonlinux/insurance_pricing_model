from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import FIGURE_DIR


sns.set_theme(style="whitegrid")


def _savefig(name: str) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / name, dpi=180, bbox_inches="tight")
    plt.close()


def plot_frequency_calibration(calibration: pd.DataFrame) -> None:
    plot_df = calibration[["pricing_decile", "actual_frequency", "predicted_frequency"]].melt(
        id_vars="pricing_decile", var_name="series", value_name="frequency"
    )
    plt.figure(figsize=(9, 5))
    sns.lineplot(data=plot_df, x="pricing_decile", y="frequency", hue="series", marker="o")
    plt.title("Actual vs. Predicted Claim Frequency by Pricing Decile")
    plt.xlabel("Predicted Pure Premium Decile")
    plt.ylabel("Annual Claim Frequency")
    _savefig("frequency_calibration_by_decile.png")


def plot_loss_cost_calibration(calibration: pd.DataFrame) -> None:
    plot_df = calibration[["pricing_decile", "actual_loss_cost", "predicted_loss_cost"]].melt(
        id_vars="pricing_decile", var_name="series", value_name="loss_cost"
    )
    plt.figure(figsize=(9, 5))
    sns.lineplot(data=plot_df, x="pricing_decile", y="loss_cost", hue="series", marker="o")
    plt.title("Actual vs. Predicted Loss Cost by Pricing Decile")
    plt.xlabel("Predicted Pure Premium Decile")
    plt.ylabel("Loss Cost per Exposure")
    _savefig("loss_cost_calibration_by_decile.png")


def plot_predicted_premium_distribution(scored_test: pd.DataFrame) -> None:
    plt.figure(figsize=(9, 5))
    plt.hist(scored_test["predicted_pure_premium"], bins=40)
    plt.title("Distribution of Predicted Pure Premium")
    plt.xlabel("Predicted Annual Pure Premium")
    plt.ylabel("Policy Count")
    _savefig("predicted_pure_premium_distribution.png")


def plot_actual_vs_predicted_loss(scored_test: pd.DataFrame) -> None:
    sample = scored_test.sample(min(1200, len(scored_test)), random_state=7).copy()
    sample["actual_loss_capped"] = sample["total_claim_cost"].clip(upper=sample["total_claim_cost"].quantile(0.98))
    sample["predicted_loss_capped"] = sample["predicted_expected_loss"].clip(
        upper=sample["predicted_expected_loss"].quantile(0.98)
    )
    plt.figure(figsize=(7, 6))
    sns.scatterplot(data=sample, x="predicted_loss_capped", y="actual_loss_capped", alpha=0.45)
    upper = max(sample["predicted_loss_capped"].max(), sample["actual_loss_capped"].max())
    plt.plot([0, upper], [0, upper], linestyle="--")
    plt.title("Actual vs. Predicted Policy Loss")
    plt.xlabel("Predicted Expected Loss")
    plt.ylabel("Actual Loss")
    _savefig("actual_vs_predicted_loss.png")


def plot_risk_factor_coefficients(frequency_model, severity_model) -> None:
    freq_params = frequency_model.params.drop("Intercept", errors="ignore").rename("frequency_log_effect")
    sev_params = severity_model.params.drop("Intercept", errors="ignore").rename("severity_log_effect")
    params = pd.concat([freq_params, sev_params], axis=1).reset_index(names="feature")
    params = params.melt(id_vars="feature", var_name="model", value_name="coefficient").dropna()
    params["abs_coef"] = params["coefficient"].abs()
    top_features = params.groupby("feature")["abs_coef"].max().nlargest(14).index
    params = params[params["feature"].isin(top_features)]

    plt.figure(figsize=(10, 7))
    sns.barplot(data=params, y="feature", x="coefficient", hue="model")
    plt.axvline(0, linewidth=1)
    plt.title("Largest GLM Coefficients by Model")
    plt.xlabel("Log-Scale Coefficient")
    plt.ylabel("Risk Factor")
    _savefig("risk_factor_coefficients.png")


def plot_severity_fit(scored_test: pd.DataFrame) -> None:
    sev = scored_test.loc[scored_test["claim_count"] > 0].copy()
    if sev.empty:
        return
    sev["severity_decile"] = pd.qcut(sev["predicted_severity"].rank(method="first"), 10, labels=False) + 1
    table = (
        sev.groupby("severity_decile", observed=True)
        .agg(actual_severity=("avg_claim_cost", "mean"), predicted_severity=("predicted_severity", "mean"))
        .reset_index()
    )
    plot_df = table.melt(id_vars="severity_decile", var_name="series", value_name="severity")
    plt.figure(figsize=(9, 5))
    sns.lineplot(data=plot_df, x="severity_decile", y="severity", hue="series", marker="o")
    plt.title("Actual vs. Predicted Severity by Severity Decile")
    plt.xlabel("Predicted Severity Decile")
    plt.ylabel("Average Claim Cost")
    _savefig("severity_calibration_by_decile.png")


def create_all_plots(scored_test: pd.DataFrame, calibration: pd.DataFrame, frequency_model, severity_model) -> None:
    plot_frequency_calibration(calibration)
    plot_loss_cost_calibration(calibration)
    plot_predicted_premium_distribution(scored_test)
    plot_actual_vs_predicted_loss(scored_test)
    plot_risk_factor_coefficients(frequency_model, severity_model)
    plot_severity_fit(scored_test)
