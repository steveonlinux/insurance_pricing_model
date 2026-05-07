from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import statsmodels.api as sm

from src.config import DATA_FILE, FREQUENCY_MODEL_FILE, PREDICTIONS_FILE, SEVERITY_MODEL_FILE
from src.train import add_predictions


def load_models():
    frequency_model = sm.load(FREQUENCY_MODEL_FILE)
    severity_model = sm.load(SEVERITY_MODEL_FILE)
    return frequency_model, severity_model


def score_file(input_path: Path, output_path: Path) -> pd.DataFrame:
    df = pd.read_csv(input_path)
    frequency_model, severity_model = load_models()
    scored = add_predictions(df, frequency_model, severity_model)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(output_path, index=False)
    return scored


def main() -> None:
    parser = argparse.ArgumentParser(description="Score insurance policies with the trained pricing models.")
    parser.add_argument("--input", type=Path, default=DATA_FILE, help="CSV file to score.")
    parser.add_argument("--output", type=Path, default=PREDICTIONS_FILE, help="Scored CSV output path.")
    args = parser.parse_args()
    scored = score_file(args.input, args.output)
    cols = [
        "policy_id",
        "predicted_annual_frequency",
        "predicted_severity",
        "predicted_pure_premium",
        "indicated_premium_30pct_load",
    ]
    print(scored[cols].head(10).to_string(index=False))
    print(f"\nSaved scored policies to {args.output}")


if __name__ == "__main__":
    main()
