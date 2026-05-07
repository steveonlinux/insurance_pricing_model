from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import CALIBRATION_FILE, METRICS_FILE, PREDICTIONS_FILE
from src.train import build_calibration_table, evaluate


def evaluate_predictions(predictions_path: Path = PREDICTIONS_FILE) -> tuple[pd.DataFrame, pd.DataFrame]:
    scored = pd.read_csv(predictions_path)
    metrics, calibration = evaluate(scored)
    metrics.to_csv(METRICS_FILE, index=False)
    calibration.to_csv(CALIBRATION_FILE, index=False)
    return metrics, calibration


if __name__ == "__main__":
    metrics, calibration = evaluate_predictions()
    print(metrics.to_string(index=False))
    print()
    print(calibration.to_string(index=False))
