from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
REPORT_DIR = PROJECT_ROOT / "reports"

DATA_FILE = DATA_DIR / "insurance_policy_claims.csv"
PREDICTIONS_FILE = OUTPUT_DIR / "policy_pricing_predictions.csv"
METRICS_FILE = OUTPUT_DIR / "model_metrics.csv"
CALIBRATION_FILE = OUTPUT_DIR / "pricing_calibration_by_decile.csv"
FREQUENCY_MODEL_FILE = MODEL_DIR / "poisson_frequency_glm.pickle"
SEVERITY_MODEL_FILE = MODEL_DIR / "gamma_severity_glm.pickle"
RANDOM_SEED = 42

FEATURES = [
    "age",
    "vehicle_age",
    "vehicle_value",
    "annual_mileage",
    "prior_claims",
    "region",
    "vehicle_type",
    "coverage",
    "credit_score_band",
]

NUMERIC_FEATURES = [
    "age",
    "vehicle_age",
    "vehicle_value",
    "annual_mileage",
    "prior_claims",
]

CATEGORICAL_FEATURES = [
    "region",
    "vehicle_type",
    "coverage",
    "credit_score_band",
]

FORMULA_TERMS = (
    "age + vehicle_age + vehicle_value + annual_mileage + prior_claims + "
    "C(region) + C(vehicle_type) + C(coverage) + C(credit_score_band)"
)
