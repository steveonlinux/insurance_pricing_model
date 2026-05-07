import pandas as pd

from src.data_generation import create_synthetic_insurance_data
from src.train import add_predictions, fit_frequency_model, fit_severity_model


def test_dataset_has_required_columns():
    df = create_synthetic_insurance_data(n_policies=500, seed=123)
    required = {
        "policy_id",
        "exposure",
        "age",
        "vehicle_age",
        "vehicle_value",
        "annual_mileage",
        "prior_claims",
        "region",
        "vehicle_type",
        "coverage",
        "credit_score_band",
        "claim_count",
        "total_claim_cost",
        "avg_claim_cost",
    }
    assert required.issubset(df.columns)
    assert len(df) == 500


def test_training_and_prediction_outputs_are_positive():
    df = create_synthetic_insurance_data(n_policies=1200, seed=321)
    train = df.sample(frac=0.8, random_state=1)
    test = df.drop(train.index)
    frequency_model = fit_frequency_model(train)
    severity_model = fit_severity_model(train)
    scored = add_predictions(test, frequency_model, severity_model)
    assert (scored["predicted_claim_count"] > 0).all()
    assert (scored["predicted_severity"] > 0).all()
    assert (scored["predicted_pure_premium"] > 0).all()
