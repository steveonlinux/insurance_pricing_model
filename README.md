# Insurance Pricing Model

An actuarial pricing project that estimates policy level expected insurance cost using separate claim frequency and claim severity models.

![](./outputs/figures/severity_calibration_by_decile.png)

## Project Objective

The goal is to predict the expected loss cost for an insurance policy. The workflow models:

1. **Claim frequency**: expected number of claims per policy exposure period.
2. **Claim severity**: expected claim cost when a claim occurs.
3. **Pure premium**: expected annual frequency multiplied by expected severity.

\[
\text{Pure Premium} = E[\text{Frequency}] \times E[\text{Severity}]
\]

## Modeling Approach

- Frequency model: Poisson generalized linear model with log link.
- Exposure handling: policy exposure is included as a log offset in the frequency model.
- Severity model: Gamma generalized linear model with log link.
- Validation: out-of-sample 80/20 train-test split.
- Interpretation: GLM coefficients identify how each rating factor affects frequency and severity on the log scale.

## Repository Structure

```text
insurance_pricing_model/
├── data/
│   └── insurance_policy_claims.csv
├── models/
│   ├── poisson_frequency_glm.pickle
│   └── gamma_severity_glm.pickle
├── notebooks/
│   └── insurance_pricing_model.ipynb
├── outputs/
│   ├── figures/
│   ├── model_metrics.csv
│   ├── policy_pricing_predictions.csv
│   └── pricing_calibration_by_decile.csv
├── reports/
│   ├── frequency_model_summary.txt
│   ├── severity_model_summary.txt
│   └── model_report.md
├── src/
│   ├── config.py
│   ├── data_generation.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── train.py
│   └── visualize.py
├── tests/
│   └── test_pipeline.py
├── requirements.txt
└── README.md
```

## Dataset

The included dataset is a realistic synthetic policy level claim dataset with the following fields:

- `policy_id`
- `exposure`
- `age`
- `vehicle_age`
- `vehicle_value`
- `annual_mileage`
- `prior_claims`
- `region`
- `vehicle_type`
- `coverage`
- `credit_score_band`
- `claim_count`
- `total_claim_cost`
- `avg_claim_cost`
- `loss_cost_per_exposure`

The dataset is designed to resemble an auto insurance pricing problem, where rating variables influence both claim frequency and claim severity.

## Setup

From the project root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the Full Pipeline

```bash
python -m src.train
```

This command will:

1. Load the insurance dataset.
2. Generate the dataset if it does not already exist.
3. Split data into training and test sets.
4. Fit the Poisson frequency GLM.
5. Fit the Gamma severity GLM.
6. Combine both models into a pure premium prediction.
7. Save scored policy predictions.
8. Save model metrics, calibration tables, model summaries, and plots.

## Generate a Fresh Dataset

```bash
python -m src.data_generation --rows 12000 --seed 42
```

## Score Policies

After training, score a CSV file with:

```bash
python -m src.predict --input data/insurance_policy_claims.csv --output outputs/scored_policies.csv
```

The scored output includes:

- `predicted_claim_count`
- `predicted_annual_frequency`
- `predicted_severity`
- `predicted_expected_loss`
- `predicted_pure_premium`
- `indicated_premium_30pct_load`

## Key Outputs

### Model Metrics

`outputs/model_metrics.csv` reports out-of-sample error metrics for:

- Frequency model
- Severity model
- Combined pure premium model

### Calibration Table

`outputs/pricing_calibration_by_decile.csv` groups test policies by predicted pure premium decile and compares:

- Actual claim frequency vs. predicted claim frequency
- Actual loss cost vs. predicted loss cost
- Actual claims vs. predicted claims
- Actual loss vs. predicted loss

### Visualizations

![](./outputs/figures/frequency_calibration_by_decile.png)

The `outputs/figures/` folder contains:

- `frequency_calibration_by_decile.png`
- `loss_cost_calibration_by_decile.png`
- `severity_calibration_by_decile.png`
- `predicted_pure_premium_distribution.png`
- `actual_vs_predicted_loss.png`
- `risk_factor_coefficients.png`
