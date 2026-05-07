# Insurance Pricing Model Report

## Objective

This project estimates expected insurance cost at the policy level by modeling claim frequency and claim severity separately, then combining the two predictions into a pure premium.

## Modeling Design

- Frequency model: Poisson generalized linear model with log link and an exposure offset.
- Severity model: Gamma generalized linear model with log link, trained only on policies with positive claim counts.
- Pure premium: predicted annual claim frequency multiplied by predicted average claim severity.
- Validation method: 80/20 train-test split using a fixed random seed.

## Data Split

- Training rows: 9,600
- Test rows: 2,400

## Out-of-Sample Metrics

| model                 | target           |       mae |      rmse |   deviance |
|:----------------------|:-----------------|----------:|----------:|-----------:|
| frequency_poisson_glm | claim_count      |    0.2185 |    0.3555 |     0.5175 |
| severity_gamma_glm    | avg_claim_cost   | 3250.45   | 4558.56   |     0.5064 |
| combined_pure_premium | total_claim_cost | 1323.29   | 2626.61   |   nan      |

## Calibration by Predicted Pricing Decile

|   pricing_decile |   policies |   exposure |   actual_claims |   predicted_claims |   actual_loss |   predicted_loss |   avg_predicted_pure_premium |   actual_frequency |   predicted_frequency |   actual_loss_cost |   predicted_loss_cost |
|-----------------:|-----------:|-----------:|----------------:|-------------------:|--------------:|-----------------:|-----------------------------:|-------------------:|----------------------:|-------------------:|----------------------:|
|                1 |        240 |     208.75 |              16 |            18.3137 |       79338.8 |          82281.6 |                      395.474 |             0.0766 |                0.0877 |            380.066 |               394.163 |
|                2 |        240 |     208    |              21 |            21.7024 |      107479   |         106620   |                      512.603 |             0.101  |                0.1043 |            516.725 |               512.598 |
|                3 |        240 |     206.75 |              26 |            23.9955 |      109297   |         124198   |                      599.893 |             0.1258 |                0.1161 |            528.645 |               600.715 |
|                4 |        240 |     204.75 |              28 |            25.7404 |      127678   |         140118   |                      683.989 |             0.1368 |                0.1257 |            623.578 |               684.339 |
|                5 |        240 |     199.75 |              36 |            27.7765 |      182719   |         155720   |                      779.699 |             0.1802 |                0.1391 |            914.736 |               779.576 |
|                6 |        240 |     203.5  |              26 |            29.5626 |      150240   |         178257   |                      876.821 |             0.1278 |                0.1453 |            738.278 |               875.956 |
|                7 |        240 |     201.25 |              24 |            31.6842 |      109235   |         198258   |                      983.647 |             0.1193 |                0.1574 |            542.783 |               985.133 |
|                8 |        240 |     202.75 |              25 |            34.4583 |      191679   |         228917   |                     1129.4   |             0.1233 |                0.17   |            945.396 |              1129.06  |
|                9 |        240 |     206.75 |              42 |            40.067  |      280851   |         284298   |                     1375.7   |             0.2031 |                0.1938 |           1358.41  |              1375.08  |
|               10 |        240 |     213.5  |              62 |            54.8474 |      486882   |         441734   |                     2054.75  |             0.2904 |                0.2569 |           2280.48  |              2069.01  |

## Included Outputs

- `outputs/policy_pricing_predictions.csv`: scored policy-level test set.
- `outputs/model_metrics.csv`: validation metrics.
- `outputs/pricing_calibration_by_decile.csv`: actual vs. predicted results by pricing decile.
- `outputs/figures/`: diagnostic charts and pricing visuals.
- `reports/frequency_model_summary.txt`: Poisson GLM summary.
- `reports/severity_model_summary.txt`: Gamma GLM summary.
