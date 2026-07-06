# Retail Demand Forecasting

Forecasting pipeline for daily product demand with lag features, calendar effects, promotion signals, gradient boosting, and residual diagnostics. The repo is designed as a practical supply-chain analytics project rather than a notebook-only demo.

## Why This Project

Forecasting models become useful when they are measurable, explainable, and easy to rerun. This project creates a synthetic retail dataset, builds supervised time-series features, compares models, and produces visual diagnostics that a planning or operations team could review.

## Highlights

- Three years of synthetic daily demand across 50 products.
- Lag, rolling mean, day-of-week, seasonality, and promotion features.
- LightGBM, XGBoost, and ensemble forecast comparison.
- MAE, RMSE, MAPE, residual plots, feature importance, and demand heatmaps.

## Results

| Model | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| LightGBM | 2.70 | 3.42 | 4.77% |
| XGBoost | 2.71 | 3.43 | 4.77% |
| Ensemble | 2.69 | 3.41 | 4.74% |

![Demand heatmap](outputs/demand_heatmap.png)
![Feature importance](outputs/feature_importance.png)
![Residual analysis](outputs/residual_analysis.png)

## Run Locally

```bash
pip install -r requirements.txt
python generate_demand.py
python train_forecaster.py
python evaluate_forecast.py
```

## Author

Jeffrey Appiagyei  
PhD Candidate, Data Science and Informatics  
GitHub: [boakyejeff](https://github.com/boakyejeff)
