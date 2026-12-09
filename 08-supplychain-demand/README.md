# 📦 Retail Store Demand Forecasting

Daily-sales forecasting for **1,115 Rossmann stores** — 1.02M open store-days from
2013-01-01 to 2015-07-31.

## What it does
- Cleans store-day records (drops closed days and zero sales).
- Builds calendar features (day-of-week, month, week, weekend/Sunday flags) plus
  **leakage-safe store encodings** (store mean sales/customers/promo share from the training window only).
- Trains per-store-day regressors and evaluates on the final **45 days as a true future hold-out**.
- Reports **MAE, RMSE, R² and WAPE** (WAPE is robust for retail volume).

## Dashboard
- **Overview** — total sales trend, month and weekday seasonality, promo effect.
- **Store performance** — rankings, customer-vs-sales scatter, distribution.
- **Forecast** — actual vs predicted hold-out, model table, error distribution.
- **Sales simulator** — pick a store, date, promo and holiday flags to forecast daily sales.

## Run
```bash
pip install -r requirements.txt
python pipeline.py
streamlit run app.py
```

*Dataset: Rossmann Store Sales (public Kaggle competition data mirror).*

## Visualization notebook

[`visualizations.ipynb`](visualizations.ipynb) is an **executed** notebook containing the full
chart gallery: missing-value heatmaps, distributions, correlation heatmaps, domain-specific
heatmaps, ROC/PR curves, calibration, confusion matrices and feature importance.

```bash
jupyter notebook visualizations.ipynb
```
