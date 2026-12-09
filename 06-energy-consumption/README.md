# ⚡ Household Energy Consumption & Forecast

Analysis of **2 million minute-level smart-meter readings** from a French household
(Dec 2006 – Nov 2010, UCI Individual Household Electric Power Consumption).

## What it does
- Cleans the raw text file (handles `?` missing values and bad timestamps).
- Resamples to **hourly** and **daily** energy (kWh) and persists Parquet.
- Engineers calendar + lag + rolling-window features for **next-day demand forecasting**.
- Compares Linear Regression, Random Forest and HistGradientBoosting with time-series CV
  (models are always evaluated on the *future* hold-out, never shuffled).

## Dashboard
- **Trends** — daily/monthly series and weekday effects.
- **Daily profile** — hour × month heatmap, weekday vs weekend shape.
- **Forecast** — actual vs predicted hold-out, errors, model comparison.
- **Breakdown** — kitchen / laundry / water-heating energy split.

## Run
```bash
pip install -r requirements.txt
python pipeline.py
streamlit run app.py
```

*Dataset: Individual Household Electric Power Consumption, UCI Machine Learning Repository.*

## Visualization notebook

[`visualizations.ipynb`](visualizations.ipynb) is an **executed** notebook containing the full
chart gallery: missing-value heatmaps, distributions, correlation heatmaps, domain-specific
heatmaps, ROC/PR curves, calibration, confusion matrices and feature importance.

```bash
jupyter notebook visualizations.ipynb
```
