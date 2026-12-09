# 📱 Telecom Customer Churn

Churn prediction on the **IBM Telco Customer Churn** dataset (7,043 customers, 21 features).

- Binary churn target (26.5% churn), leakage-safe preprocessing pipeline.
- Compares Logistic Regression, Random Forest and HistGradientBoosting with 5-fold CV.
- Best model exported as a joblib bundle and used in a live risk calculator.

## Run
```bash
pip install -r requirements.txt
python pipeline.py
streamlit run app.py
```

## Outputs
`models/churn_bundle.joblib`, `reports/metrics.json`, `reports/key_findings.md`, figures.

*Dataset: IBM Telco Customer Churn (public sample).*

## Visualization notebook

[`visualizations.ipynb`](visualizations.ipynb) is an **executed** notebook containing the full
chart gallery: missing-value heatmaps, distributions, correlation heatmaps, domain-specific
heatmaps, ROC/PR curves, calibration, confusion matrices and feature importance.

```bash
jupyter notebook visualizations.ipynb
```
