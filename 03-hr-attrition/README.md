# 👥 HR Employee Attrition

Attrition analysis and prediction on the **IBM HR Analytics** dataset (1,470 employees, 35 columns).

- Removes constant and ID columns; one-hot encodes categorical HR attributes.
- Compares Logistic Regression, Random Forest and HistGradientBoosting with 5-fold CV.
- Highlights overtime, department, role and marital-status effects.

## Run
```bash
pip install -r requirements.txt
python pipeline.py
streamlit run app.py
```

*Dataset: IBM HR Analytics Employee Attrition & Performance (public sample).*

## Visualization notebook

[`visualizations.ipynb`](visualizations.ipynb) is an **executed** notebook containing the full
chart gallery: missing-value heatmaps, distributions, correlation heatmaps, domain-specific
heatmaps, ROC/PR curves, calibration, confusion matrices and feature importance.

```bash
jupyter notebook visualizations.ipynb
```
