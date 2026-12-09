# 🎓 Student Dropout & Academic Success

Early-warning analytics on the **UCI Predict Students' Dropout and Academic Success** dataset —
4,424 higher-education students, 36 features, 3-class outcome (**Dropout / Enrolled / Graduate**).

## What it does
- Models the 3-class outcome directly (not just binary dropout), with class-balanced models.
- Compares Logistic Regression, Random Forest and HistGradientBoosting using **macro-F1** (fair to
  the minority *Enrolled* class) under stratified 5-fold CV.
- Exports per-student predicted probabilities for the dashboard's early-warning list.
- Ranks dropout drivers (academic progress, tuition status, age, scholarship).

## Dashboard
- **Overview** — outcome mix and demographics.
- **Risk factors** — importance, dropout rate by financial/academic flags, distributions.
- **Student predictor** — enter a profile, get outcome probabilities.
- **Explorer** — highest-risk students table + search/download.

## Run
```bash
pip install -r requirements.txt
python pipeline.py
streamlit run app.py
```

*Dataset: Predict Students' Dropout and Academic Success, UCI Machine Learning Repository.*

## Visualization notebook

[`visualizations.ipynb`](visualizations.ipynb) is an **executed** notebook containing the full
chart gallery: missing-value heatmaps, distributions, correlation heatmaps, domain-specific
heatmaps, ROC/PR curves, calibration, confusion matrices and feature importance.

```bash
jupyter notebook visualizations.ipynb
```
