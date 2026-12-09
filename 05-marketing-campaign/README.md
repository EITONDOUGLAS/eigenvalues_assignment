# 📣 Bank Telemarketing Campaign Analysis

Response modelling on the **UCI Bank Marketing** dataset — 45,211 phone contacts from a
Portuguese retail bank's term-deposit campaign.

- Predicts whether a client subscribes (**11.7%** positive class).
- Compares Logistic Regression, Random Forest and HistGradientBoosting (5-fold CV).
- Breaks response down by month, job, contact channel and prior-campaign outcome.
- Dashboard includes a live response calculator and a threshold-free probability gauge.

## Key results
| Model | CV ROC-AUC | Test ROC-AUC | F1 |
|---|---:|---:|---:|
| Histogram Gradient Boosting (selected) | 0.935 | 0.932 | 0.580 |
| Random Forest | 0.931 | 0.931 | 0.616 |
| Logistic Regression | 0.910 | 0.908 | 0.553 |

Response is strongly driven by **call duration, prior outcome, month and contact channel**.
Because `duration` is only known after a call, campaign targeting should use a pre-call model
that excludes it.

## Run
```bash
pip install -r requirements.txt
python pipeline.py
streamlit run app.py
```

*Dataset: Bank Marketing, UCI Machine Learning Repository.*

## Visualization notebook

[`visualizations.ipynb`](visualizations.ipynb) is an **executed** notebook containing the full
chart gallery: missing-value heatmaps, distributions, correlation heatmaps, domain-specific
heatmaps, ROC/PR curves, calibration, confusion matrices and feature importance.

```bash
jupyter notebook visualizations.ipynb
```
