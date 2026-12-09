# 🛍️ Retail RFM Segmentation & Churn

Customer-value segmentation and churn prediction on **805,549 real retail transactions**
(Online Retail II, UCI) from **5,878 customers** across 2009–2011.

## What it does
- Cleans transactions (drops cancellations and missing customer IDs).
- Builds **RFM** features (recency, frequency, monetary) plus tenure, basket and product breadth.
- Defines churn **leakage-safe**: features are measured before a cutoff; churn = no purchase in
  the following 90 days (base rate **56.6%**).
- Compares three classifiers with 5-fold CV; the best (Random Forest) reaches **0.82 test ROC-AUC**.
- Segments current customers into Champions, Loyal, Potential, At Risk and Hibernating.

## Key results
| Model | CV ROC-AUC | Test ROC-AUC | F1 |
|---|---:|---:|---:|
| Random Forest (selected) | 0.792 | 0.815 | 0.772 |
| Logistic Regression | 0.790 | 0.802 | 0.757 |
| Histogram Gradient Boosting | 0.768 | 0.794 | 0.767 |

Top churn drivers: **recency, monetary value, frequency, product breadth, tenure**.

## Run
```bash
pip install -r requirements.txt
python pipeline.py      # cleans data, trains model, writes reports + segments
streamlit run app.py    # dashboard
```

## Files
```
data/online_retail_II.xlsx        raw transactions
pipeline.py                       cleaning + RFM + churn model
app.py                            4-tab dashboard
data/customer_segments.csv        scored customers (generated)
models/churn_bundle.joblib        trained pipeline (generated)
reports/                          metrics, findings, figures
```

*Dataset: Online Retail II, UCI Machine Learning Repository.*

## Visualization notebook

[`visualizations.ipynb`](visualizations.ipynb) is an **executed** notebook containing the full
chart gallery: missing-value heatmaps, distributions, correlation heatmaps, domain-specific
heatmaps, ROC/PR curves, calibration, confusion matrices and feature importance.

```bash
jupyter notebook visualizations.ipynb
```
