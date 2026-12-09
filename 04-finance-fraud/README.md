# 💳 Credit-Card Fraud Detection

Fraud detection on the **ULB Credit Card Fraud** dataset: 284,807 transactions, 492 frauds (0.17%).

- Severe class imbalance handled with class weights.
- **PR-AUC** is the primary metric (accuracy is meaningless here).
- Compares Logistic Regression, Random Forest and HistGradientBoosting.
- Dashboard includes an interactive **threshold simulator** to trade recall against false alarms.

## Run
```bash
pip install -r requirements.txt
python pipeline.py
streamlit run app.py
```

*Dataset: Credit Card Fraud Detection, Université Libre de Bruxelles (public).*

## Visualization notebook

[`visualizations.ipynb`](visualizations.ipynb) is an **executed** notebook containing the full
chart gallery: missing-value heatmaps, distributions, correlation heatmaps, domain-specific
heatmaps, ROC/PR curves, calibration, confusion matrices and feature importance.

```bash
jupyter notebook visualizations.ipynb
```
