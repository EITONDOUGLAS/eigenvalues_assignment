# Credit-Card Fraud — Key Findings

- **284,807 transactions**, only **492 frauds (0.173%)** — a severe imbalance problem.
- Because of the imbalance, **PR-AUC** is the primary metric (accuracy is misleading).
- Best model: **Random Forest** — CV PR-AUC 0.836, test **PR-AUC 0.860**, ROC-AUC 0.956.
- Total fraudulent amount in the dataset: **$60,128**.
- Top drivers: V12, V3, V17, V16, V7, V11.
- At the 0.5 threshold the model catches 77.6% of fraud with 90.5% precision; the dashboard exposes a threshold slider to trade recall against false alarms.
