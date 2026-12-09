# Retail RFM Segmentation & Churn — Key Findings

- **805,549 transactions** from **5,878 customers** (2009-12-01 → 2011-12-09).
- Churn defined as **no purchase in the 90 days after 2011-09-10**: base rate **56.6%**.
- Best model: **Random Forest** (CV ROC-AUC 0.792, test ROC-AUC 0.815, F1 0.772).
- Top churn drivers: Recency, Monetary, Frequency, UniqueProducts, TenureDays.
- RFM segments (current): At Risk 880, Champions 1,182, Hibernating 2,045, Loyal 877, Potential 894.
