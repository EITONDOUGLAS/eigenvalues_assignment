# Retail Demand Forecasting — Key Findings

- **844,338 open store-days** across **1,115 stores** (2013-01-01 → 2015-07-31).
- Total sales **€5.87bn**; average **€6,956** per open store-day.
- Forecast task: predict daily sales per store for the final 45 days (2015-06-17 → 2015-07-31).
- Best model: **Random Forest** — MAE **€711**, R² **0.882**, WAPE **10.1%**.
- Promotions lift average daily sales from **€5,930** to **€8,229**; Sundays and holidays need separate handling.
- Strongest drivers: store_mean_sales, Promo, DayOfWeek, store_mean_customers, Day, store_promo_share.
