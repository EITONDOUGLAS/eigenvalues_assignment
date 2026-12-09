# Household Energy Consumption — Key Findings

- **34,168 hourly records** (1,442 days) from a single French home, 2006-2010.
- Total consumption **37,302 kWh**, averaging **25.87 kWh/day** (peak 79.56 kWh).
- Best next-day forecaster: **Random Forest** (test MAE 4.27 kWh, R² 0.413).
- Strongest signals: lag_1, roll_mean_7, dayofyear, roll_mean_14, roll_std_30, lag_28 — consumption is highly autocorrelated.
- Evening peak dominates the daily profile; monthly average ranges from **6.64** to **43.67 kWh/day**.
