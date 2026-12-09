"""
Retail store demand forecasting (Rossmann).

Predicts daily sales per store from 1.02M store-day records (1,115 stores,
2013-01-01 to 2015-07-31) using calendar, promotion and store-level features.

Run: python pipeline.py
"""
from __future__ import annotations
import json, warnings
from pathlib import Path
import joblib, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
BASE = Path(__file__).resolve().parent; REP, MOD = BASE/"reports", BASE/"models"
REP.mkdir(exist_ok=True); MOD.mkdir(exist_ok=True)
plt.style.use("seaborn-v0_8-whitegrid")
TARGET = "Sales"


def load():
    df = pd.read_csv(BASE/"data"/"rossmann_sales.csv", low_memory=False)
    df["Date"] = pd.to_datetime(df["Date"])
    df["StateHoliday"] = df["StateHoliday"].astype(str).replace({"0.0": "0", "0": "0"})
    df["StateHolidayFlag"] = (df["StateHoliday"] != "0").astype(int)
    df = df[(df["Open"] == 1) & (df[TARGET] > 0)].copy()
    df = df.sort_values(["Date", "Store"]).reset_index(drop=True)
    return df


def add_calendar(df):
    d = df.copy()
    d["Year"] = d["Date"].dt.year
    d["Month"] = d["Date"].dt.month
    d["Day"] = d["Date"].dt.day
    d["DayOfYear"] = d["Date"].dt.dayofyear
    d["WeekOfYear"] = d["Date"].dt.isocalendar().week.astype(int)
    d["IsWeekend"] = (d["DayOfWeek"] >= 6).astype(int)
    d["IsSunday"] = (d["DayOfWeek"] == 7).astype(int)
    return d


def main():
    df = add_calendar(load())
    cutoff = df["Date"].max() - pd.Timedelta(days=45)
    train = df[df["Date"] <= cutoff].copy()
    test = df[df["Date"] > cutoff].copy()
    print(f"records={len(df):,} stores={df['Store'].nunique():,} train={len(train):,} test={len(test):,} cutoff={cutoff.date()}")

    # leakage-safe store-level encodings from the training window only
    store_stats = train.groupby("Store").agg(store_mean_sales=(TARGET, "mean"),
                                             store_mean_customers=("Customers", "mean"),
                                             store_promo_share=("Promo", "mean")).reset_index()
    stats_map = store_stats.set_index("Store").to_dict("index")
    feats = ["Store", "DayOfWeek", "Month", "Day", "DayOfYear", "WeekOfYear", "IsWeekend", "IsSunday",
             "Promo", "StateHolidayFlag", "SchoolHoliday", "store_mean_sales", "store_mean_customers", "store_promo_share"]
    for part in (train, test):
        part["store_mean_sales"] = part["Store"].map(lambda s: stats_map[s]["store_mean_sales"])
        part["store_mean_customers"] = part["Store"].map(lambda s: stats_map[s]["store_mean_customers"])
        part["store_promo_share"] = part["Store"].map(lambda s: stats_map[s]["store_promo_share"])
    Xtr, ytr = train[feats], train[TARGET]
    Xte, yte = test[feats], test[TARGET]

    models = {
        "Ridge Regression": Pipeline([("s", StandardScaler()), ("m", Ridge(alpha=1.0))]),
        "Random Forest": RandomForestRegressor(n_estimators=90, min_samples_leaf=8, max_features=.6, n_jobs=-1, random_state=42),
        "Histogram Gradient Boosting": HistGradientBoostingRegressor(max_iter=400, learning_rate=.08, early_stopping=True,
                                                                      validation_fraction=.1, random_state=42)}
    results, fitted, preds = {}, {}, {}
    for name, est in models.items():
        est.fit(Xtr, ytr); p = est.predict(Xte)
        wape = float(np.abs(yte - p).sum() / yte.sum())
        results[name] = {"mae": float(mean_absolute_error(yte, p)), "rmse": float(np.sqrt(mean_squared_error(yte, p))),
                         "r2": float(r2_score(yte, p)), "wape": wape}
        fitted[name], preds[name] = est, p
        t = results[name]; print(f"  {name:28s} MAE={t['mae']:.0f} RMSE={t['rmse']:.0f} R2={t['r2']:.3f} WAPE={t['wape']:.1%}")
    best = min(results, key=lambda n: results[n]["mae"]); print("Selected:", best)
    sample = Xte.sample(min(6000, len(Xte)), random_state=42)
    imp = permutation_importance(fitted[best], sample, yte.loc[sample.index], scoring="neg_mean_absolute_error",
                                 n_repeats=3, n_jobs=1, random_state=42)
    importance = pd.DataFrame({"feature": feats, "importance": imp.importances_mean}).sort_values("importance", ascending=False)
    importance.to_csv(MOD/"feature_importance.csv", index=False)

    # aggregate view for the dashboard
    daily = df.groupby("Date").agg(Sales=("Sales", "sum"), Customers=("Customers", "sum"),
                                   PromoShare=("Promo", "mean"), Holiday=("StateHolidayFlag", "max"),
                                   SchoolHoliday=("SchoolHoliday", "max"), StoresOpen=("Store", "size")).reset_index()
    daily.to_csv(BASE/"data"/"daily_total.csv", index=False)
    store_summary = df.groupby("Store").agg(TotalSales=("Sales", "sum"), AvgDailySales=("Sales", "mean"),
                                            AvgCustomers=("Customers", "mean"), PromoDays=("Promo", "sum"),
                                            HolidayDays=("StateHolidayFlag", "sum")).reset_index()
    store_summary.to_csv(BASE/"data"/"store_summary.csv", index=False)

    fc = test[["Date", "Store", TARGET]].copy(); fc["Predicted"] = preds[best]
    daily_fc = fc.groupby("Date").agg(Actual=("Sales", "sum"), Predicted=("Predicted", "sum")).reset_index()
    daily_fc.to_csv(BASE/"data"/"forecast.csv", index=False)
    metrics = {"dataset": {"records": int(len(df)), "stores": int(df["Store"].nunique()),
                           "start": str(df["Date"].min().date()), "end": str(df["Date"].max().date()),
                           "total_sales": float(df[TARGET].sum()), "avg_daily_store_sales": float(df[TARGET].mean()),
                           "test_start": str(test["Date"].min().date())},
               "models": results, "selected_model": best,
               "forecast": {"dates": [str(d.date()) for d in daily_fc["Date"]],
                            "actual": daily_fc["Actual"].round(0).tolist(),
                            "predicted": daily_fc["Predicted"].round(0).tolist()},
               "store_stats": {str(k): {kk: round(float(vv), 2) for kk, vv in v.items()} for k, v in stats_map.items()}}
    (REP/"metrics.json").write_text(json.dumps(metrics, indent=2))
    joblib.dump({"model": fitted[best], "model_name": best, "feature_columns": feats,
                 "store_stats": stats_map, "date_min": str(df["Date"].min().date()),
                 "date_max": str(df["Date"].max().date())}, MOD/"demand_bundle.joblib")

    # figures
    plt.figure(figsize=(10, 3.8)); plt.plot(daily["Date"], daily["Sales"] / 1e6, color="#264653")
    plt.title("Total daily sales across all stores"); plt.ylabel("Sales (€m)"); plt.tight_layout()
    plt.savefig(REP/"fig_daily_total.png", dpi=130); plt.close()
    dow = df.groupby("DayOfWeek")[TARGET].mean()
    plt.figure(figsize=(8, 4)); plt.bar(dow.index, dow.values, color="#2a9d8f")
    plt.title("Average sales by day of week"); plt.xlabel("Day (1=Mon, 7=Sun)"); plt.tight_layout()
    plt.savefig(REP/"fig_dayofweek.png", dpi=130); plt.close()
    promo = df.groupby("Promo")[TARGET].mean()
    plt.figure(figsize=(5, 4)); plt.bar(["No promo", "Promo"], promo.values, color=["#8d99ae", "#e76f51"])
    plt.title("Average sales: promo vs no promo"); plt.tight_layout(); plt.savefig(REP/"fig_promo.png", dpi=130); plt.close()
    plt.figure(figsize=(10, 4)); plt.plot(daily_fc["Date"], daily_fc["Actual"] / 1e6, label="Actual", color="#264653")
    plt.plot(daily_fc["Date"], daily_fc["Predicted"] / 1e6, label="Forecast", color="#e76f51", alpha=.85)
    plt.title(f"Hold-out forecast — {best}"); plt.ylabel("Sales (€m)"); plt.legend(); plt.tight_layout()
    plt.savefig(REP/"fig_forecast.png", dpi=130); plt.close()
    top = importance.head(10).iloc[::-1]
    plt.figure(figsize=(8, 5)); plt.barh(top["feature"], top["importance"], color="#6a4c93"); plt.title("Demand drivers"); plt.tight_layout()
    plt.savefig(REP/"fig_feature_importance.png", dpi=130); plt.close()

    md = f"""# Retail Demand Forecasting — Key Findings

- **{len(df):,} open store-days** across **{df['Store'].nunique():,} stores** ({df['Date'].min().date()} → {df['Date'].max().date()}).
- Total sales **€{df[TARGET].sum()/1e9:.2f}bn**; average **€{df[TARGET].mean():,.0f}** per open store-day.
- Forecast task: predict daily sales per store for the final 45 days ({test['Date'].min().date()} → {test['Date'].max().date()}).
- Best model: **{best}** — MAE **€{results[best]['mae']:.0f}**, R² **{results[best]['r2']:.3f}**, WAPE **{results[best]['wape']:.1%}**.
- Promotions lift average daily sales from **€{promo.loc[0]:,.0f}** to **€{promo.loc[1]:,.0f}**; Sundays and holidays need separate handling.
- Strongest drivers: {', '.join(importance.head(6)['feature'])}.
"""
    (REP/"key_findings.md").write_text(md); print(md)


if __name__ == "__main__":
    main()
