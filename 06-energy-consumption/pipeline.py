"""
Household electricity consumption analysis + next-day demand forecast.

Uses the UCI Individual Household Electric Power Consumption dataset
(2,075,259 minute-level readings from one French home, 2006-2010).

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
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
BASE = Path(__file__).resolve().parent; REP, MOD = BASE/"reports", BASE/"models"
REP.mkdir(exist_ok=True); MOD.mkdir(exist_ok=True)
plt.style.use("seaborn-v0_8-whitegrid")
TARGET = "kWh"


def load() -> pd.DataFrame:
    df = pd.read_csv(BASE/"data"/"household_power_consumption.txt", sep=";",
                     na_values=["?"], low_memory=False)
    dt = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S", errors="coerce")
    df = df.loc[dt.notna()].copy()
    df["dt"] = dt[dt.notna()]
    for c in df.columns:
        if c not in ("Date", "Time", "dt"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["Global_active_power"]).sort_values("dt").reset_index(drop=True)
    return df


def build():
    df = load()
    print(f"readings={len(df):,} range {df['dt'].min()} -> {df['dt'].max()}")
    hourly = (df.set_index("dt")
                .resample("h")
                .agg({"Global_active_power": "mean", "Voltage": "mean",
                      "Global_intensity": "mean", "Sub_metering_1": "sum",
                      "Sub_metering_2": "sum", "Sub_metering_3": "sum"})
                .dropna(subset=["Global_active_power"]))
    # Global_active_power is average kW over each minute, so the hourly mean kW equals kWh for that hour.
    hourly["kWh"] = hourly["Global_active_power"]
    # Sub-metering is reported in Wh per minute; hourly sums are Wh -> convert to kWh.
    for c in ["Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]:
        hourly[c] = hourly[c] / 1000.0
    hourly.to_parquet(BASE/"data"/"hourly.parquet")
    daily = hourly.resample("D").agg({"kWh": "sum", "Global_intensity": "mean", "Voltage": "mean",
                                      "Sub_metering_1": "sum", "Sub_metering_2": "sum", "Sub_metering_3": "sum"}).dropna(subset=["kWh"])
    daily["Sub_metering_total"] = daily[["Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]].sum(axis=1)
    daily["Other_kWh"] = (daily["kWh"] - daily["Sub_metering_total"]).clip(lower=0)
    print(f"hourly={len(hourly):,} daily={len(daily):,}")
    return hourly, daily


def features(daily: pd.DataFrame) -> pd.DataFrame:
    d = daily.copy()
    d["dow"] = d.index.dayofweek; d["month"] = d.index.month
    d["is_weekend"] = (d["dow"] >= 5).astype(int)
    d["dayofyear"] = d.index.dayofyear
    for lag in [1, 2, 3, 7, 14, 28]:
        d[f"lag_{lag}"] = d[TARGET].shift(lag)
    for win in [7, 14, 30]:
        d[f"roll_mean_{win}"] = d[TARGET].shift(1).rolling(win).mean()
        d[f"roll_std_{win}"] = d[TARGET].shift(1).rolling(win).std()
    return d.dropna()


def main():
    hourly, daily = build()
    feat = features(daily)
    cols = [c for c in feat.columns if c not in (TARGET, "Sub_metering_1", "Sub_metering_2", "Sub_metering_3",
                                                  "Sub_metering_total", "Other_kWh", "Global_intensity", "Voltage")]
    X, y = feat[cols], feat[TARGET]
    split = int(len(feat) * .8)
    Xtr, Xte, ytr, yte = X.iloc[:split], X.iloc[split:], y.iloc[:split], y.iloc[split:]
    print(f"model rows={len(feat):,} features={len(cols)} | test from {Xte.index.min().date()}")
    models = {
        "Linear Regression": Pipeline([("s", StandardScaler()), ("m", LinearRegression())]),
        "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=42),
        "Histogram Gradient Boosting": HistGradientBoostingRegressor(max_iter=400, learning_rate=.05, random_state=42)}
    cv = TimeSeriesSplit(5); results, fitted, preds = {}, {}, {}
    for name, est in models.items():
        if isinstance(est, Pipeline):
            sc = cross_val_score(est, Xtr, ytr, cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1)
            est.fit(Xtr, ytr)
        else:
            sc = cross_val_score(est, Xtr, ytr, cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1)
            est.fit(Xtr, ytr)
        p = est.predict(Xte)
        results[name] = {"cv_mae": float(-sc.mean()), "mae": float(mean_absolute_error(yte, p)),
                         "rmse": float(np.sqrt(mean_squared_error(yte, p))), "r2": float(r2_score(yte, p))}
        fitted[name], preds[name] = est, p
        t = results[name]; print(f"  {name:28s} CV-MAE={t['cv_mae']:.3f} test MAE={t['mae']:.3f} R2={t['r2']:.3f}")
    best = min(results, key=lambda n: results[n]["mae"]); print("Selected:", best)
    imp = permutation_importance(fitted[best], Xte, yte, scoring="neg_mean_absolute_error", n_repeats=5, n_jobs=-1, random_state=42)
    importance = pd.DataFrame({"feature": cols, "importance": imp.importances_mean}).sort_values("importance", ascending=False)
    importance.to_csv(MOD/"feature_importance.csv", index=False)
    joblib.dump({"model": fitted[best], "model_name": best, "feature_columns": cols,
                 "daily_index_start": str(daily.index.min().date())}, MOD/"energy_bundle.joblib")

    daily.to_csv(BASE/"data"/"daily.csv")
    fc = pd.DataFrame({"date": Xte.index, "actual": yte.values, "predicted": preds[best]})
    fc.to_csv(BASE/"data"/"forecast.csv", index=False)
    metrics = {"dataset": {"readings": int(len(hourly)), "days": int(len(daily)),
                           "total_kwh": float(daily[TARGET].sum()), "avg_daily_kwh": float(daily[TARGET].mean()),
                           "peak_day_kwh": float(daily[TARGET].max()), "avg_voltage": float(hourly["Voltage"].mean())},
               "models": results, "selected_model": best,
               "forecast": {"dates": [str(d.date()) for d in Xte.index], "actual": yte.round(3).tolist(),
                            "predicted": np.round(preds[best], 3).tolist()}}
    (REP/"metrics.json").write_text(json.dumps(metrics, indent=2))

    # figures
    daily[TARGET].plot(figsize=(10, 3.5), color="#264653"); plt.title("Daily electricity consumption (kWh)"); plt.ylabel("kWh")
    plt.tight_layout(); plt.savefig(REP/"fig_daily_series.png", dpi=130); plt.close()
    h = hourly.copy(); h["hour"] = h.index.hour; h["month"] = h.index.month
    prof = h.groupby("hour")["kWh"].mean().reset_index()
    plt.figure(figsize=(8, 4)); plt.plot(prof["hour"], prof["kWh"], marker="o", color="#e76f51")
    plt.title("Average consumption by hour of day"); plt.xlabel("Hour"); plt.ylabel("kWh"); plt.tight_layout()
    plt.savefig(REP/"fig_hourly_profile.png", dpi=130); plt.close()
    plt.figure(figsize=(10, 4)); plt.plot(fc["date"], fc["actual"], label="Actual", color="#264653")
    plt.plot(fc["date"], fc["predicted"], label="Forecast", color="#e76f51", alpha=.85)
    plt.title(f"Next-day forecast — {best}"); plt.ylabel("kWh"); plt.legend(); plt.tight_layout()
    plt.savefig(REP/"fig_forecast.png", dpi=130); plt.close()
    top = importance.head(10).iloc[::-1]
    plt.figure(figsize=(8, 5)); plt.barh(top["feature"], top["importance"], color="#2a9d8f"); plt.title("Forecast drivers"); plt.tight_layout()
    plt.savefig(REP/"fig_feature_importance.png", dpi=130); plt.close()
    monthly = daily[TARGET].resample("ME").mean()
    md = f"""# Household Energy Consumption — Key Findings

- **{len(hourly):,} hourly records** ({len(daily):,} days) from a single French home, 2006-2010.
- Total consumption **{daily[TARGET].sum():,.0f} kWh**, averaging **{daily[TARGET].mean():.2f} kWh/day** (peak {daily[TARGET].max():.2f} kWh).
- Best next-day forecaster: **{best}** (test MAE {results[best]['mae']:.2f} kWh, R² {results[best]['r2']:.3f}).
- Strongest signals: {', '.join(importance.head(6)['feature'])} — consumption is highly autocorrelated.
- Evening peak dominates the daily profile; monthly average ranges from **{monthly.min():.2f}** to **{monthly.max():.2f} kWh/day**.
"""
    (REP/"key_findings.md").write_text(md); print(md)


if __name__ == "__main__":
    main()
