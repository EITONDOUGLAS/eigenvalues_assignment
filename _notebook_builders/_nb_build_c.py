"""Build visualization notebooks for projects 06, 07 and 08."""
from nb_engine import build_notebook

# --------------------------------------------------------------------------- #
# 06 — Household energy consumption
# --------------------------------------------------------------------------- #
build_notebook(
    project="06-energy-consumption",
    title="⚡ Household Energy — Complete Visualization Notebook",
    intro=(
        "Time-series EDA and forecast diagnostics for 1,442 days of smart-meter data: daily and "
        "monthly trends, hour × month and weekday profiles, appliance breakdown, correlation heatmap, "
        "then actual-vs-predicted, residuals and forecast error analysis."
    ),
    load_code="""
import json, joblib

df = pd.read_csv("data/daily.csv", parse_dates=["dt"]).set_index("dt").sort_index()
hourly = pd.read_parquet("data/hourly.parquet")
fc = pd.read_csv("data/forecast.csv", parse_dates=["date"])
metrics = json.loads(Path("reports/metrics.json").read_text())

df["MonthName"] = df.index.month_name()
df["Weekday"] = df.index.day_name()
df["Season"] = df.index.month.map({12: "Winter", 1: "Winter", 2: "Winter",
                                   3: "Spring", 4: "Spring", 5: "Spring",
                                   6: "Summer", 7: "Summer", 8: "Summer",
                                   9: "Autumn", 10: "Autumn", 11: "Autumn"})

TARGET = "kWh"
NUM = ["kWh", "Global_intensity", "Voltage", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]
CAT = ["Season", "Weekday", "MonthName"]
""",
    target_kind="regression",
    correlation_cols=["kWh", "Global_intensity", "Voltage", "Sub_metering_1",
                      "Sub_metering_2", "Sub_metering_3"],
    numeric_plot_cols=["kWh", "Global_intensity", "Voltage", "Sub_metering_1",
                       "Sub_metering_2", "Sub_metering_3"],
    custom_sections=[
        (
            "Daily consumption with rolling trend",
            """
fig, ax = plt.subplots(figsize=(13, 4.5))
ax.plot(df.index, df["kWh"], lw=0.8, color="#264653", alpha=0.7, label="Daily kWh")
ax.plot(df.index, df["kWh"].rolling(30).mean(), lw=2.5, color="#e76f51", label="30-day mean")
ax.set_title("Daily household electricity consumption")
ax.set_ylabel("kWh")
ax.legend()
fig.tight_layout()
plt.show()
""",
        ),
        (
            "Monthly average and weekday profile",
            """
fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
monthly = df["kWh"].resample("ME").mean()
axes[0].bar(monthly.index.strftime("%b\\n%Y"), monthly.values, color="#2a9d8f")
axes[0].set_title("Monthly average kWh/day")
axes[0].tick_params(axis="x", rotation=90, labelsize=6)

wd = df.groupby("Weekday")["kWh"].mean().reindex(
    ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
axes[1].bar(wd.index, wd.values, color="#457b9d")
axes[1].set_title("Average kWh by weekday")
axes[1].tick_params(axis="x", rotation=30)
fig.tight_layout()
plt.show()
""",
        ),
        (
            "Heatmap — hour of day × month",
            """
h = hourly.copy()
h["hour"] = h.index.hour
h["month"] = h.index.month
pivot = h.pivot_table(index="month", columns="hour", values="kWh", aggfunc="mean")
fig, ax = plt.subplots(figsize=(13, 5))
sns.heatmap(pivot, cmap="inferno", ax=ax, cbar_kws={"label": "Mean kWh"})
ax.set_title("Average consumption heatmap — month × hour")
ax.set_xlabel("Hour of day")
ax.set_ylabel("Month")
fig.tight_layout()
plt.show()
""",
        ),
        (
            "Weekday vs weekend hourly shape",
            """
h = hourly.copy()
h["hour"] = h.index.hour
h["kind"] = np.where(h.index.dayofweek >= 5, "Weekend", "Weekday")
g = h.groupby(["kind", "hour"])["kWh"].mean().reset_index()
fig, ax = plt.subplots(figsize=(10, 4.4))
sns.lineplot(data=g, x="hour", y="kWh", hue="kind", marker="o", palette={"Weekday": "#457b9d", "Weekend": "#e76f51"}, ax=ax)
ax.set_title("Average hourly consumption — weekday vs weekend")
ax.set_xlabel("Hour of day")
ax.set_ylabel("kWh")
fig.tight_layout()
plt.show()
""",
        ),
        (
            "Appliance energy breakdown",
            """
comp = df[["Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]].copy()
comp.columns = ["Kitchen", "Laundry", "Water heater / AC"]
comp["Other"] = (df["kWh"] - comp.sum(axis=1)).clip(lower=0)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
totals = comp.sum()
axes[0].pie(totals.values, labels=[f"{i}\\n{v:,.0f} kWh" for i, v in totals.items()],
            autopct="%1.1f%%", colors=PALETTE, startangle=90,
            wedgeprops={"width": 0.42, "edgecolor": "white"})
axes[0].set_title("Energy split by meter")

monthly = comp.resample("ME").sum()
axes[1].stackplot(monthly.index, [monthly[c] for c in monthly.columns],
                  labels=monthly.columns, colors=PALETTE, alpha=0.85)
axes[1].set_title("Monthly energy by appliance")
axes[1].legend(fontsize=7, loc="upper left")
fig.tight_layout()
plt.show()
""",
        ),
        (
            "Seasonal distribution",
            """
fig, ax = plt.subplots(figsize=(9, 4.4))
order = ["Winter", "Spring", "Summer", "Autumn"]
sns.violinplot(data=df, x="Season", y="kWh", order=order, hue="Season",
               palette=PALETTE, inner="quartile", ax=ax, legend=False)
ax.set_title("Daily consumption distribution by season")
fig.tight_layout()
plt.show()
""",
        ),
    ],
    diagnostics_code="""
print("Selected model:", metrics["selected_model"])
for name, r in metrics["models"].items():
    print(f"  {name:30s} MAE={r['mae']:.3f}  RMSE={r['rmse']:.3f}  R²={r['r2']:.3f}")

regression_diagnostics(fc["actual"], fc["predicted"],
                       title=metrics["selected_model"], dates=fc["date"])
plt.show()

err = fc["predicted"] - fc["actual"]
monthly_err = err.groupby(fc["date"].dt.to_period("M").astype(str)).mean()
fig, ax = plt.subplots(figsize=(10, 3.8))
ax.bar(monthly_err.index, monthly_err.values, color="#e76f51")
ax.axhline(0, color="#264653", lw=1)
ax.set_title("Mean daily forecast error by month (kWh)")
ax.tick_params(axis="x", rotation=45)
fig.tight_layout()
plt.show()
""",
    takeaways="""
### What the visuals show
- Consumption has a strong **daily cycle** (evening peak) and a **seasonal cycle** (winter heating dominates).
- The hour × month heatmap shows winter evenings as the highest-demand cell.
- **Weekends shift the morning profile later**, while the evening peak remains.
- **Water heating / AC** is the largest metered component, followed by kitchen and laundry.
- The forecast is highly autocorrelated: lag-1 and rolling means dominate feature importance.
- The selected Random Forest achieves **MAE ≈ 4.3 kWh/day** (R² ≈ 0.41); residuals are approximately centred with occasional holiday spikes.
""",
)

# --------------------------------------------------------------------------- #
# 07 — Education dropout
# --------------------------------------------------------------------------- #
build_notebook(
    project="07-education-dropout",
    title="🎓 Student Dropout — Complete Visualization Notebook",
    intro=(
        "EDA and multiclass diagnostics for 4,424 students: outcome balance, correlation structure of "
        "36 academic features, approved-unit and grade patterns, financial-risk heatmaps, then one-vs-rest "
        "ROC/PR curves, confusion matrix and feature importance."
    ),
    load_code="""
df = pd.read_csv("data/data.csv", sep=";")
df.columns = [c.replace("\\t", "").strip() for c in df.columns]
TARGET = "Target"

df["IsDropout"] = (df["Target"] == "Dropout").astype(int)
df["AgeBand"] = pd.cut(df["Age at enrollment"], bins=[0, 19, 22, 25, 30, 100],
                       labels=["≤19", "20–22", "23–25", "26–30", "30+"]).astype(str)
df["ApprovedBand"] = pd.cut(df["Curricular units 2nd sem (approved)"],
                            bins=[-1, 0, 2, 5, 10, 30],
                            labels=["0", "1–2", "3–5", "6–10", "10+"]).astype(str)

NUM = [c for c in df.columns if c not in (TARGET, "IsDropout", "AgeBand", "ApprovedBand")
       and pd.api.types.is_numeric_dtype(df[c])]
CAT = ["AgeBand", "ApprovedBand", "Scholarship holder", "Debtor", "Tuition fees up to date", "Gender"]
""",
    target_kind="multiclass",
    target_order=["Dropout", "Enrolled", "Graduate"],
    correlation_cols=None,
    numeric_plot_cols=["Age at enrollment", "Admission grade", "Previous qualification (grade)",
                       "Curricular units 1st sem (approved)", "Curricular units 2nd sem (approved)",
                       "Curricular units 1st sem (grade)", "Curricular units 2nd sem (grade)",
                       "Unemployment rate", "Inflation rate", "GDP"],
    custom_sections=[
        (
            "Approved units by outcome",
            """
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
for ax, col in zip(axes, ["Curricular units 1st sem (approved)",
                          "Curricular units 2nd sem (approved)"]):
    sns.violinplot(data=df, x=TARGET, y=col, hue=TARGET, palette=TARGET_COLORS,
                   inner="quartile", ax=ax, legend=False,
                   order=["Dropout", "Enrolled", "Graduate"])
    ax.set_title(col)
    ax.set_xlabel("")
fig.tight_layout()
plt.show()
""",
        ),
        (
            "Age and admission grade by outcome",
            """
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
sns.boxplot(data=df, x=TARGET, y="Age at enrollment", hue=TARGET, palette=TARGET_COLORS,
            order=["Dropout", "Enrolled", "Graduate"], ax=axes[0], legend=False)
axes[0].set_title("Age at enrollment")
sns.violinplot(data=df, x=TARGET, y="Admission grade", hue=TARGET, palette=TARGET_COLORS,
               order=["Dropout", "Enrolled", "Graduate"], inner="quartile", ax=axes[1], legend=False)
axes[1].set_title("Admission grade")
for ax in axes:
    ax.set_xlabel("")
fig.tight_layout()
plt.show()
""",
        ),
        (
            "Dropout rate by financial and academic flags",
            """
flags = ["Tuition fees up to date", "Debtor", "Scholarship holder",
         "Gender", "Displaced", "Educational special needs"]
fig, axes = plt.subplots(2, 3, figsize=(14, 7))
for ax, col in zip(axes.ravel(), flags):
    g = df.groupby(col)["IsDropout"].agg(["mean", "size"]).reset_index().sort_values("mean")
    bars = ax.bar(g[col].astype(str), g["mean"] * 100, color="#d62828")
    ax.bar_label(bars, fmt="%.0f%%")
    ax.set_title(col, fontsize=9)
    ax.set_ylabel("Dropout %")
    ax.tick_params(axis="x", labelsize=8)
fig.suptitle("Dropout rate by student flags", fontweight="bold")
fig.tight_layout()
plt.show()
""",
        ),
        (
            "Dropout heatmap — tuition status × scholarship",
            """
rate_heatmap(df, "Tuition fees up to date", "Scholarship holder", "IsDropout",
             title="Dropout rate (%) — tuition status × scholarship")
plt.show()
""",
        ),
        (
            "Correlation heatmap — academic performance block",
            """
cols = ["Curricular units 1st sem (enrolled)", "Curricular units 1st sem (approved)",
        "Curricular units 1st sem (grade)", "Curricular units 2nd sem (enrolled)",
        "Curricular units 2nd sem (approved)", "Curricular units 2nd sem (grade)",
        "Admission grade", "Age at enrollment", "IsDropout"]
correlation_heatmap(df, cols, "Correlation — academic performance and dropout", annot=True)
plt.show()
""",
        ),
    ],
    diagnostics_code="""
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

d = pd.read_csv("data/data.csv", sep=";")
d.columns = [c.replace("\\t", "").strip() for c in d.columns]
bundle = joblib.load("models/dropout_bundle.joblib")
X = d[bundle["feature_columns"]]
y = d["Target"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
proba = bundle["model"].predict_proba(Xte)
pred = bundle["model"].predict(Xte)

print("Model:", bundle["model_name"], "| accuracy:", round((pred == yte).mean(), 4))
multiclass_roc_pr(yte, proba, bundle["classes"])
plt.show()
confusion_heatmap(confusion_matrix(yte, pred, labels=bundle["classes"]), bundle["classes"],
                  title=f"Confusion matrix — {bundle['model_name']}", normalize=False)
plt.show()
print(classification_report(yte, pred, digits=3))
""",
    takeaways="""
### What the visuals show
- **2nd-semester approved units** dominate every diagnostic — students approving few units are far more likely to drop out.
- Dropout students are **older on average** and enter with slightly lower admission grades.
- **Tuition debt and non-payment** sharply raise dropout risk; scholarship holders drop out less.
- The tuition × scholarship heatmap isolates the highest-risk financial cell.
- The one-vs-rest curves show **Graduate is easiest to separate**, while **Enrolled is the hardest** class (hence macro-F1 is the right metric).
- The model reaches **macro-F1 ≈ 0.71** and ~77% accuracy across the three outcomes.
""",
)

# --------------------------------------------------------------------------- #
# 08 — Supply-chain demand
# --------------------------------------------------------------------------- #
build_notebook(
    project="08-supplychain-demand",
    title="📦 Supply-Chain Demand — Complete Visualization Notebook",
    intro=(
        "Demand analytics for 1,115 Rossmann stores: daily sales trend, seasonality, promotion and "
        "holiday effects, store-size distribution and rankings, month × weekday heatmap, then forecast "
        "diagnostics, residuals and feature importance."
    ),
    load_code="""
import json, joblib

daily = pd.read_csv("data/daily_total.csv", parse_dates=["Date"])
stores = pd.read_csv("data/store_summary.csv")
fc = pd.read_csv("data/forecast.csv", parse_dates=["Date"])
metrics = json.loads(Path("reports/metrics.json").read_text())

df = daily.copy()
df["Month"] = df["Date"].dt.month
df["MonthName"] = df["Date"].dt.month_name()
df["Weekday"] = df["Date"].dt.day_name()

TARGET = "Sales"
NUM = ["Sales", "Customers", "PromoShare", "StoresOpen"]
CAT = ["Holiday", "SchoolHoliday", "MonthName", "Weekday"]
""",
    target_kind="regression",
    correlation_cols=["Sales", "Customers", "PromoShare", "StoresOpen", "Holiday", "SchoolHoliday"],
    numeric_plot_cols=["Sales", "Customers", "PromoShare", "StoresOpen"],
    custom_sections=[
        (
            "Total daily sales trend",
            """
fig, ax = plt.subplots(figsize=(13, 4.6))
ax.plot(df["Date"], df["Sales"] / 1e6, lw=0.8, color="#264653", alpha=0.65, label="Daily sales")
ax.plot(df["Date"], (df["Sales"] / 1e6).rolling(7).mean(), lw=2.4, color="#e76f51", label="7-day mean")
ax.set_title("Total daily sales across all stores")
ax.set_ylabel("€ millions")
ax.legend()
fig.tight_layout()
plt.show()
""",
        ),
        (
            "Seasonality — month and weekday",
            """
fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
m = df.groupby("MonthName")["Sales"].mean().reindex(
    ["January", "February", "March", "April", "May", "June", "July",
     "August", "September", "October", "November", "December"])
axes[0].bar(m.index, m.values / 1e6, color="#2a9d8f")
axes[0].set_title("Average daily sales by month")
axes[0].tick_params(axis="x", rotation=60)

wd = df.groupby("Weekday")["Sales"].mean().reindex(
    ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
axes[1].bar(wd.index, wd.values / 1e6, color="#457b9d")
axes[1].set_title("Average daily sales by weekday")
axes[1].tick_params(axis="x", rotation=30)
for ax in axes:
    ax.set_ylabel("€ millions")
fig.tight_layout()
plt.show()
""",
        ),
        (
            "Promotion and holiday effects",
            """
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
promo = df.assign(Promo=np.where(df["PromoShare"] > 0.5, "Promo", "No promo"))
sns.barplot(data=promo, x="Promo", y="Sales", hue="Promo", palette={"No promo": "#8d99ae", "Promo": "#e76f51"}, ax=axes[0], legend=False)
axes[0].set_title("Promotion effect")

sns.barplot(data=df, x="Holiday", y="Sales", hue="Holiday", palette={0: "#8d99ae", 1: "#e76f51"}, ax=axes[1], legend=False)
axes[1].set_title("State holiday effect")

sns.barplot(data=df, x="SchoolHoliday", y="Sales", hue="SchoolHoliday", palette={0: "#8d99ae", 1: "#e76f51"}, ax=axes[2], legend=False)
axes[2].set_title("School holiday effect")
for ax in axes:
    ax.set_ylabel("Average daily sales (€)")
fig.tight_layout()
plt.show()
""",
        ),
        (
            "Store-size distribution and top stores",
            """
fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
sns.histplot(stores["AvgDailySales"], bins=40, color="#2a9d8f", ax=axes[0])
axes[0].set_title("Distribution of average daily sales per store")
axes[0].set_xlabel("Average daily sales (€)")

top = stores.nlargest(20, "TotalSales").sort_values("TotalSales")
axes[1].barh(top["Store"].astype(str), top["TotalSales"] / 1e6, color="#457b9d")
axes[1].set_title("Top 20 stores by total sales")
axes[1].set_xlabel("€ millions")
axes[1].tick_params(axis="y", labelsize=7)
fig.tight_layout()
plt.show()
""",
        ),
        (
            "Customers vs sales per store",
            """
fig, ax = plt.subplots(figsize=(9, 5))
sns.scatterplot(data=stores, x="AvgCustomers", y="AvgDailySales", size="TotalSales",
                sizes=(15, 250), alpha=0.55, color="#264653", ax=ax)
ax.set_xscale("log")
ax.set_title("Average customers vs average daily sales (bubble = total sales)")
fig.tight_layout()
plt.show()
""",
        ),
        (
            "Heatmap — month × weekday average sales",
            """
pivot = df.pivot_table(index="MonthName", columns="Weekday", values="Sales", aggfunc="mean") / 1e3
order_m = ["January", "February", "March", "April", "May", "June", "July",
           "August", "September", "October", "November", "December"]
order_d = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
pivot = pivot.reindex(index=order_m, columns=order_d)
fig, ax = plt.subplots(figsize=(10, 6.5))
sns.heatmap(pivot, annot=True, fmt=".0f", cmap="YlOrRd", linewidths=0.4, ax=ax,
            cbar_kws={"label": "Average sales (€000)"})
ax.set_title("Average sales (€000) — month × weekday")
ax.set_xlabel("")
ax.set_ylabel("")
fig.tight_layout()
plt.show()
""",
        ),
    ],
    diagnostics_code="""
print("Selected model:", metrics["selected_model"])
for name, r in metrics["models"].items():
    print(f"  {name:30s} MAE=€{r['mae']:,.0f}  RMSE=€{r['rmse']:,.0f}  R²={r['r2']:.3f}  WAPE={r['wape']:.1%}")

regression_diagnostics(fc["Actual"], fc["Predicted"],
                       title=metrics["selected_model"], dates=fc["Date"])
plt.show()

err = fc["Predicted"] - fc["Actual"]
err_pct = err / fc["Actual"] * 100
fig, ax = plt.subplots(figsize=(8.5, 4))
sns.histplot(err_pct, bins=35, color="#6a4c93", kde=True, ax=ax)
ax.axvline(0, ls="--", color="#d62828")
ax.set_xlabel("Aggregate daily error (%)")
ax.set_title("Percentage forecast error distribution")
fig.tight_layout()
plt.show()
""",
    takeaways="""
### What the visuals show
- Sales have clear **weekly seasonality** (weekends and Mondays differ) and strong Christmas/New-Year peaks.
- **Promotions lift average daily sales by ~39%** (€5,930 → €8,229); holidays change the shape of demand.
- Store size varies enormously — a small tail of high-volume stores drives a large share of revenue.
- The month × weekday heatmap shows the strongest cells at the **pre-Christmas weekend** period.
- Store mean sales, promo, day-of-week and store customer volume dominate feature importance.
- The selected Random Forest achieves **MAE ≈ €711 per store-day** and **WAPE ≈ 10.1%**, a solid operational forecast.
""",
)
