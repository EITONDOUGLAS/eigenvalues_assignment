"""Build visualization notebooks for projects 00, 01 and 02."""
from nb_engine import build_notebook

# --------------------------------------------------------------------------- #
# 00 — Health: cardiovascular risk
# --------------------------------------------------------------------------- #
build_notebook(
    project="00-health-cardiovascular",
    title="❤️ Cardiovascular Risk — Complete Visualization Notebook",
    intro=(
        "Exploratory and model-diagnostic gallery for the Heart Failure Prediction dataset "
        "(918 patients). Covers missingness, distributions, correlation and clinical risk "
        "heatmaps, then ROC/PR curves, calibration, confusion matrix and feature importance."
    ),
    load_code="""
df = pd.read_csv("data/heart.csv")
# 0 is a missing-value code for these two clinical measurements.
for c in ["Cholesterol", "RestingBP"]:
    df[c] = df[c].replace(0, np.nan)

TARGET = "HeartDisease"
NUM = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]
CAT = ["Sex", "ChestPainType", "FastingBS", "RestingECG", "ExerciseAngina", "ST_Slope"]
CORR = NUM + ["FastingBS", TARGET]
""",
    target_kind="binary",
    target_order=[0, 1],
    correlation_cols=["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak", "FastingBS", "HeartDisease"],
    custom_sections=[
        (
            "Clinical risk heatmap — age band × chest-pain type",
            """
d = df.copy()
d["AgeBand"] = pd.cut(d["Age"], bins=[0, 40, 50, 60, 70, 120],
                      labels=["<40", "40–49", "50–59", "60–69", "70+"])
rate_heatmap(d, "AgeBand", "ChestPainType", TARGET,
             title="Heart-disease rate (%) — age band × chest-pain type")
plt.show()
""",
        ),
        (
            "Age vs maximum heart rate",
            """
fig, ax = plt.subplots(figsize=(8.5, 5))
sns.scatterplot(data=df, x="Age", y="MaxHR", hue=TARGET,
                palette={0: NEG, 1: POS}, alpha=0.75, s=35, ax=ax)
ax.set_title("Age vs maximum heart rate, coloured by heart disease")
ax.legend(title="Heart disease", labels=["No", "Yes"])
fig.tight_layout()
plt.show()
""",
        ),
        (
            "Cholesterol and blood pressure by outcome",
            """
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
sns.violinplot(data=df, x=TARGET, y="Cholesterol", hue=TARGET, palette={0: NEG, 1: POS},
               split=False, inner="quartile", ax=axes[0], legend=False)
sns.violinplot(data=df, x=TARGET, y="RestingBP", hue=TARGET, palette={0: NEG, 1: POS},
               split=False, inner="quartile", ax=axes[1], legend=False)
for ax, t in zip(axes, ["Cholesterol", "Resting blood pressure"]):
    ax.set_title(t)
    ax.set_xlabel("Heart disease (0 = no, 1 = yes)")
fig.tight_layout()
plt.show()
""",
        ),
        (
            "Pairplot of key clinical measurements",
            """
cols = ["Age", "MaxHR", "Oldpeak", "Cholesterol", "RestingBP", TARGET]
g = sns.pairplot(df[cols].dropna(), hue=TARGET, palette={0: NEG, 1: POS},
                 corner=True, diag_kind="kde", plot_kws={"s": 18, "alpha": 0.6})
g.fig.suptitle("Pairwise relationships — key clinical variables", y=1.02)
plt.show()
""",
        ),
    ],
    diagnostics_code="""
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

bundle = joblib.load("models/model_bundle.joblib")
d = pd.read_csv("data/heart.csv")
for c in bundle.get("zero_as_missing", []):
    d[c] = d[c].replace(0, np.nan)

X = d[bundle["feature_columns"]]
y = d[bundle["target"]].astype(int)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
proba = bundle["model"].predict_proba(Xte)[:, 1]
pred = (proba >= bundle.get("threshold", 0.5)).astype(int)

print("Model:", bundle["model_name"], "| ROC-AUC:", round(roc_auc_score(yte, proba), 4))
roc_pr_curves(yte, proba, bundle["model_name"])
plt.show()
calibration_plot(yte, proba, bundle["model_name"])
plt.show()
confusion_heatmap(confusion_matrix(yte, pred), ["No disease", "Disease"],
                  title=f"Confusion matrix — {bundle['model_name']}")
plt.show()
print(classification_report(yte, pred, target_names=["No disease", "Disease"], digits=3))
""",
    takeaways="""
### What the visuals show
- **Class balance is mild** (55% disease), so accuracy is usable but ROC/PR still tell the fuller story.
- **ST slope, chest-pain type and exercise angina** separate the classes most sharply.
- **Age and max heart rate** interact: older patients achieve lower peak heart rates, and disease concentrates there.
- **Cholesterol has 172 missing codes** (0 → NaN); the model imputes them rather than treating zero as real.
- The selected **Random Forest** reaches **ROC-AUC ≈ 0.93** with high recall, which is the priority for screening.
""",
)

# --------------------------------------------------------------------------- #
# 01 — Retail RFM & churn
# --------------------------------------------------------------------------- #
build_notebook(
    project="01-retail-rfm-churn",
    title="🛍️ Retail RFM & Churn — Complete Visualization Notebook",
    intro=(
        "Visual tour of 805k Online Retail II transactions aggregated to 5,878 customers: "
        "revenue trends, RFM segmentation, customer-value scatters, country/segment heatmaps, "
        "then churn ROC/PR curves and model diagnostics."
    ),
    load_code="""
seg = pd.read_csv("data/customer_segments.csv")
monthly = pd.read_csv("data/monthly_revenue.csv")
df = seg.copy()

NUM = ["Recency", "Frequency", "Monetary", "TenureDays", "AvgOrderValue", "UniqueProducts"]
CAT = ["Country", "Segment"]
TARGET = None
""",
    target_kind="none",
    custom_sections=[
        (
            "Revenue over time",
            """
m = monthly.copy()
m["Month"] = pd.to_datetime(m["Month"])
m = m.sort_values("Month")
m["Rolling 3m"] = m["Revenue"].rolling(3, min_periods=1).mean()

fig, ax = plt.subplots(figsize=(12, 4.4))
ax.plot(m["Month"], m["Revenue"] / 1e6, marker="o", ms=3, color="#264653", label="Monthly revenue")
ax.plot(m["Month"], m["Rolling 3m"] / 1e6, lw=2.5, color="#e76f51", label="3-month rolling mean")
ax.set_title("Monthly revenue (£ millions)")
ax.set_ylabel("£m")
ax.legend()
fig.tight_layout()
plt.show()
""",
        ),
        (
            "RFM segment size and revenue",
            """
g = (df.groupby("Segment")
       .agg(Customers=("CustomerID", "size"), Revenue=("Monetary", "sum"), AvgValue=("Monetary", "mean"))
       .sort_values("Revenue", ascending=False))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
axes[0].pie(g["Customers"], labels=[f"{i}\\n{v:,}" for i, v in g["Customers"].items()],
            autopct="%1.0f%%", colors=PALETTE, startangle=90,
            wedgeprops={"width": 0.42, "edgecolor": "white"})
axes[0].set_title("Customers by segment")
bars = axes[1].barh(g.index, g["Revenue"] / 1e6, color=PALETTE)
axes[1].bar_label(bars, fmt="£%.1fm")
axes[1].set_title("Revenue by segment")
axes[1].set_xlabel("£ millions")
fig.tight_layout()
plt.show()
display(g)
""",
        ),
        (
            "Customer value map — frequency vs monetary",
            """
sample = df.sample(min(5000, len(df)), random_state=1)
fig, ax = plt.subplots(figsize=(9, 5.5))
sns.scatterplot(data=sample, x="Frequency", y="Monetary", hue="Segment",
                size="AvgOrderValue", sizes=(12, 260), alpha=0.55, ax=ax, palette=PALETTE)
ax.set_yscale("log")
ax.set_title("Frequency vs monetary value (log scale), bubble = average order value")
fig.tight_layout()
plt.show()
""",
        ),
        (
            "Revenue heatmap — segment × country",
            """
top_countries = df["Country"].value_counts().head(8).index
sub = df[df["Country"].isin(top_countries)]
pivot = sub.pivot_table(index="Segment", columns="Country", values="Monetary", aggfunc="sum") / 1e3

fig, ax = plt.subplots(figsize=(12, 4.8))
sns.heatmap(pivot, annot=True, fmt=".0f", cmap="YlGnBu", linewidths=0.5, ax=ax,
            cbar_kws={"label": "Revenue (£000)"})
ax.set_title("Revenue (£000) — RFM segment × country")
fig.tight_layout()
plt.show()
""",
        ),
        (
            "Recency and monetary spread by segment",
            """
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
sns.boxplot(data=df, x="Segment", y="Recency", hue="Segment", palette=PALETTE,
            ax=axes[0], legend=False)
axes[0].set_title("Recency (days) by segment")
sns.boxplot(data=df, x="Segment", y="Frequency", hue="Segment", palette=PALETTE,
            ax=axes[1], legend=False)
axes[1].set_yscale("log")
axes[1].set_title("Frequency (orders, log scale) by segment")
for ax in axes:
    ax.tick_params(axis="x", rotation=15)
fig.tight_layout()
plt.show()
""",
        ),
    ],
    diagnostics_code="""
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from pipeline import load_transactions, customer_features
# pipeline.py sets the Agg backend on import; restore inline rendering for this notebook.
plt.switch_backend("module://matplotlib_inline.backend_inline")

tx = load_transactions()
max_date = tx["InvoiceDate"].max()
cutoff = max_date - pd.Timedelta(days=90)
pre = tx[tx["InvoiceDate"] <= cutoff]
post_ids = set(tx.loc[tx["InvoiceDate"] > cutoff, "CustomerID"])
feat = customer_features(pre, cutoff)
feat["Churn"] = (~feat["CustomerID"].isin(post_ids)).astype(int)

bundle = joblib.load("models/churn_bundle.joblib")
X = feat[bundle["feature_columns"]]
y = feat["Churn"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
proba = bundle["model"].predict_proba(Xte)[:, 1]
pred = (proba >= 0.5).astype(int)

print("Model:", bundle["model_name"], "| ROC-AUC:", round(roc_auc_score(yte, proba), 4),
      "| churn rate:", f"{yte.mean():.1%}")
roc_pr_curves(yte, proba, bundle["model_name"])
plt.show()
calibration_plot(yte, proba, bundle["model_name"])
plt.show()
confusion_heatmap(confusion_matrix(yte, pred), ["Retained", "Churned"],
                  title="Confusion matrix — 90-day churn")
plt.show()
threshold_curve(yte, proba)
plt.show()
print(classification_report(yte, pred, target_names=["Retained", "Churned"], digits=3))
""",
    takeaways="""
### What the visuals show
- Revenue is strongly seasonal, with a clear run-up into the Christmas period each year.
- **Champions and Loyal customers generate a disproportionate share of revenue**, while Hibernating customers dominate the head-count.
- The frequency–monetary map shows the classic long tail: a small group of high-frequency, high-value buyers.
- **Recency is the dominant churn driver** — the 90-day churn label is essentially a recency outcome, with monetary value and frequency adding signal.
- The churn model reaches **ROC-AUC ≈ 0.82**; the threshold curve shows the recall/precision trade-off used for retention targeting.
""",
)

# --------------------------------------------------------------------------- #
# 02 — Telecom churn
# --------------------------------------------------------------------------- #
build_notebook(
    project="02-telecom-churn",
    title="📱 Telecom Churn — Complete Visualization Notebook",
    intro=(
        "Full EDA and model-diagnostics gallery for 7,043 telecom customers: churn balance, "
        "service and contract breakdowns, contract × internet heatmap, tenure/charge distributions, "
        "ROC/PR curves, calibration and feature importance."
    ),
    load_code="""
df = pd.read_csv("data/telco_churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["Churn"] = (df["Churn"] == "Yes").astype(int)
df = df.drop(columns=["customerID"])

TARGET = "Churn"
NUM = ["tenure", "MonthlyCharges", "TotalCharges"]
CAT = ["gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines",
       "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
       "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod"]
""",
    target_kind="binary",
    target_order=[0, 1],
    correlation_cols=["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen", "Churn"],
    custom_sections=[
        (
            "Churn heatmap — contract × internet service",
            """
rate_heatmap(df, "Contract", "InternetService", TARGET,
             title="Churn rate (%) — contract × internet service")
plt.show()
""",
        ),
        (
            "Tenure and monthly charges by churn",
            """
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
sns.histplot(data=df, x="tenure", hue="Churn", bins=30, kde=True,
             palette={0: NEG, 1: POS}, alpha=0.5, ax=axes[0])
axes[0].set_title("Tenure distribution by churn")
sns.violinplot(data=df, x="Churn", y="MonthlyCharges", hue="Churn",
               palette={0: NEG, 1: POS}, inner="quartile", ax=axes[1], legend=False)
axes[1].set_title("Monthly charges by churn")
axes[1].set_xlabel("Churn (0 = retained, 1 = churned)")
fig.tight_layout()
plt.show()
""",
        ),
        (
            "Churn by number of add-on services",
            """
services = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
            "StreamingTV", "StreamingMovies"]
d = df.copy()
d["AddOns"] = (d[services] == "Yes").sum(axis=1)
g = d.groupby("AddOns")[TARGET].agg(["mean", "size"]).reset_index()

fig, ax = plt.subplots(figsize=(8, 4.2))
bars = ax.bar(g["AddOns"], g["mean"] * 100, color="#e76f51")
ax.bar_label(bars, fmt="%.0f%%")
ax.set_xlabel("Number of add-on services subscribed")
ax.set_ylabel("Churn rate (%)")
ax.set_title("Churn falls as customers subscribe to more services")
fig.tight_layout()
plt.show()
display(g)
""",
        ),
        (
            "Payment method and paperless billing",
            """
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
for ax, col in zip(axes, ["PaymentMethod", "PaperlessBilling"]):
    g = df.groupby(col)[TARGET].agg(["mean", "size"]).reset_index().sort_values("mean")
    bars = ax.barh(g[col], g["mean"] * 100, color="#d62828")
    ax.bar_label(bars, fmt="%.0f%%")
    ax.set_title(f"Churn rate by {col}")
    ax.set_xlabel("% churned")
fig.tight_layout()
plt.show()
""",
        ),
    ],
    diagnostics_code="""
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

d = pd.read_csv("data/telco_churn.csv")
d["TotalCharges"] = pd.to_numeric(d["TotalCharges"], errors="coerce")
d = d.drop(columns=["customerID"])
y = (d["Churn"] == "Yes").astype(int)
X = d.drop(columns=["Churn"])
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

bundle = joblib.load("models/churn_bundle.joblib")
proba = bundle["model"].predict_proba(Xte)[:, 1]
pred = (proba >= 0.5).astype(int)

print("Model:", bundle["model_name"], "| ROC-AUC:", round(roc_auc_score(yte, proba), 4))
roc_pr_curves(yte, proba, bundle["model_name"])
plt.show()
calibration_plot(yte, proba, bundle["model_name"])
plt.show()
confusion_heatmap(confusion_matrix(yte, pred), ["Retained", "Churned"],
                  title=f"Confusion matrix — {bundle['model_name']}")
plt.show()
threshold_curve(yte, proba)
plt.show()
print(classification_report(yte, pred, target_names=["Retained", "Churned"], digits=3))
""",
    takeaways="""
### What the visuals show
- **Contract type is the single strongest churn signal**: month-to-month customers churn at ~43% vs ~3% on two-year contracts.
- **Fibre-optic + month-to-month** is the highest-risk cell in the contract × internet heatmap.
- Churn is concentrated in the **first year of tenure**, then falls steadily.
- Customers with **more add-on services churn less**, and **electronic-check payers** churn most.
- The logistic model reaches **ROC-AUC ≈ 0.85** with strong recall, and the calibration curve confirms probabilities are usable for prioritisation.
""",
)
