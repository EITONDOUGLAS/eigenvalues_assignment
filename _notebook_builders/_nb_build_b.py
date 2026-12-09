"""Build visualization notebooks for projects 03, 04 and 05."""
from nb_engine import build_notebook

# --------------------------------------------------------------------------- #
# 03 — HR attrition
# --------------------------------------------------------------------------- #
build_notebook(
    project="03-hr-attrition",
    title="👥 HR Attrition — Complete Visualization Notebook",
    intro=(
        "EDA and model-diagnostics gallery for the IBM HR Analytics dataset (1,470 employees): "
        "attrition balance, department/role/overtime breakdowns, risk heatmaps, income and tenure "
        "distributions, then ROC/PR curves, calibration and feature importance."
    ),
    load_code="""
df = pd.read_csv("data/hr_attrition.csv")
df.columns = [c.lstrip("\\ufeff") for c in df.columns]
TARGET = "Attrition"
df[TARGET] = (df["Attrition"] == "Yes").astype(int)

# Drop constant columns and the employee ID, exactly like the modelling pipeline.
drop = [c for c in df.columns if df[c].nunique() <= 1] + ["EmployeeNumber"]
df = df.drop(columns=[c for c in drop if c in df.columns])

NUM = ["Age", "DailyRate", "DistanceFromHome", "Education", "EnvironmentSatisfaction",
       "HourlyRate", "JobInvolvement", "JobLevel", "JobSatisfaction", "MonthlyIncome",
       "MonthlyRate", "NumCompaniesWorked", "PercentSalaryHike", "PerformanceRating",
       "RelationshipSatisfaction", "StockOptionLevel", "TotalWorkingYears",
       "TrainingTimesLastYear", "WorkLifeBalance", "YearsAtCompany", "YearsInCurrentRole",
       "YearsSinceLastPromotion", "YearsWithCurrManager"]
CAT = ["BusinessTravel", "Department", "EducationField", "Gender", "JobRole", "MaritalStatus",
       "OverTime", "JobLevel", "StockOptionLevel", "WorkLifeBalance", "EnvironmentSatisfaction",
       "JobSatisfaction", "JobInvolvement", "PerformanceRating", "Education"]
""",
    target_kind="binary",
    target_order=[0, 1],
    correlation_cols=["Age", "MonthlyIncome", "TotalWorkingYears", "YearsAtCompany",
                      "JobLevel", "JobSatisfaction", "EnvironmentSatisfaction", "Attrition"],
    numeric_plot_cols=["Age", "MonthlyIncome", "DistanceFromHome", "TotalWorkingYears",
                       "YearsAtCompany", "YearsInCurrentRole", "NumCompaniesWorked", "JobLevel"],
    custom_sections=[
        (
            "Attrition heatmap — department × overtime",
            """
rate_heatmap(df, "Department", "OverTime", TARGET,
             title="Attrition rate (%) — department × overtime")
plt.show()
""",
        ),
        (
            "Attrition heatmap — job satisfaction × work-life balance",
            """
rate_heatmap(df, "JobSatisfaction", "WorkLifeBalance", TARGET,
             title="Attrition rate (%) — job satisfaction × work-life balance")
plt.show()
""",
        ),
        (
            "Income, age and tenure by attrition",
            """
fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
sns.boxplot(data=df, x=TARGET, y="MonthlyIncome", hue=TARGET, palette={0: NEG, 1: POS},
            ax=axes[0], legend=False)
axes[0].set_title("Monthly income")
sns.histplot(data=df, x="Age", hue=TARGET, bins=25, kde=True, palette={0: NEG, 1: POS},
             alpha=0.5, ax=axes[1])
axes[1].set_title("Age distribution")
sns.boxplot(data=df, x=TARGET, y="YearsAtCompany", hue=TARGET, palette={0: NEG, 1: POS},
            ax=axes[2], legend=False)
axes[2].set_title("Years at company")
for ax in axes:
    ax.set_xlabel("Attrition (0 = stayed, 1 = left)")
fig.tight_layout()
plt.show()
""",
        ),
        (
            "Attrition rate by job role",
            """
g = (df.groupby("JobRole")[TARGET].agg(["mean", "size"]).reset_index()
       .sort_values("mean"))
fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.barh(g["JobRole"], g["mean"] * 100, color="#457b9d")
ax.bar_label(bars, fmt="%.0f%%")
ax.axvline(df[TARGET].mean() * 100, ls="--", color="#d62828",
           label=f"overall {df[TARGET].mean():.0%}")
ax.set_xlabel("Attrition rate (%)")
ax.set_title("Attrition rate by job role")
ax.legend()
fig.tight_layout()
plt.show()
display(g.sort_values("mean", ascending=False))
""",
        ),
        (
            "Attrition over tenure",
            """
d = df.copy()
d["TenureBand"] = pd.cut(d["YearsAtCompany"], bins=[-1, 1, 2, 4, 6, 10, 40],
                         labels=["0–1", "2", "3–4", "5–6", "7–10", "10+"])
g = d.groupby("TenureBand", observed=True)[TARGET].agg(["mean", "size"]).reset_index()

fig, ax = plt.subplots(figsize=(8.5, 4.2))
ax.plot(g["TenureBand"].astype(str), g["mean"] * 100, marker="o", lw=2, color="#d62828")
for x, y, n in zip(g["TenureBand"].astype(str), g["mean"] * 100, g["size"]):
    ax.annotate(f"{y:.0f}%\\n(n={n})", (x, y), textcoords="offset points", xytext=(0, 8),
                ha="center", fontsize=8)
ax.set_xlabel("Years at company")
ax.set_ylabel("Attrition rate (%)")
ax.set_title("Attrition is highest in the first years of tenure")
fig.tight_layout()
plt.show()
""",
        ),
    ],
    diagnostics_code="""
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

d = pd.read_csv("data/hr_attrition.csv")
d.columns = [c.lstrip("\\ufeff") for c in d.columns]
d["Attrition"] = (d["Attrition"] == "Yes").astype(int)
drop = [c for c in d.columns if d[c].nunique() <= 1] + ["EmployeeNumber"]
d = d.drop(columns=[c for c in drop if c in d.columns])
y = d["Attrition"]
X = d.drop(columns=["Attrition"])
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

bundle = joblib.load("models/attrition_bundle.joblib")
proba = bundle["model"].predict_proba(Xte)[:, 1]
pred = (proba >= 0.5).astype(int)

print("Model:", bundle["model_name"], "| ROC-AUC:", round(roc_auc_score(yte, proba), 4))
roc_pr_curves(yte, proba, bundle["model_name"])
plt.show()
calibration_plot(yte, proba, bundle["model_name"])
plt.show()
confusion_heatmap(confusion_matrix(yte, pred), ["Stayed", "Left"],
                  title=f"Confusion matrix — {bundle['model_name']}")
plt.show()
threshold_curve(yte, proba)
plt.show()
print(classification_report(yte, pred, target_names=["Stayed", "Left"], digits=3))
""",
    takeaways="""
### What the visuals show
- **Overtime is the strongest behavioural signal**: 30.5% attrition vs 10.4% for those without overtime.
- **Sales** is the highest-attrition department, and **single employees** leave far more often (25.5% vs ~11%).
- Attrition is concentrated in **early tenure** and in lower job levels / lower income bands.
- Low **job satisfaction and poor work-life balance** combine into the riskiest cell of the heatmap.
- The selected model reaches **ROC-AUC ≈ 0.84**; recall matters more than precision for HR early-warning.
""",
)

# --------------------------------------------------------------------------- #
# 04 — Credit-card fraud
# --------------------------------------------------------------------------- #
V_FEATURES = [f"V{i}" for i in range(1, 29)]

build_notebook(
    project="04-finance-fraud",
    title="💳 Credit-Card Fraud — Complete Visualization Notebook",
    intro=(
        "Visual diagnostics for a severe imbalanced problem (492 frauds in 284,807 transactions): "
        "class imbalance, amount/time patterns, correlation structure, standardized fraud signatures, "
        "then ROC/PR curves, threshold trade-offs, calibration and confusion matrix."
    ),
    load_code="""
df = pd.read_csv("data/creditcard.csv")
df["Hour"] = ((df["Time"] % 86400) // 3600).astype(int)
df["HourBand"] = pd.cut(df["Hour"], bins=[-1, 5, 11, 17, 23],
                        labels=["00–05", "06–11", "12–17", "18–23"]).astype(str)
df["AmountBand"] = pd.qcut(df["Amount"].rank(method="first"), 4,
                           labels=["Q1 low", "Q2", "Q3", "Q4 high"]).astype(str)

TARGET = "Class"
NUM = ["Amount", "Time", "Hour"]
CAT = ["HourBand", "AmountBand"]
V_FEATURES = [f"V{i}" for i in range(1, 29)]
""",
    target_kind="binary",
    target_order=[0, 1],
    log_target=True,
    correlation_cols=V_FEATURES + ["Amount", "Hour", "Class"],
    numeric_plot_cols=["Amount", "Hour"],
    custom_sections=[
        (
            "Amount distribution by class",
            """
fig, ax = plt.subplots(figsize=(9, 4.5))
sns.histplot(data=df, x="Amount", hue="Class", bins=60, log_scale=(True, True),
             palette={0: NEG, 1: POS}, alpha=0.55, ax=ax)
ax.set_title("Transaction amount by class (log–log)")
ax.legend(title="Class", labels=["Legit", "Fraud"])
fig.tight_layout()
plt.show()
display(df.groupby("Class")["Amount"].describe().round(2))
""",
        ),
        (
            "Fraud by hour of day",
            """
g = df.groupby("Hour")["Class"].agg(["mean", "size", "sum"]).reset_index()
fig, ax1 = plt.subplots(figsize=(11, 4.3))
ax1.bar(g["Hour"], g["size"], color="#8d99ae", alpha=0.6, label="Transactions")
ax1.set_ylabel("Transactions")
ax1.set_xlabel("Hour of day")
ax2 = ax1.twinx()
ax2.plot(g["Hour"], g["mean"] * 100, color="#d62828", marker="o", lw=2, label="Fraud rate")
ax2.set_ylabel("Fraud rate (%)", color="#d62828")
ax1.set_title("Transaction volume and fraud rate by hour")
fig.tight_layout()
plt.show()
""",
        ),
        (
            "Fraud signatures — standardized mean difference",
            """
legit = df[df["Class"] == 0][V_FEATURES]
fraud = df[df["Class"] == 1][V_FEATURES]
smd = ((fraud.mean() - legit.mean()) / legit.std()).sort_values()
fig, ax = plt.subplots(figsize=(9, 6.5))
colors = [POS if v > 0 else NEG for v in smd.values]
ax.barh(smd.index, smd.values, color=colors)
ax.axvline(0, color="#264653", lw=1)
ax.set_xlabel("Standardized mean difference (fraud − legit)")
ax.set_title("Which anonymous features separate fraud from legitimate transactions?")
fig.tight_layout()
plt.show()
""",
        ),
        (
            "Correlation structure of the anonymized features",
            """
corr = df[V_FEATURES + ["Class"]].corr()["Class"].drop("Class").sort_values()
fig, ax = plt.subplots(figsize=(11, 4))
colors = [POS if v > 0 else NEG for v in corr.values]
ax.bar(corr.index, corr.values, color=colors)
ax.set_title("Correlation of each V-feature with fraud")
ax.set_ylabel("Correlation with Class")
ax.tick_params(axis="x", rotation=90)
fig.tight_layout()
plt.show()
""",
        ),
        (
            "Top feature distributions by class",
            """
top = df[V_FEATURES + ["Class"]].corr()["Class"].drop("Class").abs().nlargest(6).index.tolist()
fig, axes = plt.subplots(2, 3, figsize=(14, 7))
for ax, col in zip(axes.ravel(), top):
    sns.kdeplot(data=df, x=col, hue="Class", common_norm=False,
                palette={0: NEG, 1: POS}, fill=True, alpha=0.35, ax=ax)
    ax.set_title(col)
    ax.set_xlabel("")
fig.suptitle("Distributions of the six most fraud-correlated features", fontweight="bold")
fig.tight_layout()
plt.show()
""",
        ),
    ],
    diagnostics_code="""
import joblib
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, average_precision_score

scored = pd.read_csv("data/test_scored.csv")
y = scored["Actual"].values
proba = scored["Fraud probability"].values
pred = (proba >= 0.5).astype(int)

print("Test transactions:", len(scored), "| frauds:", int(y.sum()),
      "| ROC-AUC:", round(roc_auc_score(y, proba), 4),
      "| PR-AUC:", round(average_precision_score(y, proba), 4))
roc_pr_curves(y, proba, "Random Forest")
plt.show()
calibration_plot(y, proba, "Random Forest")
plt.show()
confusion_heatmap(confusion_matrix(y, pred), ["Legit", "Fraud"],
                  title="Confusion matrix @ 0.5")
plt.show()
threshold_curve(y, proba)
plt.show()
print(classification_report(y, pred, target_names=["Legit", "Fraud"], digits=3))
""",
    takeaways="""
### What the visuals show
- **Accuracy is meaningless here**: predicting "legit" for everything would be 99.8% accurate while catching zero fraud.
- Fraud is **over-represented at night/early morning** and in unusual amount ranges.
- The standardized-difference chart highlights the anonymized features (V12, V3, V17, V16…) that separate fraud most strongly.
- The **PR curve** is the right operating picture; at a 0.5 threshold the model catches ~78% of fraud with ~90% precision.
- The threshold chart makes the operational trade-off explicit: lower the threshold to catch more fraud, at the cost of false alarms.
""",
)

# --------------------------------------------------------------------------- #
# 05 — Marketing campaign
# --------------------------------------------------------------------------- #
build_notebook(
    project="05-marketing-campaign",
    title="📣 Bank Marketing Campaign — Complete Visualization Notebook",
    intro=(
        "EDA and model diagnostics for 45,211 telemarketing contacts: response balance, seasonality, "
        "job/month/poutcome breakdowns, month × job response heatmap, call-duration patterns, then "
        "ROC/PR curves, calibration, threshold trade-offs and feature importance."
    ),
    load_code="""
df = pd.read_csv("data/bank-full.csv", sep=";")
df["y"] = (df["y"] == "yes").astype(int)
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
df["month"] = pd.Categorical(df["month"], categories=MONTHS, ordered=True)

TARGET = "y"
NUM = ["age", "duration", "campaign", "pdays", "previous"]
CAT = ["job", "marital", "education", "default", "housing", "loan", "contact",
       "month", "day_of_week", "poutcome"]
""",
    target_kind="binary",
    target_order=[0, 1],
    correlation_cols=["age", "duration", "campaign", "pdays", "previous", "y"],
    numeric_plot_cols=["age", "duration", "campaign", "previous"],
    custom_sections=[
        (
            "Response rate by month",
            """
g = df.groupby("month", observed=True)[TARGET].agg(["mean", "size"]).reset_index()
fig, ax1 = plt.subplots(figsize=(11, 4.3))
ax1.bar(g["month"].astype(str), g["size"], color="#8d99ae", alpha=0.6, label="Contacts")
ax1.set_ylabel("Contacts")
ax2 = ax1.twinx()
ax2.plot(g["month"].astype(str), g["mean"] * 100, color="#d62828", marker="o", lw=2, label="Response rate")
ax2.set_ylabel("Response rate (%)", color="#d62828")
ax1.set_title("Campaign volume and response rate by month")
fig.tight_layout()
plt.show()
""",
        ),
        (
            "Response heatmap — month × job",
            """
rate_heatmap(df, "job", "month", TARGET,
             title="Response rate (%) — job × month")
plt.show()
""",
        ),
        (
            "Call duration by outcome",
            """
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
sns.histplot(data=df, x="duration", hue=TARGET, bins=50, log_scale=(True, False),
             palette={0: "#8d99ae", 1: "#2a9d8f"}, alpha=0.55, ax=axes[0])
axes[0].set_title("Call duration by response (log x)")
sns.boxplot(data=df, x=TARGET, y="duration", hue=TARGET,
            palette={0: "#8d99ae", 1: "#2a9d8f"}, ax=axes[1], legend=False)
axes[1].set_yscale("log")
axes[1].set_title("Call duration (log scale)")
for ax in axes:
    ax.set_xlabel("Subscribed (0 = no, 1 = yes)")
fig.tight_layout()
plt.show()
""",
        ),
        (
            "Prior campaign outcome and contact channel",
            """
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for ax, col in zip(axes, ["poutcome", "contact"]):
    g = df.groupby(col)[TARGET].agg(["mean", "size"]).reset_index().sort_values("mean")
    bars = ax.barh(g[col].astype(str), g["mean"] * 100, color="#2a9d8f")
    ax.bar_label(bars, fmt="%.0f%%")
    ax.set_title(f"Response rate by {col}")
    ax.set_xlabel("% subscribed")
fig.tight_layout()
plt.show()
""",
        ),
        (
            "Number of campaign contacts vs response",
            """
d = df.copy()
d["CampaignBand"] = pd.cut(d["campaign"], bins=[0, 1, 2, 3, 5, 10, 100],
                           labels=["1", "2", "3", "4–5", "6–10", "10+"])
g = d.groupby("CampaignBand", observed=True)[TARGET].agg(["mean", "size"]).reset_index()
fig, ax = plt.subplots(figsize=(8.5, 4.2))
bars = ax.bar(g["CampaignBand"].astype(str), g["mean"] * 100, color="#e76f51")
ax.bar_label(bars, fmt="%.0f%%")
ax.set_xlabel("Contacts during this campaign")
ax.set_ylabel("Response rate (%)")
ax.set_title("Response drops sharply with repeated contacts")
fig.tight_layout()
plt.show()
""",
        ),
    ],
    diagnostics_code="""
import joblib
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, average_precision_score

scored = pd.read_csv("data/test_scored.csv")
y = scored["Actual"].values
proba = scored["Subscribe probability"].values
pred = (proba >= 0.5).astype(int)

print("Test contacts:", len(scored), "| subscriptions:", int(y.sum()),
      "| ROC-AUC:", round(roc_auc_score(y, proba), 4),
      "| PR-AUC:", round(average_precision_score(y, proba), 4))
roc_pr_curves(y, proba, "Histogram Gradient Boosting")
plt.show()
calibration_plot(y, proba, "Histogram Gradient Boosting")
plt.show()
confusion_heatmap(confusion_matrix(y, pred), ["No", "Yes"],
                  title="Confusion matrix @ 0.5")
plt.show()
threshold_curve(y, proba)
plt.show()
print(classification_report(y, pred, target_names=["No", "Yes"], digits=3))
""",
    takeaways="""
### What the visuals show
- Only **11.7% of contacts convert** — a low-prevalence problem where PR-AUC matters more than accuracy.
- **March, September, October and December** have the highest response rates; May carries the largest volume but weak conversion.
- **Students, retirees and management** respond best; blue-collar and services respond least.
- **Call duration** is the strongest predictor, but it is only known after the call — a production targeting model should exclude it.
- **Prior success** massively lifts response, and response collapses as the number of contacts per campaign rises.
- The gradient-boosting model reaches **ROC-AUC ≈ 0.93**; the threshold curve supports choosing an operating point aligned with call-centre capacity.
""",
)
