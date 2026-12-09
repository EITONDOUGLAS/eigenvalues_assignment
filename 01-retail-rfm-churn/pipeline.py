"""
Retail RFM segmentation + churn model.

Cleans Online Retail II transactions, builds a leakage-safe churn label
(no purchase in the 90 days after a cutoff), trains classifiers, and exports
customer segments for the dashboard.

Run: python pipeline.py
"""
from __future__ import annotations
import json, warnings
from pathlib import Path
import joblib, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, roc_curve, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
BASE = Path(__file__).resolve().parent
REP, MOD = BASE / "reports", BASE / "models"
REP.mkdir(exist_ok=True); MOD.mkdir(exist_ok=True)
plt.style.use("seaborn-v0_8-whitegrid")


def load_transactions() -> pd.DataFrame:
    xls = pd.ExcelFile(BASE / "data" / "online_retail_II.xlsx")
    frames = [pd.read_excel(xls, sheet_name=s) for s in xls.sheet_names]
    df = pd.concat(frames, ignore_index=True)
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={"Customer ID": "CustomerID", "Price": "Price"})
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["Invoice"] = df["Invoice"].astype(str)
    df = df.dropna(subset=["CustomerID"]).copy()
    df["CustomerID"] = df["CustomerID"].astype(int).astype(str)
    # Keep positive sales; a negative quantity on a C-prefixed invoice is a cancellation
    df = df[(df["Quantity"] > 0) & (df["Price"] > 0)].copy()
    df["Revenue"] = df["Quantity"] * df["Price"]
    return df


def customer_features(df, snapshot):
    g = df.groupby("CustomerID")
    f = g.agg(
        Recency=("InvoiceDate", lambda s: (snapshot - s.max()).days),
        Frequency=("Invoice", "nunique"),
        Monetary=("Revenue", "sum"),
        TenureDays=("InvoiceDate", lambda s: (snapshot - s.min()).days),
        AvgOrderValue=("Revenue", lambda s: s.sum() / max(s.nunique(), 1)),
        UniqueProducts=("StockCode", "nunique"),
        Country=("Country", "first"),
    ).reset_index()
    return f


def main():
    df = load_transactions()
    max_date = df["InvoiceDate"].max()
    print(f"Transactions: {len(df):,} | customers: {df['CustomerID'].nunique():,} | range {df['InvoiceDate'].min().date()} -> {max_date.date()}")

    # ---- leakage-safe churn: features before cutoff, label in final 90 days ----
    cutoff = max_date - pd.Timedelta(days=90)
    pre = df[df["InvoiceDate"] <= cutoff]
    post_ids = set(df.loc[df["InvoiceDate"] > cutoff, "CustomerID"])
    feat = customer_features(pre, cutoff)
    feat["Churn"] = (~feat["CustomerID"].isin(post_ids)).astype(int)
    print(f"Cutoff {cutoff.date()} | modelling customers {len(feat):,} | churn rate {feat['Churn'].mean():.1%}")

    X = feat.drop(columns=["CustomerID", "Churn"])
    y = feat["Churn"]
    cat = ["Country"]
    num = [c for c in X.columns if c not in cat]
    preproc = ColumnTransformer([
        ("num", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), num),
        ("cat", Pipeline([("i", SimpleImputer(strategy="most_frequent")), ("o", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat),
    ])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, n_jobs=-1, class_weight="balanced", random_state=42),
        "Histogram Gradient Boosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=.06, random_state=42),
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    results, fitted, probs = {}, {}, {}
    for name, est in models.items():
        pipe = Pipeline([("pre", preproc), ("m", est)])
        auc = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="roc_auc", n_jobs=-1)
        pipe.fit(Xtr, ytr)
        p = pipe.predict_proba(Xte)[:, 1]
        pred = (p >= .5).astype(int)
        results[name] = {"cv_roc_auc": float(auc.mean()), "roc_auc": float(roc_auc_score(yte, p)),
                         "accuracy": float(accuracy_score(yte, pred)), "precision": float(precision_score(yte, pred)),
                         "recall": float(recall_score(yte, pred)), "f1": float(f1_score(yte, pred))}
        fitted[name], probs[name] = pipe, p
        t = results[name]
        print(f"  {name:28s} CV-AUC={t['cv_roc_auc']:.3f} testAUC={t['roc_auc']:.3f} F1={t['f1']:.3f}")
    best = max(results, key=lambda n: results[n]["cv_roc_auc"])
    print("Selected:", best)

    imp = permutation_importance(fitted[best], Xte, yte, scoring="roc_auc", n_repeats=5, n_jobs=-1, random_state=42)
    importance = pd.DataFrame({"feature": X.columns, "importance": imp.importances_mean}).sort_values("importance", ascending=False)
    importance.to_csv(MOD / "feature_importance.csv", index=False)

    # ---- current RFM segmentation over the full history ----
    snap_now = max_date + pd.Timedelta(days=1)
    rfm = customer_features(df, snap_now)
    rfm["R_score"] = pd.qcut(rfm["Recency"], 4, labels=[4, 3, 2, 1]).astype(int)
    rfm["F_score"] = pd.qcut(rfm["Frequency"].rank(method="first"), 4, labels=[1, 2, 3, 4]).astype(int)
    rfm["M_score"] = pd.qcut(rfm["Monetary"].rank(method="first"), 4, labels=[1, 2, 3, 4]).astype(int)
    rfm["RFM_score"] = rfm["R_score"] + rfm["F_score"] + rfm["M_score"]
    def segment(r):
        if r["RFM_score"] >= 11: return "Champions"
        if r["R_score"] >= 3 and r["F_score"] >= 3: return "Loyal"
        if r["R_score"] >= 3: return "Potential"
        if r["F_score"] >= 3: return "At Risk"
        return "Hibernating"
    rfm["Segment"] = rfm.apply(segment, axis=1)
    rfm.to_csv(BASE / "data" / "customer_segments.csv", index=False)
    monthly = df.assign(Month=df["InvoiceDate"].dt.to_period("M").astype(str)).groupby("Month")["Revenue"].sum().reset_index()
    monthly.to_csv(BASE / "data" / "monthly_revenue.csv", index=False)

    metrics = {"dataset": {"transactions": int(len(df)), "customers": int(df["CustomerID"].nunique()),
                           "model_customers": int(len(feat)), "churn_rate": float(feat["Churn"].mean()),
                           "cutoff": str(cutoff.date())},
               "models": results, "selected_model": best,
               "confusion_matrix": confusion_matrix(yte, (probs[best] >= .5).astype(int)).tolist(),
               "roc_curve": {"fpr": roc_curve(yte, probs[best])[0].tolist(), "tpr": roc_curve(yte, probs[best])[1].tolist()}}
    (REP / "metrics.json").write_text(json.dumps(metrics, indent=2))
    joblib.dump({"model": fitted[best], "model_name": best, "feature_columns": list(X.columns),
                 "numerical_features": num, "categorical_features": cat, "threshold": .5}, MOD / "churn_bundle.joblib")

    # ---- figures ----
    plt.figure(figsize=(8, 4)); m = monthly.copy(); m["Month"] = pd.to_datetime(m["Month"])
    plt.plot(m["Month"], m["Revenue"] / 1e3); plt.ylabel("Revenue (£000)"); plt.title("Monthly revenue"); plt.xticks(rotation=30)
    plt.tight_layout(); plt.savefig(REP / "fig_monthly_revenue.png", dpi=130); plt.close()
    seg = rfm.groupby("Segment").agg(Customers=("CustomerID", "size"), Revenue=("Monetary", "sum")).reset_index()
    plt.figure(figsize=(8, 4)); plt.bar(seg["Segment"], seg["Customers"], color="#264653"); plt.title("Customers by RFM segment"); plt.tight_layout()
    plt.savefig(REP / "fig_segments.png", dpi=130); plt.close()
    top = importance.head(10).iloc[::-1]
    plt.figure(figsize=(8, 5)); plt.barh(top["feature"], top["importance"], color="#2a9d8f"); plt.title("Churn drivers (permutation importance)"); plt.tight_layout()
    plt.savefig(REP / "fig_feature_importance.png", dpi=130); plt.close()

    md = f"""# Retail RFM Segmentation & Churn — Key Findings

- **{len(df):,} transactions** from **{df['CustomerID'].nunique():,} customers** ({df['InvoiceDate'].min().date()} → {max_date.date()}).
- Churn defined as **no purchase in the 90 days after {cutoff.date()}**: base rate **{feat['Churn'].mean():.1%}**.
- Best model: **{best}** (CV ROC-AUC {results[best]['cv_roc_auc']:.3f}, test ROC-AUC {results[best]['roc_auc']:.3f}, F1 {results[best]['f1']:.3f}).
- Top churn drivers: {', '.join(importance.head(5)['feature'])}.
- RFM segments (current): """ + ", ".join(f"{r.Segment} {r.Customers:,}" for r in seg.itertuples()) + ".\n"
    (REP / "key_findings.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
