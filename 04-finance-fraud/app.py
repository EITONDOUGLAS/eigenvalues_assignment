"""Fraud detection dashboard with threshold simulator. Run: streamlit run app.py"""
from pathlib import Path
import json, joblib
import numpy as np, pandas as pd, plotly.express as px
import streamlit as st

BASE = Path(__file__).resolve().parent
st.set_page_config(page_title="Fraud Detection", page_icon="💳", layout="wide")

@st.cache_data
def load():
    metrics = json.loads((BASE/"reports"/"metrics.json").read_text()) if (BASE/"reports"/"metrics.json").exists() else None
    ts = pd.read_csv(BASE/"data"/"test_scored.csv") if (BASE/"data"/"test_scored.csv").exists() else None
    return metrics, ts
metrics, test = load()
st.title("💳 Credit-Card Fraud Detection")
st.caption("Highly imbalanced detection (0.17% fraud) with a precision/recall trade-off explorer.")

if metrics is None:
    st.warning("Run `python pipeline.py` first."); st.stop()

k = st.columns(4)
k[0].metric("Transactions", f"{metrics['dataset']['transactions']:,}")
k[1].metric("Fraud cases", f"{metrics['dataset']['fraud']:,}")
k[2].metric("Fraud rate", f"{metrics['dataset']['fraud_rate']:.3%}")
k[3].metric("Fraud amount", f"${metrics['dataset']['fraud_amount']:,.0f}")
st.divider()

t1, t2, t3 = st.tabs(["Overview", "Model & threshold", "Suspicious transactions"])
with t1:
    c1, c2 = st.columns(2)
    with c1:
        rows = [{"Model": n, "CV PR-AUC": round(r["cv_pr_auc"], 3), "Test PR-AUC": round(r["pr_auc"], 3),
                 "ROC-AUC": round(r["roc_auc"], 3), "Recall": round(r["recall"], 3), "F1": round(r["f1"], 3)}
                for n, r in metrics["models"].items()]
        st.subheader("Model comparison")
        st.dataframe(pd.DataFrame(rows).sort_values("CV PR-AUC", ascending=False), width="stretch", hide_index=True)
    with c2:
        for f, cap in [("fig_pr_curve.png", "Precision–recall curve"), ("fig_confusion.png", "Confusion matrix @0.5")]:
            p = BASE/"reports"/f
            if p.exists(): st.image(str(p), caption=cap, width="stretch")

with t2:
    if test is None: st.info("Run pipeline to generate scored test set.")
    else:
        thr = st.slider("Decision threshold", 0.0, 1.0, 0.5, 0.01)
        pred = (test["Fraud probability"] >= thr).astype(int)
        y = test["Actual"]
        tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
        prec = tp / (tp + fp) if tp + fp else 0; rec = tp / (tp + fn) if tp + fn else 0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
        c = st.columns(5)
        c[0].metric("Precision", f"{prec:.1%}"); c[1].metric("Recall", f"{rec:.1%}"); c[2].metric("F1", f"{f1:.1%}")
        c[3].metric("False alarms", f"{fp:,}"); c[4].metric("Missed fraud", f"{fn:,}")
        st.plotly_chart(px.histogram(test, x="Fraud probability", color=test["Actual"].map({0:"Legit",1:"Fraud"}),
                                     nbins=60, title="Fraud probability by actual class", log_y=True), width="stretch")
        st.caption("Lower the threshold to catch more fraud at the cost of more false alarms — the core operational trade-off.")

with t3:
    if test is None: st.info("No scored data.")
    else:
        thr = st.slider("Flag transactions above", 0.0, 1.0, 0.9, 0.01, key="t3")
        flagged = test[test["Fraud probability"] >= thr].sort_values("Fraud probability", ascending=False)
        st.write(f"Flagged: **{len(flagged):,}** transactions")
        st.dataframe(flagged[["Amount", "Hour", "Actual", "Fraud probability"]].head(300), width="stretch", hide_index=True)
        st.download_button("Download flagged (CSV)", flagged.to_csv(index=False).encode(), "flagged_transactions.csv", "text/csv")

st.divider(); st.caption("Fraud Detection · scikit-learn · Plotly · Streamlit · dataset: ULB Credit Card Fraud.")
