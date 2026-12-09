"""Telecom churn dashboard. Run: streamlit run app.py"""
from pathlib import Path
import json, joblib
import numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go
import streamlit as st

BASE = Path(__file__).resolve().parent
st.set_page_config(page_title="Telecom Churn", page_icon="📱", layout="wide")
TARGET = "Churn"

@st.cache_data
def load():
    df = pd.read_csv(BASE/"data"/"telco_churn.csv")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df[TARGET] = (df[TARGET] == "Yes").astype(int)
    df["Status"] = df[TARGET].map({0: "Retained", 1: "Churned"})
    return df
@st.cache_resource
def bundle():
    p = BASE/"models"/"churn_bundle.joblib"; return joblib.load(p) if p.exists() else None
@st.cache_data
def metrics():
    p = BASE/"reports"/"metrics.json"; return json.loads(p.read_text()) if p.exists() else None

df, b, m = load(), bundle(), metrics()
st.title("📱 Telecom Customer Churn")
st.caption("Who churns, why, and what it costs — 7,043 customers.")

with st.sidebar:
    st.header("Filters")
    contract = st.multiselect("Contract", sorted(df["Contract"].unique()), default=sorted(df["Contract"].unique()))
    internet = st.multiselect("Internet service", sorted(df["InternetService"].unique()), default=sorted(df["InternetService"].unique()))
    tenure = st.slider("Tenure (months)", 0, int(df["tenure"].max()), (0, int(df["tenure"].max())))
f = df[df["Contract"].isin(contract) & df["InternetService"].isin(internet) & df["tenure"].between(*tenure)]

k = st.columns(5)
k[0].metric("Customers", f"{len(f):,}")
k[1].metric("Churn rate", f"{100*f[TARGET].mean():.1f}%" if len(f) else "—")
k[2].metric("Avg tenure", f"{f['tenure'].mean():.0f} mo" if len(f) else "—")
k[3].metric("Avg monthly", f"${f['MonthlyCharges'].mean():.0f}" if len(f) else "—")
k[4].metric("Revenue at risk", f"${f.loc[f[TARGET]==1,'MonthlyCharges'].sum():,.0f}" if len(f) else "—")
st.divider()

t1, t2, t3, t4 = st.tabs(["Overview", "Churn drivers", "Risk calculator", "Explorer"])
with t1:
    if len(f):
        c1, c2 = st.columns(2)
        with c1: st.plotly_chart(px.pie(f, names="Status", hole=.45, title="Retained vs churned",
                                        color="Status", color_discrete_map={"Retained":"#2a9d8f","Churned":"#d62828"}), width="stretch")
        with c2: st.plotly_chart(px.histogram(f, x="tenure", color="Status", nbins=25, barmode="overlay", opacity=.75,
                                              color_discrete_map={"Retained":"#2a9d8f","Churned":"#d62828"}, title="Tenure by status"), width="stretch")
        c3, c4 = st.columns(2)
        with c3:
            g = f.groupby("Contract")[TARGET].mean().mul(100).reset_index(name="Churn rate (%)")
            st.plotly_chart(px.bar(g, x="Contract", y="Churn rate (%)", color="Churn rate (%)", color_continuous_scale="Reds", title="Churn by contract"), width="stretch")
        with c4:
            g = f.groupby("InternetService")[TARGET].mean().mul(100).reset_index(name="Churn rate (%)")
            st.plotly_chart(px.bar(g, x="InternetService", y="Churn rate (%)", color="Churn rate (%)", color_continuous_scale="Reds", title="Churn by internet service"), width="stretch")
    else: st.info("No customers match filters.")

with t2:
    if len(f):
        c1, c2 = st.columns(2)
        with c1:
            p = BASE/"reports"/"fig_feature_importance.png"
            if p.exists(): st.image(str(p), caption="Feature importance", width="stretch")
        with c2:
            col = st.selectbox("Compare churn rate by", ["PaymentMethod", "TechSupport", "OnlineSecurity", "PaperlessBilling", "SeniorCitizen", "Dependents"])
            g = f.groupby(col)[TARGET].mean().mul(100).reset_index(name="Churn rate (%)")
            st.plotly_chart(px.bar(g, x=col, y="Churn rate (%)", color="Churn rate (%)", color_continuous_scale="Reds"), width="stretch")
        num = st.selectbox("Numeric distribution", ["MonthlyCharges", "TotalCharges", "tenure"])
        st.plotly_chart(px.box(f, x="Status", y=num, color="Status", color_discrete_map={"Retained":"#2a9d8f","Churned":"#d62828"}), width="stretch")

with t3:
    if b is None: st.warning("Run `python pipeline.py` first.")
    else:
        with st.form("churn"):
            vals = {}
            c1, c2, c3 = st.columns(3)
            with c1:
                vals["tenure"] = st.number_input("Tenure (months)", 0, 72, 12)
                vals["MonthlyCharges"] = st.number_input("Monthly charges ($)", 0.0, 200.0, 70.0)
                vals["TotalCharges"] = st.number_input("Total charges ($)", 0.0, 10000.0, 840.0)
                vals["SeniorCitizen"] = st.selectbox("Senior citizen", [0, 1])
            with c2:
                vals["gender"] = st.selectbox("Gender", sorted(df["gender"].unique()))
                vals["Partner"] = st.selectbox("Partner", sorted(df["Partner"].unique()))
                vals["Dependents"] = st.selectbox("Dependents", sorted(df["Dependents"].unique()))
                vals["PhoneService"] = st.selectbox("Phone service", sorted(df["PhoneService"].unique()))
                vals["MultipleLines"] = st.selectbox("Multiple lines", sorted(df["MultipleLines"].unique()))
                vals["InternetService"] = st.selectbox("Internet service", sorted(df["InternetService"].unique()))
            with c3:
                for col in ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]:
                    vals[col] = st.selectbox(col, sorted(df[col].unique()))
                vals["Contract"] = st.selectbox("Contract", sorted(df["Contract"].unique()))
                vals["PaperlessBilling"] = st.selectbox("Paperless billing", sorted(df["PaperlessBilling"].unique()))
                vals["PaymentMethod"] = st.selectbox("Payment method", sorted(df["PaymentMethod"].unique()))
            ok = st.form_submit_button("Estimate churn risk")
        if ok:
            row = pd.DataFrame([{c: vals.get(c, np.nan) for c in b["feature_columns"]}])[b["feature_columns"]]
            p = float(b["model"].predict_proba(row)[0, 1]); color = "#d62828" if p >= .5 else "#2a9d8f"
            g = go.Figure(go.Indicator(mode="gauge+number", value=p*100, number={"suffix":"%"},
                title={"text":"Churn probability"}, gauge={"axis":{"range":[0,100]},"bar":{"color":color}}))
            g.update_layout(height=300)
            st.plotly_chart(g, width="stretch")
            (st.error if p >= .5 else st.success)(f"{'High' if p>=.5 else 'Low'} churn risk ({p:.0%})")

with t4:
    q = st.text_input("Search", placeholder="e.g. Fiber optic, Two year")
    v = f.copy()
    if q.strip(): v = v[v.apply(lambda s: s.astype(str).str.contains(q, case=False, na=False, regex=False)).any(axis=1)]
    st.write(f"Matching: **{len(v):,}**")
    st.dataframe(v.drop(columns=["customerID"], errors="ignore").head(500), width="stretch", hide_index=True)
    st.download_button("Download (CSV)", v.to_csv(index=False).encode(), "telco_customers.csv", "text/csv")

st.divider(); st.caption("Telecom Churn · scikit-learn · Plotly · Streamlit · dataset: IBM Telco Customer Churn.")
