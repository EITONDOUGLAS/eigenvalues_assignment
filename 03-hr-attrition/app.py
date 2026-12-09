"""HR attrition dashboard. Run: streamlit run app.py"""
from pathlib import Path
import json, joblib
import numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go
import streamlit as st

BASE = Path(__file__).resolve().parent
st.set_page_config(page_title="HR Attrition", page_icon="👥", layout="wide")
TARGET = "Attrition"

@st.cache_data
def load():
    df = pd.read_csv(BASE/"data"/"hr_attrition.csv"); df.columns = [c.lstrip("\ufeff") for c in df.columns]
    df[TARGET] = (df[TARGET] == "Yes").astype(int); df["Status"] = df[TARGET].map({0: "Stayed", 1: "Left"})
    return df
@st.cache_resource
def bundle():
    p = BASE/"models"/"attrition_bundle.joblib"; return joblib.load(p) if p.exists() else None
@st.cache_data
def metrics():
    p = BASE/"reports"/"metrics.json"; return json.loads(p.read_text()) if p.exists() else None

df, b, m = load(), bundle(), metrics()
st.title("👥 Employee Attrition Analytics")
st.caption("Who leaves, why, and which teams are most exposed — 1,470 employees.")

with st.sidebar:
    st.header("Filters")
    dept = st.multiselect("Department", sorted(df["Department"].unique()), default=sorted(df["Department"].unique()))
    role = st.multiselect("Job role", sorted(df["JobRole"].unique()), default=sorted(df["JobRole"].unique()))
    ot = st.selectbox("OverTime", ["All", "Yes", "No"])
f = df[df["Department"].isin(dept) & df["JobRole"].isin(role)]
if ot != "All": f = f[f["OverTime"] == ot]

k = st.columns(5)
k[0].metric("Employees", f"{len(f):,}")
k[1].metric("Attrition rate", f"{100*f[TARGET].mean():.1f}%" if len(f) else "—")
k[2].metric("Leavers", f"{int(f[TARGET].sum()):,}")
k[3].metric("Avg monthly income", f"${f['MonthlyIncome'].mean():,.0f}" if len(f) else "—")
k[4].metric("Avg tenure", f"{f['YearsAtCompany'].mean():.1f} yrs" if len(f) else "—")
st.divider()

t1, t2, t3, t4 = st.tabs(["Overview", "Attrition drivers", "Risk calculator", "Explorer"])
with t1:
    if len(f):
        c1, c2 = st.columns(2)
        with c1: st.plotly_chart(px.pie(f, names="Status", hole=.45, title="Stayed vs left", color="Status",
                                        color_discrete_map={"Stayed":"#2a9d8f","Left":"#d62828"}), width="stretch")
        with c2:
            g = f.groupby("Department")[TARGET].mean().mul(100).reset_index(name="Attrition (%)")
            st.plotly_chart(px.bar(g, x="Department", y="Attrition (%)", color="Attrition (%)", color_continuous_scale="Reds", title="Attrition by department"), width="stretch")
        c3, c4 = st.columns(2)
        with c3:
            g = f.groupby("OverTime")[TARGET].mean().mul(100).reset_index(name="Attrition (%)")
            st.plotly_chart(px.bar(g, x="OverTime", y="Attrition (%)", color="Attrition (%)", color_continuous_scale="Reds", title="Attrition by overtime"), width="stretch")
        with c4: st.plotly_chart(px.histogram(f, x="Age", color="Status", nbins=25, barmode="overlay", opacity=.75,
                                              color_discrete_map={"Stayed":"#2a9d8f","Left":"#d62828"}, title="Age by status"), width="stretch")
    else: st.info("No employees match filters.")

with t2:
    if len(f):
        c1, c2 = st.columns(2)
        with c1:
            p = BASE/"reports"/"fig_feature_importance.png"
            if p.exists(): st.image(str(p), caption="Feature importance", width="stretch")
        with c2:
            col = st.selectbox("Attrition by", ["JobRole", "MaritalStatus", "BusinessTravel", "JobLevel", "StockOptionLevel", "WorkLifeBalance"])
            g = f.groupby(col)[TARGET].mean().mul(100).reset_index(name="Attrition (%)").sort_values("Attrition (%)", ascending=False)
            st.plotly_chart(px.bar(g, x=col, y="Attrition (%)", color="Attrition (%)", color_continuous_scale="Reds"), width="stretch")
        num = st.selectbox("Numeric comparison", ["MonthlyIncome", "YearsAtCompany", "DistanceFromHome", "TotalWorkingYears"])
        st.plotly_chart(px.box(f, x="Status", y=num, color="Status", color_discrete_map={"Stayed":"#2a9d8f","Left":"#d62828"}), width="stretch")

with t3:
    if b is None: st.warning("Run `python pipeline.py` first.")
    else:
        with st.form("attrition"):
            vals = {}; cols = st.columns(3); i = 0
            for c in b["feature_columns"]:
                with cols[i % 3]:
                    if c in b["numerical_features"]:
                        med = float(pd.to_numeric(df[c], errors="coerce").median())
                        vals[c] = st.number_input(c, value=med)
                    else:
                        opts = sorted(df[c].dropna().astype(str).unique().tolist())
                        vals[c] = st.selectbox(c, opts)
                i += 1
            ok = st.form_submit_button("Estimate attrition risk")
        if ok:
            row = pd.DataFrame([{c: vals.get(c, np.nan) for c in b["feature_columns"]}])[b["feature_columns"]]
            p = float(b["model"].predict_proba(row)[0, 1]); color = "#d62828" if p >= .5 else "#2a9d8f"
            g = go.Figure(go.Indicator(mode="gauge+number", value=p*100, number={"suffix":"%"},
                title={"text":"Attrition probability"}, gauge={"axis":{"range":[0,100]},"bar":{"color":color}}))
            g.update_layout(height=300); st.plotly_chart(g, width="stretch")
            (st.error if p >= .5 else st.success)(f"{'High' if p>=.5 else 'Low'} attrition risk ({p:.0%})")

with t4:
    q = st.text_input("Search", placeholder="e.g. Sales, Research Director")
    v = f.copy()
    if q.strip(): v = v[v.apply(lambda s: s.astype(str).str.contains(q, case=False, na=False, regex=False)).any(axis=1)]
    st.write(f"Matching: **{len(v):,}**")
    st.dataframe(v.head(500), width="stretch", hide_index=True)
    st.download_button("Download (CSV)", v.to_csv(index=False).encode(), "hr_employees.csv", "text/csv")

st.divider(); st.caption("HR Attrition · scikit-learn · Plotly · Streamlit · dataset: IBM HR Analytics Attrition.")
