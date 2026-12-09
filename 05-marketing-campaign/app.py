"""Bank marketing dashboard. Run: streamlit run app.py"""
from pathlib import Path
import json, joblib
import numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go
import streamlit as st

BASE = Path(__file__).resolve().parent
st.set_page_config(page_title="Marketing Campaign", page_icon="📣", layout="wide")
TARGET = "y"
MONTHS = ["jan","feb","mar","apr","may","jun","jul","aug","sep","oct","nov","dec"]

@st.cache_data
def load():
    df = pd.read_csv(BASE/"data"/"bank-full.csv", sep=";")
    df[TARGET] = (df[TARGET] == "yes").astype(int)
    df["month"] = pd.Categorical(df["month"], categories=MONTHS, ordered=True)
    df["Outcome"] = df[TARGET].map({0: "No", 1: "Yes"})
    return df

@st.cache_resource
def bundle():
    p = BASE/"models"/"campaign_bundle.joblib"; return joblib.load(p) if p.exists() else None

@st.cache_data
def metrics():
    p = BASE/"reports"/"metrics.json"; return json.loads(p.read_text()) if p.exists() else None

df, b, m = load(), bundle(), metrics()
st.title("📣 Bank Telemarketing Campaign")
st.caption("45,211 real campaign contacts — who subscribes to a term deposit, and when to call.")

with st.sidebar:
    st.header("Filters")
    jobs = st.multiselect("Job", sorted(df["job"].unique()), default=sorted(df["job"].unique()))
    months = st.selectbox("Month", ["All"] + MONTHS)
    contact = st.multiselect("Contact channel", sorted(df["contact"].unique()), default=sorted(df["contact"].unique()))
    mar = st.multiselect("Marital", sorted(df["marital"].unique()), default=sorted(df["marital"].unique()))
f = df[df["job"].isin(jobs) & df["contact"].isin(contact) & df["marital"].isin(mar)]
if months != "All": f = f[f["month"] == months]

k = st.columns(5)
k[0].metric("Contacts", f"{len(f):,}")
k[1].metric("Subscribed", f"{int(f[TARGET].sum()):,}")
k[2].metric("Response rate", f"{100*f[TARGET].mean():.1f}%" if len(f) else "—")
k[3].metric("Avg call", f"{f['duration'].mean()/60:.1f} min" if len(f) else "—")
k[4].metric("Avg age", f"{f['age'].mean():.0f}" if len(f) else "—")
st.divider()

t1, t2, t3, t4 = st.tabs(["Overview", "Drivers", "Response calculator", "Explorer"])

with t1:
    if len(f):
        c1, c2 = st.columns(2)
        with c1:
            g = f.groupby("month", observed=True)[TARGET].agg(["mean", "size"]).reset_index()
            g["rate_%"] = g["mean"]*100
            st.plotly_chart(px.line(g, x="month", y="rate_%", markers=True, title="Subscription rate by month"), width="stretch")
        with c2:
            g = f.groupby("job")[TARGET].agg(["mean", "size"]).reset_index()
            g["rate_%"] = g["mean"]*100; g = g.sort_values("rate_%", ascending=True)
            st.plotly_chart(px.bar(g, x="rate_%", y="job", orientation="h", title="Subscription rate by job"), width="stretch")
        c3, c4 = st.columns(2)
        with c3:
            g = f.groupby("poutcome")[TARGET].mean().mul(100).reset_index(name="rate_%")
            st.plotly_chart(px.bar(g, x="poutcome", y="rate_%", color="rate_%", color_continuous_scale="Teal", title="Prior campaign outcome"), width="stretch")
        with c4:
            st.plotly_chart(px.box(f, x="Outcome", y="duration", color="Outcome",
                                   color_discrete_map={"No":"#8d99ae","Yes":"#2a9d8f"}, title="Call duration by outcome (seconds)"), width="stretch")
    else:
        st.info("No contacts match filters.")

with t2:
    if len(f):
        c1, c2 = st.columns(2)
        with c1:
            p = BASE/"reports"/"fig_feature_importance.png"
            if p.exists(): st.image(str(p), caption="Response drivers", width="stretch")
        with c2:
            col = st.selectbox("Response rate by", ["education", "housing", "loan", "marital", "contact", "default"])
            g = f.groupby(col)[TARGET].mean().mul(100).reset_index(name="rate_%").sort_values("rate_%", ascending=False)
            st.plotly_chart(px.bar(g, x=col, y="rate_%", color="rate_%", color_continuous_scale="Teal"), width="stretch")
        num = st.selectbox("Numeric distribution", ["age", "campaign", "previous", "duration"])
        st.plotly_chart(px.histogram(f, x=num, color="Outcome", barmode="overlay", opacity=.7, nbins=40,
                                     color_discrete_map={"No":"#8d99ae","Yes":"#2a9d8f"}), width="stretch")

with t3:
    if b is None:
        st.warning("Run `python pipeline.py` first.")
    else:
        with st.form("campaign"):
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
            ok = st.form_submit_button("Estimate response probability")
        if ok:
            row = pd.DataFrame([{c: vals.get(c, np.nan) for c in b["feature_columns"]}])[b["feature_columns"]]
            p = float(b["model"].predict_proba(row)[0, 1]); color = "#2a9d8f" if p >= .5 else "#e76f51"
            g = go.Figure(go.Indicator(mode="gauge+number", value=p*100, number={"suffix":"%"},
                title={"text":"Subscription probability"}, gauge={"axis":{"range":[0,100]},"bar":{"color":color}}))
            g.update_layout(height=300); st.plotly_chart(g, width="stretch")
            (st.success if p >= .5 else st.info)(f"{'Likely' if p>=.5 else 'Unlikely'} to subscribe ({p:.0%})")

with t4:
    q = st.text_input("Search", placeholder="e.g. management, success, cellular")
    v = f.copy()
    if q.strip(): v = v[v.apply(lambda s: s.astype(str).str.contains(q, case=False, na=False, regex=False)).any(axis=1)]
    st.write(f"Matching: **{len(v):,}**")
    st.dataframe(v.head(500), width="stretch", hide_index=True)
    st.download_button("Download (CSV)", v.to_csv(index=False).encode(), "campaign_contacts.csv", "text/csv")

st.divider(); st.caption("Marketing Campaign · scikit-learn · Plotly · Streamlit · dataset: UCI Bank Marketing.")
