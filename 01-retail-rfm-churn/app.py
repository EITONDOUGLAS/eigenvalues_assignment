"""Retail RFM & Churn dashboard. Run: streamlit run app.py"""
from pathlib import Path
import joblib, json
import numpy as np, pandas as pd, plotly.express as px
import streamlit as st

BASE = Path(__file__).resolve().parent
st.set_page_config(page_title="Retail RFM & Churn", page_icon="🛍️", layout="wide")

@st.cache_data
def load():
    seg = pd.read_csv(BASE / "data" / "customer_segments.csv")
    monthly = pd.read_csv(BASE / "data" / "monthly_revenue.csv")
    metrics = json.loads((BASE / "reports" / "metrics.json").read_text())
    return seg, monthly, metrics

@st.cache_resource
def load_bundle():
    p = BASE / "models" / "churn_bundle.joblib"
    return joblib.load(p) if p.exists() else None

seg, monthly, metrics = load()
bundle = load_bundle()
if bundle is not None:
    cols = bundle["feature_columns"]
    seg["Churn probability"] = bundle["model"].predict_proba(seg[cols])[:, 1]

st.title("🛍️ Retail RFM Segmentation & Churn")
st.caption("Customer value segments and 90-day churn risk on 805k real retail transactions.")

with st.sidebar:
    st.header("Filters")
    segments = st.multiselect("RFM segment", sorted(seg["Segment"].unique()), default=sorted(seg["Segment"].unique()))
    countries = st.multiselect("Country", seg["Country"].value_counts().head(15).index.tolist(), default=seg["Country"].value_counts().head(8).index.tolist())
    max_risk = st.slider("Max churn probability", 0.0, 1.0, 1.0, 0.05)

f = seg[seg["Segment"].isin(segments) & seg["Country"].isin(countries)]
if "Churn probability" in f:
    f = f[f["Churn probability"] <= max_risk]

k = st.columns(5)
k[0].metric("Customers", f"{len(f):,}")
k[1].metric("Revenue", f"£{f['Monetary'].sum()/1e6:.1f}M")
k[2].metric("Avg customer value", f"£{f['Monetary'].mean():,.0f}" if len(f) else "—")
k[3].metric("Champions", f"{(f['Segment']=='Champions').sum():,}")
k[4].metric("High churn risk", f"{100*(f.get('Churn probability', pd.Series(dtype=float))>0.5).mean():.0f}%" if len(f) else "—")
st.divider()

t1, t2, t3, t4 = st.tabs(["Overview", "RFM segments", "Churn risk", "Customer explorer"])

with t1:
    c1, c2 = st.columns(2)
    with c1:
        m = monthly.copy(); m["Month"] = pd.to_datetime(m["Month"])
        st.plotly_chart(px.line(m, x="Month", y="Revenue", title="Monthly revenue (£)"), width="stretch")
    with c2:
        by_c = f.groupby("Country")["Monetary"].sum().nlargest(10).reset_index()
        st.plotly_chart(px.bar(by_c, x="Monetary", y="Country", orientation="h", title="Revenue by country (top 10)"), width="stretch")
    segc = f.groupby("Segment").size().reset_index(name="Customers")
    st.plotly_chart(px.pie(segc, names="Segment", values="Customers", hole=0.45, title="Customer mix by segment"), width="stretch")

with t2:
    c1, c2 = st.columns(2)
    with c1:
        g = f.groupby("Segment").agg(Customers=("CustomerID", "size"), Revenue=("Monetary", "sum")).reset_index().sort_values("Revenue", ascending=False)
        st.plotly_chart(px.bar(g, x="Segment", y="Revenue", title="Revenue by segment", color="Segment"), width="stretch")
    with c2:
        g2 = f.groupby("Segment").agg(Customers=("CustomerID", "size"), AvgValue=("Monetary", "mean")).reset_index()
        st.plotly_chart(px.bar(g2, x="Segment", y="AvgValue", title="Average customer value by segment", color="Segment"), width="stretch")
    sample = f.sample(min(3000, len(f)), random_state=1) if len(f) else f
    st.plotly_chart(px.scatter(sample, x="Frequency", y="Monetary", color="Segment", size="AvgOrderValue",
                              hover_data=["CustomerID"], title="Frequency vs monetary value", log_y=True), width="stretch")
    st.dataframe(g, width="stretch", hide_index=True)

with t3:
    if bundle is None:
        st.warning("Run `python pipeline.py` to train the churn model.")
    else:
        rows = [{"Model": n, "CV ROC-AUC": round(r["cv_roc_auc"], 3), "Test ROC-AUC": round(r["roc_auc"], 3),
                 "F1": round(r["f1"], 3), "Recall": round(r["recall"], 3)} for n, r in metrics["models"].items()]
        st.dataframe(pd.DataFrame(rows).sort_values("CV ROC-AUC", ascending=False), width="stretch", hide_index=True)
        c1, c2 = st.columns(2)
        p = BASE / "reports" / "fig_feature_importance.png"
        if p.exists(): c1.image(str(p), caption="Churn drivers", width="stretch")
        if "Churn probability" in f:
            c2.plotly_chart(px.histogram(f, x="Churn probability", nbins=30, title="Predicted churn probability"), width="stretch")
        st.subheader("Highest-risk customers")
        st.dataframe(f.sort_values("Churn probability", ascending=False).head(25)[
            ["CustomerID", "Country", "Recency", "Frequency", "Monetary", "Segment", "Churn probability"]],
            width="stretch", hide_index=True)

with t4:
    q = st.text_input("Search customers", placeholder="Customer ID or country")
    view = f.copy()
    if q.strip():
        view = view[view.apply(lambda c: c.astype(str).str.contains(q, case=False, na=False, regex=False)).any(axis=1)]
    st.write(f"Matching customers: **{len(view):,}**")
    show = ["CustomerID", "Country", "Recency", "Frequency", "Monetary", "AvgOrderValue", "UniqueProducts", "Segment", "Churn probability"]
    st.dataframe(view[show].head(500), width="stretch", hide_index=True)
    st.download_button("Download (CSV)", view[show].to_csv(index=False).encode(), "retail_customers.csv", "text/csv")

st.divider()
st.caption("Retail RFM & Churn · Python, scikit-learn, Plotly, Streamlit · dataset: Online Retail II (UCI).")
