"""Retail demand forecasting dashboard. Run: streamlit run app.py"""
from pathlib import Path
import json, joblib
import numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go
import streamlit as st

BASE = Path(__file__).resolve().parent
st.set_page_config(page_title="Supply Chain Demand", page_icon="📦", layout="wide")

@st.cache_data
def load():
    daily = pd.read_csv(BASE/"data"/"daily_total.csv", parse_dates=["Date"])
    stores = pd.read_csv(BASE/"data"/"store_summary.csv")
    fc = pd.read_csv(BASE/"data"/"forecast.csv", parse_dates=["Date"])
    m = json.loads((BASE/"reports"/"metrics.json").read_text())
    return daily, stores, fc, m
@st.cache_resource
def bundle():
    p = BASE/"models"/"demand_bundle.joblib"; return joblib.load(p) if p.exists() else None

daily, stores, fc, m = load(); b = bundle()
st.title("📦 Retail Store Demand Forecasting")
st.caption("Daily sales forecasting across 1,115 stores and 1.02M store-days (Rossmann).")

with st.sidebar:
    st.header("Filters")
    y0, y1 = int(daily["Date"].dt.year.min()), int(daily["Date"].dt.year.max())
    years = st.slider("Years", y0, y1, (y0, y1))
    promo = st.selectbox("Promotion", ["All", "Promo only", "No promo"])
view = daily[(daily["Date"].dt.year >= years[0]) & (daily["Date"].dt.year <= years[1])]
if promo != "All":
    view = view[view["PromoShare"] > .5] if promo == "Promo only" else view[view["PromoShare"] <= .5]

k = st.columns(5)
k[0].metric("Stores", f"{m['dataset']['stores']:,}")
k[1].metric("Total sales", f"€{m['dataset']['total_sales']/1e9:.2f}bn")
k[2].metric("Avg store-day", f"€{m['dataset']['avg_daily_store_sales']:,.0f}")
k[3].metric("Forecast MAE", f"€{m['models'][m['selected_model']]['mae']:,.0f}")
k[4].metric("WAPE", f"{m['models'][m['selected_model']]['wape']:.1%}")
st.divider()

t1, t2, t3, t4 = st.tabs(["Overview", "Store performance", "Forecast", "Sales simulator"])

with t1:
    st.plotly_chart(px.line(view, x="Date", y="Sales", title="Total daily sales (all stores)"), width="stretch")
    c1, c2 = st.columns(2)
    with c1:
        mm = view.assign(Month=view["Date"].dt.to_period("M").dt.to_timestamp()).groupby("Month")["Sales"].mean().reset_index()
        st.plotly_chart(px.bar(mm, x="Month", y="Sales", title="Average daily sales by month"), width="stretch")
    with c2:
        dow = view.assign(dow=view["Date"].dt.dayofweek + 1).groupby("dow")["Sales"].mean().reset_index()
        st.plotly_chart(px.bar(dow, x="dow", y="Sales", title="Average sales by day of week (1=Mon)"), width="stretch")
    p = BASE/"reports"/"fig_promo.png"
    if p.exists(): st.image(str(p), caption="Average sales: promo vs no promo", width=520)

with t2:
    top = st.slider("Show top N stores", 5, 50, 15)
    rank = stores.sort_values("TotalSales", ascending=False)
    st.plotly_chart(px.bar(rank.head(top), x="Store", y="TotalSales", title=f"Top {top} stores by total sales",
                           color="TotalSales", color_continuous_scale="Teal"), width="stretch")
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(px.scatter(stores, x="AvgCustomers", y="AvgDailySales", size="TotalSales", hover_data=["Store"],
                                    title="Customers vs sales per store", log_x=True), width="stretch")
    with c2:
        st.plotly_chart(px.histogram(stores, x="AvgDailySales", nbins=40, title="Distribution of average daily sales"), width="stretch")
    st.dataframe(rank.head(100), width="stretch", hide_index=True)

with t3:
    c1, c2 = st.columns([3, 1])
    with c1:
        st.plotly_chart(px.line(fc, x="Date", y=["Actual", "Predicted"], title=f"Hold-out: actual vs predicted daily sales ({m['selected_model']})",
                                 labels={"value":"Sales (€)", "variable":"Series"}), width="stretch")
    with c2:
        rows = [{"Model": n, "MAE": round(r["mae"]), "RMSE": round(r["rmse"]), "R²": round(r["r2"], 3), "WAPE": f"{r['wape']:.1%}"}
                for n, r in m["models"].items()]
        st.dataframe(pd.DataFrame(rows).sort_values("MAE"), width="stretch", hide_index=True)
        p = BASE/"reports"/"fig_feature_importance.png"
        if p.exists(): st.image(str(p), caption="Demand drivers", width="stretch")
    err = fc["Predicted"] - fc["Actual"]
    st.plotly_chart(px.histogram(x=err, nbins=40, title="Daily forecast error (€, aggregate)"), width="stretch")

with t4:
    if b is None:
        st.warning("Run `python pipeline.py` first.")
    else:
        with st.form("sim"):
            c1, c2, c3 = st.columns(3)
            with c1:
                store = st.selectbox("Store", sorted(b["store_stats"].keys(), key=lambda s: int(s)))
                date = st.date_input("Date", pd.Timestamp("2015-08-01").date())
            with c2:
                promo_in = st.selectbox("Promotion", [0, 1], format_func=lambda v: "Yes" if v else "No")
                state_h = st.selectbox("State holiday", [0, 1], format_func=lambda v: "Yes" if v else "No")
            with c3:
                school_h = st.selectbox("School holiday", [0, 1], format_func=lambda v: "Yes" if v else "No")
            ok = st.form_submit_button("Forecast sales")
        if ok:
            d = pd.Timestamp(date)
            stats = b["store_stats"].get(int(store)) or b["store_stats"].get(str(store))
            row = pd.DataFrame([{ "Store": int(store), "DayOfWeek": d.dayofweek + 1, "Month": d.month, "Day": d.day,
                "DayOfYear": d.dayofyear, "WeekOfYear": int(d.isocalendar().week), "IsWeekend": int(d.dayofweek >= 5),
                "IsSunday": int(d.dayofweek == 6), "Promo": promo_in, "StateHolidayFlag": state_h,
                "SchoolHoliday": school_h, "store_mean_sales": stats["store_mean_sales"],
                "store_mean_customers": stats["store_mean_customers"], "store_promo_share": stats["store_promo_share"]}])[b["feature_columns"]]
            pred = float(b["model"].predict(row)[0])
            avg = stats["store_mean_sales"]
            g = go.Figure(go.Indicator(mode="gauge+number", value=pred,
                title={"text":"Predicted daily sales (€)"}, number={"prefix":"€", "valueformat":",.0f"},
                gauge={"axis":{"range":[0, max(avg*2.5, pred*1.3)]}, "bar":{"color":"#2a9d8f"}}))
            g.update_layout(height=320); st.plotly_chart(g, width="stretch")
            delta = (pred / avg - 1) * 100
            (st.success if delta >= 0 else st.info)(f"Store {store} on {d.date()}: **€{pred:,.0f}** forecast ({delta:+.0f}% vs its average).")

st.divider(); st.caption("Supply Chain Demand · scikit-learn · Plotly · Streamlit · dataset: Rossmann Store Sales.")
