"""Energy consumption dashboard. Run: streamlit run app.py"""
from pathlib import Path
import json
import numpy as np, pandas as pd, plotly.express as px
import streamlit as st

BASE = Path(__file__).resolve().parent
st.set_page_config(page_title="Energy Consumption", page_icon="⚡", layout="wide")

@st.cache_data
def load():
    daily = pd.read_csv(BASE/"data"/"daily.csv", parse_dates=["dt"]).set_index("dt")
    hourly = pd.read_parquet(BASE/"data"/"hourly.parquet")
    fc = pd.read_csv(BASE/"data"/"forecast.csv", parse_dates=["date"])
    metrics = json.loads((BASE/"reports"/"metrics.json").read_text())
    return daily, hourly, fc, metrics

daily, hourly, fc, m = load()
st.title("⚡ Household Energy Consumption")
st.caption("Five years of minute-level smart-meter data — consumption patterns and a next-day forecast.")

with st.sidebar:
    st.header("Filters")
    y0, y1 = int(daily.index.min().year), int(daily.index.max().year)
    years = st.slider("Years", y0, y1, (y0, y1))
    view = daily[(daily.index.year >= years[0]) & (daily.index.year <= years[1])]
    st.metric("Days selected", f"{len(view):,}")

k = st.columns(5)
k[0].metric("Total energy", f"{view['kWh'].sum():,.0f} kWh")
k[1].metric("Avg per day", f"{view['kWh'].mean():.2f} kWh")
k[2].metric("Peak day", f"{view['kWh'].max():.2f} kWh")
k[3].metric("Forecast MAE", f"{m['models'][m['selected_model']]['mae']:.2f} kWh")
k[4].metric("Best model", m["selected_model"])
st.divider()

t1, t2, t3, t4 = st.tabs(["Trends", "Daily profile", "Forecast", "Breakdown"])

with t1:
    st.plotly_chart(px.line(view.reset_index(), x="dt", y="kWh", title="Daily consumption (kWh)"), width="stretch")
    c1, c2 = st.columns(2)
    with c1:
        mm = view["kWh"].resample("ME").mean().reset_index()
        st.plotly_chart(px.bar(mm, x="dt", y="kWh", title="Monthly average (kWh/day)"), width="stretch")
    with c2:
        dow = view.assign(dow=view.index.day_name()).groupby("dow")["kWh"].mean().reindex(
            ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]).reset_index()
        st.plotly_chart(px.bar(dow, x="dow", y="kWh", title="Average by weekday"), width="stretch")

with t2:
    h = hourly[(hourly.index.year >= years[0]) & (hourly.index.year <= years[1])].copy()
    h["hour"] = h.index.hour; h["month"] = h.index.month
    prof = h.groupby("hour")["kWh"].mean().reset_index()
    st.plotly_chart(px.line(prof, x="hour", y="kWh", markers=True, title="Average consumption by hour"), width="stretch")
    c1, c2 = st.columns(2)
    with c1:
        hm = h.groupby(["month", "hour"])["kWh"].mean().reset_index()
        st.plotly_chart(px.density_heatmap(hm, x="hour", y="month", z="kWh", histfunc="avg",
                                            title="Heatmap: hour × month", color_continuous_scale="Inferno"), width="stretch")
    with c2:
        weekday = h.assign(kind=np.where(h.index.dayofweek >= 5, "Weekend", "Weekday"))
        g = weekday.groupby(["kind", "hour"])["kWh"].mean().reset_index()
        st.plotly_chart(px.line(g, x="hour", y="kWh", color="kind", title="Weekday vs weekend profile"), width="stretch")

with t3:
    c1, c2 = st.columns([3, 1])
    with c1:
        st.plotly_chart(px.line(fc, x="date", y=["actual", "predicted"],
                                 title=f"Hold-out period — actual vs {m['selected_model']} forecast",
                                 labels={"value":"kWh", "variable":"Series"}), width="stretch")
    with c2:
        rows = [{"Model": n, "MAE": round(r["mae"], 3), "RMSE": round(r["rmse"], 3), "R²": round(r["r2"], 3)}
                for n, r in m["models"].items()]
        st.dataframe(pd.DataFrame(rows).sort_values("MAE"), width="stretch", hide_index=True)
        p = BASE/"reports"/"fig_feature_importance.png"
        if p.exists(): st.image(str(p), caption="Forecast drivers", width="stretch")
    err = (fc["predicted"] - fc["actual"])
    st.plotly_chart(px.histogram(x=err, nbins=40, title="Forecast error distribution (kWh)"), width="stretch")

with t4:
    comp = view[["Sub_metering_1", "Sub_metering_2", "Sub_metering_3", "Other_kWh"]].copy()
    comp.columns = ["Kitchen", "Laundry", "Water heater / AC", "Other"]
    totals = comp.sum().reset_index(); totals.columns = ["Appliance", "kWh"]
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(px.pie(totals, names="Appliance", values="kWh", hole=.45, title="Energy split by meter"), width="stretch")
    with c2:
        monthly = comp.resample("ME").sum().reset_index()
        long = monthly.melt(id_vars="dt", var_name="Appliance", value_name="kWh")
        st.plotly_chart(px.area(long, x="dt", y="kWh", color="Appliance", title="Monthly energy by appliance"), width="stretch")

st.divider(); st.caption("Energy Consumption · scikit-learn · Plotly · Streamlit · dataset: UCI Individual Household Electric Power Consumption.")
