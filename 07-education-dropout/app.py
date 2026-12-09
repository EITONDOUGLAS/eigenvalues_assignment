"""Student dropout dashboard. Run: streamlit run app.py"""
from pathlib import Path
import json, joblib
import numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go
import streamlit as st

BASE = Path(__file__).resolve().parent
st.set_page_config(page_title="Education Dropout", page_icon="🎓", layout="wide")
TARGET = "Target"

@st.cache_data
def load():
    df = pd.read_csv(BASE/"data"/"data.csv", sep=";")
    df.columns = [c.replace("\t", "").strip() for c in df.columns]
    return df
@st.cache_data
def scored():
    p = BASE/"data"/"scored_students.csv"; return pd.read_csv(p) if p.exists() else None
@st.cache_resource
def bundle():
    p = BASE/"models"/"dropout_bundle.joblib"; return joblib.load(p) if p.exists() else None
@st.cache_data
def metrics():
    p = BASE/"reports"/"metrics.json"; return json.loads(p.read_text()) if p.exists() else None

df, sc, b, m = load(), scored(), bundle(), metrics()
st.title("🎓 Student Dropout & Success Prediction")
st.caption("Early-warning analytics for 4,424 higher-education students (3-class outcome).")

with st.sidebar:
    st.header("Filters")
    courses = st.multiselect("Course", sorted(df["Course"].unique())[:40], default=[])
    gender = st.selectbox("Gender", ["All"] + sorted(df["Gender"].unique().tolist()))
    debtor = st.selectbox("Debtor", ["All", 0, 1])
    age = st.slider("Age at enrollment", int(df["Age at enrollment"].min()), int(df["Age at enrollment"].max()),
                    (int(df["Age at enrollment"].min()), int(df["Age at enrollment"].max())))
f = df[df["Age at enrollment"].between(*age)]
if courses: f = f[f["Course"].isin(courses)]
if gender != "All": f = f[f["Gender"] == gender]
if debtor != "All": f = f[f["Debtor"] == debtor]

k = st.columns(5)
k[0].metric("Students", f"{len(f):,}")
k[1].metric("Dropout rate", f"{100*(f[TARGET]=='Dropout').mean():.1f}%" if len(f) else "—")
k[2].metric("Graduates", f"{int((f[TARGET]=='Graduate').sum()):,}")
k[3].metric("Debtors", f"{100*f['Debtor'].mean():.0f}%" if len(f) else "—")
k[4].metric("Model macro-F1", f"{m['models'][m['selected_model']]['macro_f1']:.3f}" if m else "—")
st.divider()

t1, t2, t3, t4 = st.tabs(["Overview", "Risk factors", "Student predictor", "Explorer"])

COLORS = {"Dropout":"#d62828", "Enrolled":"#f4a261", "Graduate":"#2a9d8f"}

with t1:
    if len(f):
        c1, c2 = st.columns(2)
        with c1:
            g = f[TARGET].value_counts().reindex(["Dropout","Enrolled","Graduate"]).reset_index()
            g.columns = ["Outcome", "Students"]
            st.plotly_chart(px.pie(g, names="Outcome", values="Students", hole=.45, title="Outcome mix",
                                    color="Outcome", color_discrete_map=COLORS), width="stretch")
        with c2:
            st.plotly_chart(px.box(f, x=TARGET, y="Age at enrollment", color=TARGET, color_discrete_map=COLORS,
                                    title="Age at enrollment by outcome"), width="stretch")
        c3, c4 = st.columns(2)
        with c3:
            g = f.groupby("Gender")[TARGET].apply(lambda s: (s=="Dropout").mean()*100).reset_index(name="Dropout %")
            g["Gender"] = g["Gender"].map({0:"Female", 1:"Male"})
            st.plotly_chart(px.bar(g, x="Gender", y="Dropout %", color="Dropout %", color_continuous_scale="Reds"), width="stretch")
        with c4:
            g = f.groupby("Scholarship holder")[TARGET].apply(lambda s: (s=="Dropout").mean()*100).reset_index(name="Dropout %")
            g["Scholarship holder"] = g["Scholarship holder"].map({0:"No", 1:"Yes"})
            st.plotly_chart(px.bar(g, x="Scholarship holder", y="Dropout %", color="Dropout %", color_continuous_scale="Reds"), width="stretch")
    else:
        st.info("No students match filters.")

with t2:
    if len(f):
        c1, c2 = st.columns(2)
        with c1:
            p = BASE/"reports"/"fig_feature_importance.png"
            if p.exists(): st.image(str(p), caption="Dropout drivers", width="stretch")
        with c2:
            col = st.selectbox("Dropout rate by", ["Tuition fees up to date", "Debtor", "Scholarship holder",
                                                    "Gender", "Displaced", "Educational special needs", "International"])
            g = f.groupby(col)[TARGET].apply(lambda s: (s=="Dropout").mean()*100).reset_index(name="Dropout %")
            st.plotly_chart(px.bar(g, x=col, y="Dropout %", color="Dropout %", color_continuous_scale="Reds"), width="stretch")
        num = st.selectbox("Compare distribution", ["Curricular units 1st sem (approved)", "Curricular units 2nd sem (approved)",
                                                     "Curricular units 1st sem (grade)", "Admission grade", "Previous qualification (grade)"])
        st.plotly_chart(px.violin(f, x=TARGET, y=num, color=TARGET, box=True, color_discrete_map=COLORS,
                                   title=num), width="stretch")
    else:
        st.info("No students match filters.")

with t3:
    if b is None:
        st.warning("Run `python pipeline.py` first.")
    else:
        with st.form("student"):
            vals = {}; cols = st.columns(3); i = 0
            for c in b["feature_columns"]:
                with cols[i % 3]:
                    med = float(pd.to_numeric(df[c], errors="coerce").median())
                    lo, hi = float(pd.to_numeric(df[c], errors="coerce").min()), float(pd.to_numeric(df[c], errors="coerce").max())
                    vals[c] = st.number_input(c, min_value=lo, max_value=hi, value=med)
                i += 1
            ok = st.form_submit_button("Predict outcome")
        if ok:
            row = pd.DataFrame([{c: vals.get(c, np.nan) for c in b["feature_columns"]}])[b["feature_columns"]]
            proba = b["model"].predict_proba(row)[0]
            g = go.Figure(go.Bar(x=list(b["classes"]), y=proba*100, marker_color=[COLORS.get(c, "#457b9d") for c in b["classes"]],
                                 text=[f"{p:.0%}" for p in proba], textposition="outside"))
            g.update_layout(title="Predicted outcome probabilities", yaxis_title="Probability (%)", height=350)
            st.plotly_chart(g, width="stretch")
            pred = b["classes"][int(np.argmax(proba))]
            (st.error if pred == "Dropout" else st.success if pred == "Graduate" else st.warning)(
                f"Predicted: **{pred}** ({proba.max():.0%} confidence)")

with t4:
    if sc is not None:
        st.subheader("Highest predicted dropout risk")
        top = sc.sort_values("P(Dropout)", ascending=False).head(25)
        show = ["Course", "Age at enrollment", "Curricular units 2nd sem (approved)", "Tuition fees up to date",
                "Debtor", "Predicted", "P(Dropout)", "P(Graduate)"]
        st.dataframe(top[[c for c in show if c in top.columns]], width="stretch", hide_index=True)
    q = st.text_input("Search", placeholder="e.g. course code, predicted class")
    v = f.copy()
    if q.strip(): v = v[v.apply(lambda s: s.astype(str).str.contains(q, case=False, na=False, regex=False)).any(axis=1)]
    st.write(f"Matching: **{len(v):,}**")
    st.dataframe(v.head(500), width="stretch", hide_index=True)
    st.download_button("Download (CSV)", v.to_csv(index=False).encode(), "students.csv", "text/csv")

st.divider(); st.caption("Education Dropout · scikit-learn · Plotly · Streamlit · dataset: UCI Predict Students' Dropout and Academic Success.")
