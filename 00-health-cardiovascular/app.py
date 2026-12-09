"""
Cardiovascular Disease Risk Analytics — interactive Streamlit dashboard.

Run:
    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE = Path(__file__).resolve().parent
DATA_PATH = BASE / "data" / "heart.csv"
BUNDLE_PATH = BASE / "models" / "model_bundle.joblib"
METRICS_PATH = BASE / "reports" / "metrics.json"
TARGET = "HeartDisease"
DISEASE_COLOR = "#d62828"
HEALTHY_COLOR = "#2a9d8f"
SEQ = "Sunsetdark"
CATEGORIES = ["ChestPainType", "RestingECG", "ST_Slope", "ExerciseAngina", "Sex", "FastingBS"]
NUMERICS = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]

st.set_page_config(
    page_title="Cardiovascular Risk Analytics",
    page_icon="🫀",
    layout="wide",
)


# --------------------------------------------------------------------------- data
@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    for col in ("Cholesterol", "RestingBP"):
        df[col] = df[col].replace(0, np.nan)
    df["AgeBand"] = pd.cut(
        df["Age"], [0, 39, 49, 59, 69, 100],
        labels=["<40", "40-49", "50-59", "60-69", "70+"],
    )
    df["Diagnosis"] = df[TARGET].map({0: "No disease", 1: "Disease"})
    return df


@st.cache_resource
def load_bundle():
    if BUNDLE_PATH.exists():
        return joblib.load(BUNDLE_PATH)
    return None


@st.cache_data
def load_metrics():
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text())
    return None


df = load_data()
bundle = load_bundle()
metrics = load_metrics()


def rate_table(d: pd.DataFrame, col: str) -> pd.DataFrame:
    t = d.groupby(col, observed=True)[TARGET].agg(["mean", "size"]).reset_index()
    t["Disease rate (%)"] = (t["mean"] * 100).round(1)
    return t.rename(columns={"size": "Patients"})[[col, "Patients", "Disease rate (%)"]]


# ------------------------------------------------------------------------ header
st.title("🫀 Cardiovascular Disease Risk Analytics")
st.caption(
    "Exploratory analysis, risk-factor profiling and a machine-learning risk calculator "
    "built on a public clinical dataset."
)

# ------------------------------------------------------------------------ sidebar
st.sidebar.header("Cohort filters")
status = st.sidebar.radio("Diagnosis", ["All patients", "Disease", "No disease"])
sex = st.sidebar.multiselect("Sex", sorted(df["Sex"].unique()), default=sorted(df["Sex"].unique()))
chest = st.sidebar.multiselect("Chest-pain type", sorted(df["ChestPainType"].unique()), default=sorted(df["ChestPainType"].unique()))
age_range = st.sidebar.slider("Age range", int(df["Age"].min()), int(df["Age"].max()), (int(df["Age"].min()), int(df["Age"].max())))
angina = st.sidebar.selectbox("Exercise angina", ["Any", "Yes", "No"])

f = df[
    df["Sex"].isin(sex)
    & df["ChestPainType"].isin(chest)
    & df["Age"].between(*age_range)
].copy()
if status == "Disease":
    f = f[f[TARGET] == 1]
elif status == "No disease":
    f = f[f[TARGET] == 0]
if angina != "Any":
    f = f[f["ExerciseAngina"] == ("Y" if angina == "Yes" else "N")]

st.sidebar.caption(f"Showing **{len(f):,}** of {len(df):,} patients")

# ----------------------------------------------------------------------- KPI row
prev = f[TARGET].mean() * 100 if len(f) else 0
k = st.columns(5)
k[0].metric("Patients", f"{len(f):,}")
k[1].metric("Disease prevalence", f"{prev:.1f}%")
k[2].metric("Mean age", f"{f['Age'].mean():.0f} yrs" if len(f) else "—")
k[3].metric("Mean max heart rate", f"{f['MaxHR'].mean():.0f} bpm" if len(f) else "—")
k[4].metric("Male share", f"{100 * (f['Sex'] == 'M').mean():.0f}%" if len(f) else "—")

st.divider()

# --------------------------------------------------------------------------- tabs
tab_overview, tab_risk, tab_explore, tab_predict, tab_model = st.tabs(
    ["Overview", "Risk factors", "Patient explorer", "Risk calculator", "Model performance"]
)

# --------------------------------------------------------------------- overview
with tab_overview:
    if len(f) == 0:
        st.info("No patients match the current filters.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            counts = f["Diagnosis"].value_counts().reset_index()
            counts.columns = ["Diagnosis", "Patients"]
            fig = px.pie(
                counts, names="Diagnosis", values="Patients", hole=0.45,
                color="Diagnosis",
                color_discrete_map={"No disease": HEALTHY_COLOR, "Disease": DISEASE_COLOR},
                title="Diagnosis mix",
            )
            st.plotly_chart(fig, width="stretch")
        with c2:
            t = rate_table(f, "Sex")
            fig = px.bar(
                t, x="Sex", y="Disease rate (%)", text="Disease rate (%)",
                color="Sex", title="Disease rate by sex",
                color_discrete_sequence=[disease_color for disease_color in (DISEASE_COLOR, HEALTHY_COLOR)],
            )
            fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig.update_yaxes(range=[0, 100])
            st.plotly_chart(fig, width="stretch")

        c3, c4 = st.columns(2)
        with c3:
            fig = px.histogram(
                f, x="Age", color="Diagnosis",
                nbins=25, barmode="overlay", opacity=0.75,
                title="Age distribution by diagnosis",
                color_discrete_map={"No disease": HEALTHY_COLOR, "Disease": DISEASE_COLOR},
            )
            st.plotly_chart(fig, width="stretch")
        with c4:
            t = rate_table(f, "ChestPainType").sort_values("Disease rate (%)", ascending=False)
            fig = px.bar(
                t, x="ChestPainType", y="Disease rate (%)", text="Disease rate (%)",
                title="Disease rate by chest-pain type", color="Disease rate (%)",
                color_continuous_scale="Reds",
            )
            fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig.update_yaxes(range=[0, 100])
            st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------- risk factors
with tab_risk:
    if len(f) == 0:
        st.info("No patients match the current filters.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            cat = st.selectbox("Categorical risk factor", CATEGORIES, index=0)
            t = rate_table(f, cat).sort_values("Disease rate (%)", ascending=False)
            fig = px.bar(
                t, x=cat, y="Disease rate (%)", text="Disease rate (%)",
                color="Disease rate (%)", color_continuous_scale="Reds",
                title=f"Disease rate by {cat}",
            )
            fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig.update_yaxes(range=[0, 100])
            st.plotly_chart(fig, width="stretch")
        with c2:
            num = st.selectbox("Numeric measurement", NUMERICS, index=3)
            fig = px.box(
                f, x="Diagnosis", y=num,
                color="Diagnosis",
                color_discrete_map={"No disease": HEALTHY_COLOR, "Disease": DISEASE_COLOR},
                title=f"{num} by diagnosis", labels={"x": "Diagnosis"},
            )
            st.plotly_chart(fig, width="stretch")

        corr = f[NUMERICS + [TARGET]].corr()
        fig = px.imshow(
            corr, text_auto=".2f", color_continuous_scale="RdBu", zmin=-1, zmax=1,
            title="Correlation matrix (clinical measurements)",
        )
        st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------- explorer
with tab_explore:
    search = st.text_input("Search patients", placeholder="e.g. a chest-pain type or value")
    view = f.copy()
    if search.strip():
        mask = view.apply(
            lambda s: s.astype(str).str.contains(search, case=False, na=False, regex=False)
        ).any(axis=1)
        view = view[mask]
    st.write(f"Matching patients: **{len(view):,}**")
    show_cols = ["Age", "Sex", "ChestPainType", "RestingBP", "Cholesterol",
                 "FastingBS", "RestingECG", "MaxHR", "ExerciseAngina",
                 "Oldpeak", "ST_Slope", TARGET]
    st.dataframe(view[show_cols].head(500), width="stretch", hide_index=True)
    st.download_button(
        "Download filtered patients (CSV)",
        data=view[show_cols].to_csv(index=False).encode("utf-8"),
        file_name="filtered_patients.csv",
        mime="text/csv",
    )

# ------------------------------------------------------------------- prediction
with tab_predict:
    st.subheader("Estimate cardiovascular disease risk")
    st.caption("Educational tool on a public dataset — **not** a medical device or clinical advice.")

    if bundle is None:
        st.warning("No trained model found. Run `python train_model.py` first.")
    else:
        feature_columns = bundle["feature_columns"]
        num_features = bundle["numerical_features"]
        cat_features = bundle["categorical_features"]

        with st.form("risk_form"):
            c1, c2, c3 = st.columns(3)
            values = {}
            with c1:
                values["Age"] = st.number_input("Age (years)", 18, 100, 54)
                values["Sex"] = st.selectbox("Sex", ["M", "F"])
                values["ChestPainType"] = st.selectbox("Chest-pain type", ["ASY", "ATA", "NAP", "TA"])
                values["RestingBP"] = st.number_input("Resting blood pressure (mm Hg)", 80, 220, 130)
            with c2:
                chol_unknown = st.checkbox("Cholesterol unknown", value=False)
                values["Cholesterol"] = st.number_input(
                    "Cholesterol (mg/dl)", 80, 600, 220, disabled=chol_unknown
                )
                values["FastingBS"] = st.selectbox("Fasting blood sugar > 120 mg/dl", [0, 1])
                values["RestingECG"] = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
            with c3:
                values["MaxHR"] = st.number_input("Max heart rate achieved (bpm)", 60, 220, 140)
                values["ExerciseAngina"] = st.selectbox("Exercise-induced angina", ["N", "Y"])
                values["Oldpeak"] = st.number_input("ST depression (Oldpeak)", -3.0, 7.0, 0.5, step=0.1)
                values["ST_Slope"] = st.selectbox("ST-slope pattern", ["Up", "Flat", "Down"])

            submitted = st.form_submit_button("Estimate risk")

        if submitted:
            if chol_unknown:
                values["Cholesterol"] = np.nan

            row = pd.DataFrame([{c: values.get(c, np.nan) for c in feature_columns}])[feature_columns]
            prob = float(bundle["model"].predict_proba(row)[0, 1])
            pct = prob * 100

            if prob < 0.33:
                band, color = "Low risk", HEALTHY_COLOR
            elif prob < 0.66:
                band, color = "Moderate risk", "#f4a261"
            else:
                band, color = "High risk", DISEASE_COLOR

            g1, g2 = st.columns([1.3, 1])
            with g1:
                gauge = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=pct,
                        number={"suffix": "%", "font": {"size": 40}},
                        title={"text": "Estimated disease probability"},
                        gauge={
                            "axis": {"range": [0, 100]},
                            "bar": {"color": color},
                            "steps": [
                                {"range": [0, 33], "color": "#e8f5e9"},
                                {"range": [33, 66], "color": "#fff3cd"},
                                {"range": [66, 100], "color": "#fdecea"},
                            ],
                        },
                    )
                )
                gauge.update_layout(height=320)
                st.plotly_chart(gauge, width="stretch")
            with g2:
                st.markdown(f"### {band}")
                st.write(f"Model: **{bundle['model_name']}**")
                st.write(f"Decision threshold: **{bundle['threshold']:.0%}**")
                st.write(
                    "Risk bands: <33% low · 33–66% moderate · >66% high. "
                    "Use this as a discussion aid, not a diagnosis."
                )

            entered = row.T.reset_index()
            entered.columns = ["Feature", "Entered value"]

            def fmt(v):
                if pd.isna(v):
                    return "Unknown"
                if isinstance(v, (int, float, np.integer, np.floating)):
                    return f"{v:g}"
                return str(v)

            entered["Entered value"] = entered["Entered value"].map(fmt)
            st.dataframe(entered, width="stretch", hide_index=True)

# ----------------------------------------------------------------------- model
with tab_model:
    if metrics is None:
        st.info("No metrics found. Run `python train_model.py` to generate model results.")
    else:
        st.subheader(f"Selected model: {metrics['selected_model']}")
        rows = []
        for name, r in metrics["models"].items():
            rows.append(
                {
                    "Model": name,
                    "CV ROC-AUC": round(r["cv_roc_auc_mean"], 3),
                    "Test ROC-AUC": round(r["test"]["roc_auc"], 3),
                    "Accuracy": round(r["test"]["accuracy"], 3),
                    "Precision": round(r["test"]["precision"], 3),
                    "Recall": round(r["test"]["recall"], 3),
                    "F1": round(r["test"]["f1"], 3),
                }
            )
        st.dataframe(pd.DataFrame(rows).sort_values("CV ROC-AUC", ascending=False),
                     width="stretch", hide_index=True)

        cols = st.columns(2)
        for col, fname, caption in zip(
            cols * 2,
            ["model_comparison.png", "roc_curve.png", "confusion_matrix.png", "feature_importance.png"],
            ["Model comparison", "ROC curve (test set)", "Confusion matrix", "Feature importance"],
        ):
            path = BASE / "reports" / fname
            if path.exists():
                col.image(str(path), caption=caption, width="stretch")

        ds = metrics["dataset"]
        st.caption(
            f"Dataset: {ds['patients']:,} patients · prevalence {ds['prevalence']:.1%} · "
            f"{ds['missing_cholesterol']} missing cholesterol values · target `{ds['target']}`"
        )

st.divider()
st.caption(
    "Cardiovascular Risk Analytics · Python, scikit-learn, Plotly & Streamlit · "
    "Educational use only, not for clinical decision-making."
)
