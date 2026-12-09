# 🫀 Cardiovascular Disease Risk Analytics

An end-to-end data-analyst portfolio project: clean a real clinical dataset, surface the
risk factors that matter, compare models, and ship an interactive risk-calculator dashboard.

Built with **Python · pandas · scikit-learn · Plotly · Streamlit**.

> Educational analysis of a public dataset. **Not** a medical device or clinical advice.

---

## Why this project (healthcare sector)

Healthcare analytics is one of the highest-demand data-analyst domains, and this project
demonstrates the full workflow a hiring manager looks for:

- **Data quality judgement** — catching missing values that are disguised as valid numbers.
- **Clinical storytelling** — translating statistics into risk factors a clinician understands.
- **Modelling with the right metric** — ROC-AUC / recall for a screening problem, not just accuracy.
- **Deployment** — a working, filterable Streamlit app with a live prediction form.
- **Responsible framing** — calibration, explainability and a clear "not medical advice" boundary.

## Dataset

`data/heart.csv` — the public **Heart Failure Prediction** clinical dataset.

| | |
|---|---|
| Patients | 918 |
| Features | 11 (5 categorical, 6 numeric) |
| Target | `HeartDisease` (1 = disease present) |
| Prevalence | **55.3%** (508 / 410) |

Features: age, sex, chest-pain type, resting blood pressure, cholesterol, fasting blood
sugar, resting ECG, max heart rate, exercise-induced angina, ST depression (Oldpeak), ST slope.

### Data-quality finding

`Cholesterol = 0` is physiologically impossible. **172 rows (18.7%)** use `0` as a
missing-value code; `RestingBP = 0` affects 1 row. Both are converted to `NaN` and
median-imputed inside the model pipeline so the imputation is learned on training data only.

## Key findings

- **Sex:** men 63.2% vs women 25.9% disease prevalence.
- **Chest pain:** asymptomatic (`ASY`) patients have the highest rate (79.0%) vs `ATA` (13.9%).
- **Exercise angina:** 85.2% with vs 35.1% without.
- **ST slope:** Flat 82.8% · Down 77.8% · Up 19.7%.
- **Age:** 32.5% under 40 → 73.4% at 60–69.
- **Exercise capacity:** diseased patients reach a much lower max heart rate (128 vs 148 bpm)
  and have higher ST depression (1.3 vs 0.4).

Full write-up: [`reports/key_findings.md`](reports/key_findings.md).

## Model results

| Model | 5-fold CV ROC-AUC | Test ROC-AUC | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.922 | 0.933 | 0.886 | 0.886 | 0.912 | 0.899 |
| **Random Forest** ✅ | **0.932** | 0.930 | 0.886 | 0.872 | 0.931 | 0.900 |
| Histogram Gradient Boosting | 0.921 | 0.915 | 0.859 | 0.880 | 0.863 | 0.871 |

Random Forest is selected by cross-validated ROC-AUC. Confusion matrix on the held-out
20%: **68 TN · 14 FP · 7 FN · 95 TP** — recall of 0.93 means few diseased patients are missed,
which is the priority for a screening tool.

Top permutation-importance drivers: `ST_Slope`, `ChestPainType`, `Sex`, `ExerciseAngina`, `Oldpeak`.

## Project structure

```
cardiovascular-risk-analytics/
├── data/heart.csv              # raw clinical data
├── analysis.py                 # EDA -> reports/key_findings.md + figures
├── train_model.py              # CV, model selection, metrics, saved bundle + figures
├── app.py                      # Streamlit dashboard (5 tabs)
├── requirements.txt
├── models/
│   ├── model_bundle.joblib     # fitted pipeline + metadata
│   └── feature_importance.csv
└── reports/
    ├── key_findings.md
    ├── metrics.json
    └── *.png                   # EDA + model figures
```

## Quickstart

```bash
cd cardiovascular-risk-analytics
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python analysis.py       # regenerate EDA report + figures
python train_model.py    # retrain, evaluate, save model bundle
streamlit run app.py     # launch dashboard
```

The dashboard has five tabs: **Overview**, **Risk factors**, **Patient explorer**,
**Risk calculator**, and **Model performance**.

## Résumé bullets you can adapt

- Built an end-to-end cardiovascular risk analytics project on 918 patient records, uncovering
  a 63% vs 26% sex disparity and an 85% disease rate among patients with exercise-induced angina.
- Engineered a preprocessing pipeline that detected 172 cholesterol values mis-coded as zero,
  applied leakage-safe imputation, and compared three classifiers via 5-fold cross-validation.
- Achieved **0.93 ROC-AUC / 0.93 recall** with a tuned Random Forest and explained drivers using
  permutation importance.
- Deployed an interactive Streamlit dashboard with cohort filters, risk-factor exploration,
  CSV export, and a live patient risk calculator.

## Adapt the same template to other sectors

| Sector | Project | Public dataset |
|---|---|---|
| Healthcare (larger) | Chronic-disease risk (diabetes) | CDC BRFSS Diabetes Indicators (UCI) |
| Retail / e-commerce | RFM segmentation + churn | Online Retail II (UCI) |
| Telecom | Churn prediction | Telco Customer Churn (IBM/Kaggle) |
| HR / people | Attrition analysis | IBM HR Analytics Attrition |
| Finance | Fraud detection | Credit Card Fraud (ULB/Kaggle) |
| Marketing | Campaign conversion | Bank Marketing (UCI) |
| Energy | Consumption forecasting | Household Power Consumption (UCI) |
| Education | At-risk student detection | Student Performance (UCI) |
| Supply chain | Demand forecasting | Rossmann / Store Sales |

The reusable pattern is the same: **profile → clean → explain → model → ship**.

---

*Dataset: fedesoriano, "Heart Failure Prediction" (public, Kaggle/UCI-derived). For education only.*

## Visualization notebook

[`visualizations.ipynb`](visualizations.ipynb) is an **executed** notebook containing the full
chart gallery: missing-value heatmaps, distributions, correlation heatmaps, domain-specific
heatmaps, ROC/PR curves, calibration, confusion matrices and feature importance.

```bash
jupyter notebook visualizations.ipynb
```
