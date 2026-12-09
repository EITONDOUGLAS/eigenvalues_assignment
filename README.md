# 📊 Data Analytics Portfolio

Nine end-to-end data-analytics projects spanning **healthcare, retail, telecom, HR, finance,
marketing, energy, education and supply chain**. Each folder is a self-contained project with
real data, a reproducible pipeline, a trained model, reports and an interactive Streamlit dashboard.

> Every model is trained from scratch by its own `pipeline.py`; every dashboard runs standalone.

> **Repository:** [`EITONDOUGLAS/eigenvalues_assignment`](https://github.com/EITONDOUGLAS/eigenvalues_assignment/tree/project)
> on the **`project`** branch. The `main` and `loan` branches hold a separate loan project and
> are intentionally left untouched.

```bash
git clone -b project git@github.com:EITONDOUGLAS/eigenvalues_assignment.git
cd eigenvalues_assignment
```

---

## Projects

| # | Project | Sector | Question | Data | Best model | Headline result |
|---|---------|--------|----------|------|------------|-----------------|
| 00 | [Health: Cardiovascular Risk](00-health-cardiovascular) | Healthcare | Predict heart disease from clinical measurements | 918 patients · 11 features | Random Forest | ROC-AUC **0.930**, recall **0.93** |
| 01 | [Retail RFM & Churn](01-retail-rfm-churn) | Retail | Segment customers and predict 90-day churn | 805,549 transactions · 5,878 customers | Random Forest | Churn ROC-AUC **0.815** |
| 02 | [Telecom Churn](02-telecom-churn) | Telecom | Who will cancel, and why? | 7,043 customers · 21 features | Logistic Regression | ROC-AUC **0.841** |
| 03 | [HR Attrition](03-hr-attrition) | Human Resources | Which employees are likely to leave? | 1,470 employees · 35 features | Logistic Regression | ROC-AUC **0.810** |
| 04 | [Fraud Detection](04-finance-fraud) | Finance | Flag fraudulent card transactions under 0.17% prevalence | 284,807 transactions · 492 frauds | Random Forest | PR-AUC **0.860**, recall 77.6% @0.5 |
| 05 | [Marketing Campaign](05-marketing-campaign) | Marketing | Who will subscribe to a term deposit? | 45,211 contacts | HistGradientBoosting | ROC-AUC **0.932** |
| 06 | [Energy Consumption](06-energy-consumption) | Energy | Forecast next-day household demand | 34,168 hourly records · 1,442 days | Random Forest | MAE **4.27 kWh**, R² 0.41 |
| 07 | [Education Dropout](07-education-dropout) | Education | Predict Dropout / Enrolled / Graduate | 4,424 students · 36 features | HistGradientBoosting | Macro-F1 **0.712**, accuracy 0.77 |
| 08 | [Supply Chain Demand](08-supplychain-demand) | Supply Chain | Forecast daily sales per store | 844k open store-days · 1,115 stores | Random Forest | MAE **€711**, WAPE **10.1%** |

---

## Folder structure

Every project follows the same layout:

```
<project>/
├── data/                 raw dataset (and generated scored/aggregated files)
├── models/               trained model bundle (.joblib) + feature importance
├── reports/              metrics.json, key_findings.md, figures (.png)
├── pipeline.py           cleaning → feature engineering → training → reports
├── app.py                Streamlit dashboard
├── visualizations.ipynb  executed EDA + model-diagnostics gallery
├── README.md             project-specific documentation
└── requirements.txt      dependencies
```

The health project uses `analysis.py` + `train_model.py` instead of a single `pipeline.py`.

## Run any project

```bash
cd 04-finance-fraud
pip install -r requirements.txt
python pipeline.py        # regenerate model + reports from the raw data
streamlit run app.py      # open the dashboard
```

## Clone and restore the data

The code, notebooks, reports and trained models are committed directly. The **raw datasets
(~390 MB) and the 598 MB supply-chain model** exceed GitHub's per-file limit, so they ship as
**Release assets**. After cloning:

```bash
bash tools/restore_data.sh     # downloads and unpacks every dataset from the latest data release
```

See [`DATA.md`](DATA.md) for the asset list, manual restore steps, and original data sources.
If you prefer to regenerate rather than download, run each project's `pipeline.py`.

## What each project demonstrates

- **Health** — clinical EDA, missing-value handling (`Cholesterol = 0` → NaN), model comparison,
  recall-focused evaluation, live patient-risk form.
- **Retail** — transaction cleaning, leakage-safe RFM churn labels, customer segmentation,
  revenue analytics, risk-ranked customer explorer.
- **Telecom** — churn drivers, contract/tenure effects, revenue-at-risk, live churn calculator.
- **HR** — attrition drivers (overtime, role, marital status), team exposure, risk calculator.
- **Finance** — severe class imbalance, **PR-AUC** not accuracy, precision/recall threshold simulator,
  suspicious-transaction queue.
- **Marketing** — campaign response drivers, seasonality, response calculator, contact explorer.
- **Energy** — time-series resampling, lag/rolling features, strictly future hold-out,
  hour×month heatmaps, next-day forecast.
- **Education** — 3-class modelling with macro-F1, early-warning risk list, student predictor.
- **Supply chain** — per-store demand forecasting, leakage-safe store encodings, WAPE evaluation,
  store rankings, sales simulator.

## Visualization notebooks

Every project contains an **executed** `visualizations.ipynb` with the full chart gallery —
**137 figures in total, 13–17 per project**:

- Missing-value pattern heatmaps and missing counts
- Target balance (counts + share) and distribution plots
- Numeric histograms and categorical breakdowns
- Correlation heatmaps (numeric features + target)
- Domain heatmaps (e.g. contract × internet churn, department × overtime, month × job response, age × chest-pain risk, month × weekday sales, hour × month energy)
- ROC and precision–recall curves, calibration curves, threshold trade-offs
- Confusion-matrix heatmaps (binary and multiclass)
- Feature-importance bars and regression residual diagnostics

Shared plotting code lives in [`viz_helpers.py`](viz_helpers.py); the notebooks add the portfolio
root to `sys.path`, so run them from inside their project folder:

```bash
pip install jupyter seaborn
jupyter notebook visualizations.ipynb
```

## Data sources

| Project | Dataset | Source |
|---|---|---|
| 00 | Heart Failure Prediction | Local `heart.csv` (public Kaggle-style dataset) |
| 01 | Online Retail II | UCI Machine Learning Repository |
| 02 | Telco Customer Churn | IBM public sample |
| 03 | HR Analytics Employee Attrition | IBM public sample |
| 04 | Credit Card Fraud Detection | Université Libre de Bruxelles |
| 05 | Bank Marketing | UCI Machine Learning Repository |
| 06 | Individual Household Electric Power Consumption | UCI Machine Learning Repository |
| 07 | Predict Students' Dropout and Academic Success | UCI Machine Learning Repository |
| 08 | Rossmann Store Sales | Public Kaggle competition data mirror |

## Tooling

Python · pandas · NumPy · scikit-learn · Plotly · Streamlit · Matplotlib · joblib

## Verification

- All nine pipelines run end-to-end and write `reports/metrics.json`, figures and model bundles.
- All nine dashboards were smoke-tested with `streamlit.testing.v1.AppTest` (0 exceptions),
  including form submissions for the prediction/simulator tabs.
- All nine visualization notebooks were executed with `jupyter nbconvert`: **137 embedded
  figures, 0 error outputs**.
