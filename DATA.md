# Data & model downloads

The nine projects share ~390 MB of raw/derived datasets plus one 598 MB model bundle.
GitHub rejects individual files over 100 MB, so these files are **not committed**. They are
published as **GitHub Release assets** on
[`EITONDOUGLAS/eigenvalues_assignment`](https://github.com/EITONDOUGLAS/eigenvalues_assignment/releases/tag/v1.0-data)
(tag **`v1.0-data`**).

## What lives in the release

| Asset | Restores to | Size (approx) |
|---|---|---|
| `data-00-health.zip` | `00-health-cardiovascular/data/` | 36 KB |
| `data-01-retail.zip` | `01-retail-rfm-churn/data/` | 44 MB |
| `data-02-telecom.zip` | `02-telecom-churn/data/` | 1 MB |
| `data-03-hr.zip` | `03-hr-attrition/data/` | 223 KB |
| `data-04-fraud.zip` | `04-finance-fraud/data/` | 173 MB |
| `data-05-marketing.zip` | `05-marketing-campaign/data/` | 5.8 MB |
| `data-06-energy.zip` | `06-energy-consumption/data/` | 129 MB |
| `data-07-education.zip` | `07-education-dropout/data/` | 1.4 MB |
| `data-08-supplychain.zip` | `08-supplychain-demand/data/` | 37 MB |
| `demand_bundle.joblib` | `08-supplychain-demand/models/` | 598 MB |

## Restore everything (recommended)

From the repository root:

```bash
bash tools/restore_data.sh
```

The script reads `REPO` and `TAG` at the top of the file, downloads each asset with `curl`
and unzips it into the correct project folder.

## Restore manually

Download the assets from the **Releases** page of this repository, then:

```bash
unzip data-04-fraud.zip -d 04-finance-fraud/        # produces 04-finance-fraud/data/
mv demand_bundle.joblib 08-supplychain-demand/models/
```

## Without the release (original sources)

Every dataset is public; you can also fetch the originals and place them in the matching
`data/` folder using the exact filenames shown in each project README:

| Project | Original source |
|---|---|
| 00 Health | Kaggle — Heart Failure Prediction (918 rows) |
| 01 Retail | UCI — Online Retail II |
| 02 Telecom | Kaggle — Telco Customer Churn |
| 03 HR | Kaggle / IBM — HR Analytics Employee Attrition |
| 04 Fraud | Kaggle — Credit Card Fraud Detection |
| 05 Marketing | UCI — Bank Marketing |
| 06 Energy | UCI — Individual Household Electric Power Consumption |
| 07 Education | UCI — Predict Students' Dropout and Academic Success |
| 08 Supply chain | Kaggle — Rossmann Store Sales |

The derived files (`customer_segments.csv`, `test_scored.csv`, `hourly.parquet`,
`forecast.csv`, `scored_students.csv`, `daily_total.csv`, `store_summary.csv`) are produced by
each project's `pipeline.py` (or `analysis.py` + `train_model.py` for Health), so they can be
regenerated instead of downloaded.
