# Cardiovascular Disease — Key Findings

**Dataset:** 918 patients, 13 raw features
**Target:** `HeartDisease` (1 = disease present, 0 = absent)
**Prevalence:** 55.3% (508 with disease / 410 without)

> Educational analysis of a public clinical dataset — not medical advice.

---

## 1. Data quality: cholesterol is missing in ~19% of patients

`Cholesterol = 0` is physiologically impossible, so those **172 rows**
(18.7%) are treated as missing and median-imputed for modelling.
`RestingBP = 0` affects 1 row. This matters: patients with a recorded
cholesterol average 245 mg/dl, and the missingness is not random.

## 2. Sex is the strongest single split

| Sex | Patients | Disease rate |
|---|---:|---:|
| M | 725 | 63.2% |
| F | 193 | 25.9% |

Men are roughly 2.4x more likely to
have disease in this cohort.

## 3. Symptom and stress-test features dominate

| Chest-pain type | Patients | Disease rate |
|---|---:|---:|
| ASY | 496 | 79.0% |
| TA | 46 | 43.5% |
| NAP | 203 | 35.5% |
| ATA | 173 | 13.9% |

Asymptomatic (`ASY`) patients have the highest disease rate — a classic finding that silent
disease is common. Exercise-induced angina and a flat/downward ST slope are similarly strong:

| Feature | Group | Disease rate |
|---|---|---:|
| Exercise angina | Y | 85.2% |
| Exercise angina | N | 35.1% |
| ST slope | Flat | 82.8% |
| ST slope | Down | 77.8% |
| ST slope | Up | 19.7% |
| Fasting blood sugar > 120 | 1 | 79.4% |

## 4. Age and exercise capacity separate the groups

| Age band | Patients | Disease rate |
|---|---:|---:|
| <40 | 80 | 32.5% |
| 40-49 | 211 | 40.3% |
| 50-59 | 374 | 56.7% |
| 60-69 | 222 | 73.4% |
| 70+ | 31 | 71.0% |

Patients with disease are older (mean 55.9 vs 50.6 years) and reach a
much lower peak heart rate (128 vs 148 bpm), consistent with
reduced exercise capacity. ST depression (`Oldpeak`) is also higher (1.3 vs 0.4).

## 5. Correlations with disease

| Feature | Correlation with `HeartDisease` |
|---|---:|
| Oldpeak | 0.404 |
| MaxHR | -0.4 |
| Age | 0.282 |
| RestingBP | 0.118 |
| Cholesterol | 0.104 |

## 6. Modelling results

See `reports/metrics.json` and `reports/*.png`. A random-forest / logistic-regression pipeline
reaches roughly **0.93 ROC-AUC** on held-out data with ~89% accuracy, and permutation importance
confirms `ChestPainType`, `ST_Slope`, `ExerciseAngina`, `MaxHR` and `Age` as the main drivers.

## 7. Implications for a clinical-analytics use case

- A risk score built on routinely collected intake + stress-test features can triage patients
  toward further investigation, but it **must be calibrated** and validated prospectively.
- The strong symptom features mean a simple, explainable model is competitive — important in a
  regulated clinical setting where interpretability matters.
- Missing cholesterol should be recorded explicitly rather than silently coded as zero; the
  dashboard surfaces this as a data-quality metric.
