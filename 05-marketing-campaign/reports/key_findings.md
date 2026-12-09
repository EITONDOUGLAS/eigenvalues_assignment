# Bank Marketing Campaign — Key Findings

- **45,211 telemarketing contacts**, **11.7%** subscribed to a term deposit (5289 yes).
- Best model: **Histogram Gradient Boosting** (CV ROC-AUC 0.935, test ROC-AUC 0.932, F1 0.580).
- Top response drivers: duration, month, contact, day, poutcome, housing.
- Call **duration** is the strongest single signal but is only known *after* the call, so a second "pre-call" model would exclude it for targeting.
- Best months by subscription rate: mar 52.0%; dec 46.7%; sep 46.5%; oct 43.8%.
