# Student Dropout — Key Findings

- **4,424 students**, 36 features; outcomes: **Dropout 1,421 (32.1%)**, Enrolled 794, Graduate 2,209.
- Best model: **Histogram Gradient Boosting** (CV macro-F1 0.719, test accuracy 0.766, macro-F1 0.712).
- Top predictors: Curricular units 2nd sem (approved), Tuition fees up to date, Curricular units 1st sem (approved), Curricular units 2nd sem (evaluations), Curricular units 2nd sem (grade), Course.
- 2nd-semester approved units dominate: students approving fewer units are far more likely to drop out.
- Financial status (`Tuition fees up to date`, `Debtor`, `Scholarship holder`) and age at enrollment add useful early-warning signal.
