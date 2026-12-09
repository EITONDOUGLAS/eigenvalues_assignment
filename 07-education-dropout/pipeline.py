"""
Student dropout / academic-success prediction.

Uses the UCI "Predict Students' Dropout and Academic Success" dataset
(4,424 students, 36 features, 3-class target: Dropout / Enrolled / Graduate).

Run: python pipeline.py
"""
from __future__ import annotations
import json, warnings
from pathlib import Path
import joblib, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
BASE = Path(__file__).resolve().parent; REP, MOD = BASE/"reports", BASE/"models"
REP.mkdir(exist_ok=True); MOD.mkdir(exist_ok=True)
plt.style.use("seaborn-v0_8-whitegrid")
TARGET = "Target"; CLASSES = ["Dropout", "Enrolled", "Graduate"]


def load():
    df = pd.read_csv(BASE/"data"/"data.csv", sep=";")
    df.columns = [c.replace("\t", "").strip() for c in df.columns]
    return df


def main():
    df = load()
    y = df[TARGET].astype(str); X = df.drop(columns=[TARGET])
    num = list(X.columns); cat: list[str] = []
    print(f"students={len(df):,} features={X.shape[1]} classes={y.value_counts().to_dict()}")
    pre = ColumnTransformer([("num", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), num)])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
    models = {
        "Logistic Regression": LogisticRegression(max_iter=4000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=2, n_jobs=-1,
                                                class_weight="balanced_subsample", random_state=42),
        "Histogram Gradient Boosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=.06,
                                                                      class_weight="balanced", random_state=42)}
    cv = StratifiedKFold(5, shuffle=True, random_state=42); results, fitted = {}, {}
    for name, est in models.items():
        pipe = Pipeline([("pre", pre), ("m", est)])
        f1cv = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="f1_macro", n_jobs=-1)
        pipe.fit(Xtr, ytr); pred = pipe.predict(Xte)
        proba = pipe.predict_proba(Xte)
        results[name] = {"cv_macro_f1": float(f1cv.mean()), "accuracy": float(accuracy_score(yte, pred)),
                         "macro_f1": float(f1_score(yte, pred, average="macro")),
                         "weighted_f1": float(f1_score(yte, pred, average="weighted")),
                         "roc_auc_ovr": float(roc_auc_score(yte, proba, multi_class="ovr", labels=list(pipe.classes_)))}
        fitted[name] = pipe
        t = results[name]; print(f"  {name:28s} CV-F1={t['cv_macro_f1']:.3f} test Acc={t['accuracy']:.3f} macroF1={t['macro_f1']:.3f}")
    best = max(results, key=lambda n: results[n]["cv_macro_f1"]); print("Selected:", best)
    model = fitted[best]; pred = model.predict(Xte)
    imp = permutation_importance(model, Xte, yte, scoring="f1_macro", n_repeats=5, n_jobs=-1, random_state=42)
    importance = pd.DataFrame({"feature": X.columns, "importance": imp.importances_mean}).sort_values("importance", ascending=False)
    importance.to_csv(MOD/"feature_importance.csv", index=False)
    labels = list(model.classes_)
    cm = confusion_matrix(yte, pred, labels=labels)
    scored = X.copy()
    proba_all = model.predict_proba(X)
    scored["Predicted"] = model.predict(X)
    for i, c in enumerate(labels):
        scored[f"P({c})"] = proba_all[:, i]
    scored["Actual"] = y.values
    scored.to_csv(BASE/"data"/"scored_students.csv", index=False)
    metrics = {"dataset": {"students": int(len(df)), "features": int(X.shape[1]),
                           "dropout": int((y == "Dropout").sum()), "enrolled": int((y == "Enrolled").sum()),
                           "graduate": int((y == "Graduate").sum()), "dropout_rate": float((y == "Dropout").mean())},
               "models": results, "selected_model": best, "classes": labels,
               "confusion_matrix": cm.tolist(),
               "classification_report": classification_report(yte, pred, output_dict=True, zero_division=0)}
    (REP/"metrics.json").write_text(json.dumps(metrics, indent=2))
    joblib.dump({"model": model, "model_name": best, "feature_columns": list(X.columns),
                 "numerical_features": num, "categorical_features": cat, "classes": labels}, MOD/"dropout_bundle.joblib")

    # figures
    plt.figure(figsize=(5, 4)); plt.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm): plt.text(j, i, f"{v}", ha="center", va="center")
    plt.xticks(range(len(labels)), labels, rotation=20); plt.yticks(range(len(labels)), labels)
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title(f"Confusion matrix — {best}"); plt.tight_layout()
    plt.savefig(REP/"fig_confusion.png", dpi=130); plt.close()
    top = importance.head(12).iloc[::-1]
    plt.figure(figsize=(8, 6)); plt.barh(top["feature"], top["importance"], color="#6a4c93"); plt.title("Dropout drivers"); plt.tight_layout()
    plt.savefig(REP/"fig_feature_importance.png", dpi=130); plt.close()
    key = ["Curricular units 2nd sem (approved)", "Curricular units 1st sem (approved)", "Tuition fees up to date", "Age at enrollment"]
    key = [k for k in key if k in df.columns]
    fig, axes = plt.subplots(1, len(key), figsize=(4*len(key), 4))
    for ax, col in zip(np.atleast_1d(axes), key):
        df.boxplot(column=col, by=TARGET, ax=ax, grid=False)
        ax.set_title(col, fontsize=9); ax.set_xlabel("")
    plt.suptitle("Key variables by outcome"); plt.tight_layout(); plt.savefig(REP/"fig_key_vars.png", dpi=130); plt.close()

    md = f"""# Student Dropout — Key Findings

- **{len(df):,} students**, 36 features; outcomes: **Dropout {metrics['dataset']['dropout']:,} ({metrics['dataset']['dropout_rate']:.1%})**, Enrolled {metrics['dataset']['enrolled']:,}, Graduate {metrics['dataset']['graduate']:,}.
- Best model: **{best}** (CV macro-F1 {results[best]['cv_macro_f1']:.3f}, test accuracy {results[best]['accuracy']:.3f}, macro-F1 {results[best]['macro_f1']:.3f}).
- Top predictors: {', '.join(importance.head(6)['feature'])}.
- 2nd-semester approved units dominate: students approving fewer units are far more likely to drop out.
- Financial status (`Tuition fees up to date`, `Debtor`, `Scholarship holder`) and age at enrollment add useful early-warning signal.
"""
    (REP/"key_findings.md").write_text(md); print(md)


if __name__ == "__main__":
    main()
