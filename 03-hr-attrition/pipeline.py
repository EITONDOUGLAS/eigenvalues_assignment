"""HR employee attrition: analyse, model, export. Run: python pipeline.py"""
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
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
BASE = Path(__file__).resolve().parent; REP, MOD = BASE/"reports", BASE/"models"
REP.mkdir(exist_ok=True); MOD.mkdir(exist_ok=True)
plt.style.use("seaborn-v0_8-whitegrid"); TARGET = "Attrition"


def load():
    df = pd.read_csv(BASE/"data"/"hr_attrition.csv")
    df.columns = [c.lstrip("\ufeff") for c in df.columns]
    df[TARGET] = (df[TARGET] == "Yes").astype(int)
    drop = [c for c in df.columns if df[c].nunique() <= 1] + ["EmployeeNumber"]
    df = df.drop(columns=[c for c in drop if c in df.columns])
    return df


def is_cat(s): return pd.api.types.is_string_dtype(s) or s.dtype == object


def main():
    df = load(); y = df[TARGET]; X = df.drop(columns=[TARGET])
    cat = [c for c in X.columns if is_cat(X[c])]; num = [c for c in X.columns if c not in cat]
    print(f"rows={len(df):,} features={X.shape[1]} attrition={y.mean():.1%}")
    pre = ColumnTransformer([
        ("num", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), num),
        ("cat", Pipeline([("i", SimpleImputer(strategy="most_frequent")), ("o", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat)])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.25, random_state=42, stratify=y)
    models = {"Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
              "Random Forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=3, n_jobs=-1, class_weight="balanced", random_state=42),
              "Histogram Gradient Boosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=.05, random_state=42)}
    cv = StratifiedKFold(5, shuffle=True, random_state=42); results, fitted, probs = {}, {}, {}
    for name, est in models.items():
        pipe = Pipeline([("pre", pre), ("m", est)])
        auc = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="roc_auc", n_jobs=-1)
        pipe.fit(Xtr, ytr); p = pipe.predict_proba(Xte)[:, 1]; pred = (p >= .5).astype(int)
        results[name] = {"cv_roc_auc": float(auc.mean()), "roc_auc": float(roc_auc_score(yte, p)),
                         "accuracy": float(accuracy_score(yte, pred)), "precision": float(precision_score(yte, pred)),
                         "recall": float(recall_score(yte, pred)), "f1": float(f1_score(yte, pred))}
        fitted[name], probs[name] = pipe, p
        t = results[name]; print(f"  {name:28s} CV-AUC={t['cv_roc_auc']:.3f} test={t['roc_auc']:.3f} F1={t['f1']:.3f}")
    best = max(results, key=lambda n: results[n]["cv_roc_auc"]); print("Selected:", best)
    imp = permutation_importance(fitted[best], Xte, yte, scoring="roc_auc", n_repeats=8, n_jobs=-1, random_state=42)
    importance = pd.DataFrame({"feature": X.columns, "importance": imp.importances_mean}).sort_values("importance", ascending=False)
    importance.to_csv(MOD/"feature_importance.csv", index=False)
    metrics = {"dataset": {"employees": int(len(df)), "attrition_rate": float(y.mean()), "leavers": int(y.sum())},
               "models": results, "selected_model": best,
               "confusion_matrix": confusion_matrix(yte, (probs[best] >= .5).astype(int)).tolist(),
               "roc_curve": {"fpr": roc_curve(yte, probs[best])[0].tolist(), "tpr": roc_curve(yte, probs[best])[1].tolist()}}
    (REP/"metrics.json").write_text(json.dumps(metrics, indent=2))
    joblib.dump({"model": fitted[best], "model_name": best, "feature_columns": list(X.columns),
                 "numerical_features": num, "categorical_features": cat, "threshold": .5}, MOD/"attrition_bundle.joblib")

    def rate(col):
        t = df.groupby(col)[TARGET].agg(["mean", "size"]).reset_index(); t["rate_%"] = (t["mean"]*100).round(1); return t
    ct = rate("OverTime"); dp = rate("Department"); ms = rate("MaritalStatus")
    for col, fn in [("OverTime", "fig_overtime.png"), ("Department", "fig_department.png"), ("JobRole", "fig_jobrole.png")]:
        t = rate(col).sort_values("rate_%", ascending=False)
        plt.figure(figsize=(8, 4.2)); bars = plt.bar(t[col].astype(str), t["rate_%"], color="#e76f51")
        plt.bar_label(bars, fmt="%.0f%%"); plt.xticks(rotation=20, ha="right"); plt.title(f"Attrition rate by {col}"); plt.tight_layout()
        plt.savefig(REP/fn, dpi=130); plt.close()
    top = importance.head(10).iloc[::-1]
    plt.figure(figsize=(8, 5)); plt.barh(top["feature"], top["importance"], color="#457b9d"); plt.title("Attrition drivers"); plt.tight_layout()
    plt.savefig(REP/"fig_feature_importance.png", dpi=130); plt.close()

    md = f"""# HR Attrition — Key Findings

- **{len(df):,} employees**, attrition **{y.mean():.1%}** ({int(y.sum())} leavers).
- Best model: **{best}** (CV ROC-AUC {results[best]['cv_roc_auc']:.3f}, test ROC-AUC {results[best]['roc_auc']:.3f}, recall {results[best]['recall']:.3f}).
- Top drivers: {', '.join(importance.head(6)['feature'])}.
- Attrition by overtime: """ + "; ".join(f"{r['OverTime']} {r['rate_%']}%" for _, r in ct.iterrows()) + """.
- Attrition by department: """ + "; ".join(f"{r['Department']} {r['rate_%']}%" for _, r in dp.iterrows()) + """.
- Attrition by marital status: """ + "; ".join(f"{r['MaritalStatus']} {r['rate_%']}%" for _, r in ms.iterrows()) + ".\n"
    (REP/"key_findings.md").write_text(md); print(md)


if __name__ == "__main__":
    main()
