"""
Bank telemarketing campaign response: analyse, model, export.

Predicts whether a client subscribes to a term deposit after a phone
campaign, using the UCI Bank Marketing dataset (45,211 contacts).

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
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
BASE = Path(__file__).resolve().parent; REP, MOD = BASE/"reports", BASE/"models"
REP.mkdir(exist_ok=True); MOD.mkdir(exist_ok=True)
plt.style.use("seaborn-v0_8-whitegrid"); TARGET = "y"
MONTH_ORDER = ["jan","feb","mar","apr","may","jun","jul","aug","sep","oct","nov","dec"]


def load():
    df = pd.read_csv(BASE/"data"/"bank-full.csv", sep=";")
    df[TARGET] = (df[TARGET] == "yes").astype(int)
    df["month"] = pd.Categorical(df["month"], categories=MONTH_ORDER, ordered=True)
    return df


def is_cat(s):
    return pd.api.types.is_string_dtype(s) or s.dtype == object or isinstance(s.dtype, pd.CategoricalDtype)


def main():
    df = load(); y = df[TARGET]; X = df.drop(columns=[TARGET])
    cat = [c for c in X.columns if is_cat(X[c])]; num = [c for c in X.columns if c not in cat]
    print(f"contacts={len(df):,} features={X.shape[1]} subscribed={y.mean():.1%} ({int(y.sum())})")
    pre = ColumnTransformer([
        ("num", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), num),
        ("cat", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                          ("o", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat)])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
    models = {
        "Logistic Regression": LogisticRegression(max_iter=3000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=350, min_samples_leaf=3, n_jobs=-1,
                                                class_weight="balanced_subsample", random_state=42),
        "Histogram Gradient Boosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=.06,
                                                                      class_weight="balanced", random_state=42)}
    cv = StratifiedKFold(5, shuffle=True, random_state=42); results, fitted, probs = {}, {}, {}
    for name, est in models.items():
        pipe = Pipeline([("pre", pre), ("m", est)])
        auc = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="roc_auc", n_jobs=-1)
        ap = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="average_precision", n_jobs=-1)
        pipe.fit(Xtr, ytr); p = pipe.predict_proba(Xte)[:, 1]; pred = (p >= .5).astype(int)
        results[name] = {"cv_roc_auc": float(auc.mean()), "cv_pr_auc": float(ap.mean()),
                         "roc_auc": float(roc_auc_score(yte, p)), "pr_auc": float(average_precision_score(yte, p)),
                         "accuracy": float(accuracy_score(yte, pred)), "precision": float(precision_score(yte, pred, zero_division=0)),
                         "recall": float(recall_score(yte, pred)), "f1": float(f1_score(yte, pred))}
        fitted[name], probs[name] = pipe, p
        t = results[name]; print(f"  {name:28s} CV-AUC={t['cv_roc_auc']:.3f} test={t['roc_auc']:.3f} PR={t['pr_auc']:.3f} F1={t['f1']:.3f}")
    best = max(results, key=lambda n: results[n]["cv_roc_auc"]); print("Selected:", best)
    p = probs[best]; pred = (p >= .5).astype(int)
    sample = Xte.sample(min(4000, len(Xte)), random_state=42)
    imp = permutation_importance(fitted[best], sample, yte.loc[sample.index], scoring="roc_auc",
                                 n_repeats=5, n_jobs=-1, random_state=42)
    importance = pd.DataFrame({"feature": X.columns, "importance": imp.importances_mean}).sort_values("importance", ascending=False)
    importance.to_csv(MOD/"feature_importance.csv", index=False)
    scored = Xte.copy(); scored["Actual"] = yte.values; scored["Subscribe probability"] = p
    scored.to_csv(BASE/"data"/"test_scored.csv", index=False)
    metrics = {"dataset": {"contacts": int(len(df)), "subscribed": int(y.sum()), "response_rate": float(y.mean()),
                           "avg_call_minutes": float(df["duration"].mean()/60)},
               "models": results, "selected_model": best,
               "confusion_matrix": confusion_matrix(yte, pred).tolist(),
               "roc_curve": {"fpr": roc_curve(yte, p)[0].tolist(), "tpr": roc_curve(yte, p)[1].tolist()}}
    (REP/"metrics.json").write_text(json.dumps(metrics, indent=2))
    joblib.dump({"model": fitted[best], "model_name": best, "feature_columns": list(X.columns),
                 "numerical_features": num, "categorical_features": cat, "threshold": .5}, MOD/"campaign_bundle.joblib")

    for col, fn in [("month", "fig_month.png"), ("job", "fig_job.png"), ("poutcome", "fig_poutcome.png"), ("contact", "fig_contact.png")]:
        t = df.groupby(col, observed=True)[TARGET].agg(["mean", "size"]).reset_index()
        t["rate_%"] = (t["mean"]*100).round(1)
        plt.figure(figsize=(8.5, 4)); bars = plt.bar(t[col].astype(str), t["rate_%"], color="#2a9d8f")
        plt.bar_label(bars, fmt="%.0f%%", fontsize=8); plt.xticks(rotation=30, ha="right")
        plt.title(f"Subscription rate by {col}"); plt.tight_layout(); plt.savefig(REP/fn, dpi=130); plt.close()
    top = importance.head(10).iloc[::-1]
    plt.figure(figsize=(8, 5)); plt.barh(top["feature"], top["importance"], color="#264653"); plt.title("Response drivers"); plt.tight_layout()
    plt.savefig(REP/"fig_feature_importance.png", dpi=130); plt.close()

    by_month = df.groupby("month", observed=True)[TARGET].mean().mul(100).round(1)
    md = f"""# Bank Marketing Campaign — Key Findings

- **{len(df):,} telemarketing contacts**, **{y.mean():.1%}** subscribed to a term deposit ({int(y.sum())} yes).
- Best model: **{best}** (CV ROC-AUC {results[best]['cv_roc_auc']:.3f}, test ROC-AUC {results[best]['roc_auc']:.3f}, F1 {results[best]['f1']:.3f}).
- Top response drivers: {', '.join(importance.head(6)['feature'])}.
- Call **duration** is the strongest single signal but is only known *after* the call, so a second "pre-call" model would exclude it for targeting.
- Best months by subscription rate: """ + "; ".join(f"{m} {v}%" for m, v in by_month.sort_values(ascending=False).head(4).items()) + ".\n"
    (REP/"key_findings.md").write_text(md); print(md)


if __name__ == "__main__":
    main()
