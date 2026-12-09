"""Credit-card fraud detection. Run: python pipeline.py"""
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
                             f1_score, precision_score, recall_score, roc_auc_score, precision_recall_curve, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
BASE = Path(__file__).resolve().parent; REP, MOD = BASE/"reports", BASE/"models"
REP.mkdir(exist_ok=True); MOD.mkdir(exist_ok=True)
plt.style.use("seaborn-v0_8-whitegrid"); TARGET = "Class"


def main():
    df = pd.read_csv(BASE/"data"/"creditcard.csv")
    df["Hour"] = ((df["Time"] % 86400) // 3600).astype(int)
    df = df.drop(columns=["Time"])
    y = df[TARGET].astype(int); X = df.drop(columns=[TARGET])
    num = list(X.columns); cat: list[str] = []
    print(f"transactions={len(df):,} features={X.shape[1]} fraud={y.mean():.3%} ({int(y.sum())})")
    pre = ColumnTransformer([("num", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), num)])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced", n_jobs=-1),
        "Random Forest": RandomForestClassifier(n_estimators=120, max_depth=16, min_samples_leaf=2, n_jobs=-1, class_weight="balanced_subsample", random_state=42),
        "Histogram Gradient Boosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=.08, class_weight="balanced", random_state=42),
    }
    cv = StratifiedKFold(3, shuffle=True, random_state=42); results, fitted, probs = {}, {}, {}
    for name, est in models.items():
        pipe = Pipeline([("pre", pre), ("m", est)])
        roc = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="roc_auc", n_jobs=-1)
        ap = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="average_precision", n_jobs=-1)
        pipe.fit(Xtr, ytr); p = pipe.predict_proba(Xte)[:, 1]; pred = (p >= .5).astype(int)
        results[name] = {"cv_roc_auc": float(roc.mean()), "cv_pr_auc": float(ap.mean()), "roc_auc": float(roc_auc_score(yte, p)),
                         "pr_auc": float(average_precision_score(yte, p)), "accuracy": float(accuracy_score(yte, pred)),
                         "precision": float(precision_score(yte, pred, zero_division=0)), "recall": float(recall_score(yte, pred)),
                         "f1": float(f1_score(yte, pred))}
        fitted[name], probs[name] = pipe, p
        t = results[name]; print(f"  {name:28s} CV-PR={t['cv_pr_auc']:.3f} test PR-AUC={t['pr_auc']:.3f} ROC={t['roc_auc']:.3f}")
    best = max(results, key=lambda n: results[n]["cv_pr_auc"]); print("Selected:", best)
    p = probs[best]; pred = (p >= .5).astype(int)
    imp = permutation_importance(fitted[best], Xte.sample(4000, random_state=42), yte.loc[Xte.sample(4000, random_state=42).index],
                                 scoring="average_precision", n_repeats=3, n_jobs=-1, random_state=42)
    importance = pd.DataFrame({"feature": X.columns, "importance": imp.importances_mean}).sort_values("importance", ascending=False)
    importance.to_csv(MOD/"feature_importance.csv", index=False)
    test_scored = Xte.copy(); test_scored["Actual"] = yte.values; test_scored["Fraud probability"] = p
    test_scored.to_csv(BASE/"data"/"test_scored.csv", index=False)
    prec, rec, _ = precision_recall_curve(yte, p)
    metrics = {"dataset": {"transactions": int(len(df)), "fraud": int(y.sum()), "fraud_rate": float(y.mean()),
                           "fraud_amount": float(df.loc[y == 1, "Amount"].sum())},
               "models": results, "selected_model": best,
               "confusion_matrix": confusion_matrix(yte, pred).tolist(),
               "pr_curve": {"precision": prec.tolist(), "recall": rec.tolist()},
               "roc_curve": {"fpr": roc_curve(yte, p)[0].tolist(), "tpr": roc_curve(yte, p)[1].tolist()}}
    (REP/"metrics.json").write_text(json.dumps(metrics, indent=2))
    joblib.dump({"model": fitted[best], "model_name": best, "feature_columns": list(X.columns),
                 "numerical_features": num, "categorical_features": cat, "threshold": .5}, MOD/"fraud_bundle.joblib")

    plt.figure(figsize=(7, 5)); plt.plot(rec, prec, lw=2, label=f"{best} (PR-AUC={results[best]['pr_auc']:.3f})")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision–recall curve (test)"); plt.legend(); plt.tight_layout()
    plt.savefig(REP/"fig_pr_curve.png", dpi=130); plt.close()
    cm = confusion_matrix(yte, pred); plt.figure(figsize=(5, 4))
    plt.imshow(cm, cmap="Blues");
    for (i, j), v in np.ndenumerate(cm): plt.text(j, i, f"{v:,}", ha="center", va="center", color="white" if v > cm.max()/2 else "black")
    plt.xticks([0, 1], ["Legit", "Fraud"]); plt.yticks([0, 1], ["Legit", "Fraud"]); plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.title("Confusion matrix @0.5"); plt.tight_layout(); plt.savefig(REP/"fig_confusion.png", dpi=130); plt.close()
    top = importance.head(10).iloc[::-1]
    plt.figure(figsize=(8, 5)); plt.barh(top["feature"], top["importance"], color="#6a4c93"); plt.title("Fraud drivers"); plt.tight_layout()
    plt.savefig(REP/"fig_feature_importance.png", dpi=130); plt.close()

    md = f"""# Credit-Card Fraud — Key Findings

- **{len(df):,} transactions**, only **{int(y.sum())} frauds ({y.mean():.3%})** — a severe imbalance problem.
- Because of the imbalance, **PR-AUC** is the primary metric (accuracy is misleading).
- Best model: **{best}** — CV PR-AUC {results[best]['cv_pr_auc']:.3f}, test **PR-AUC {results[best]['pr_auc']:.3f}**, ROC-AUC {results[best]['roc_auc']:.3f}.
- Total fraudulent amount in the dataset: **${df.loc[y==1,'Amount'].sum():,.0f}**.
- Top drivers: {', '.join(importance.head(6)['feature'])}.
- At the 0.5 threshold the model catches {results[best]['recall']:.1%} of fraud with {results[best]['precision']:.1%} precision; the dashboard exposes a threshold slider to trade recall against false alarms.
"""
    (REP/"key_findings.md").write_text(md); print(md)


if __name__ == "__main__":
    main()
