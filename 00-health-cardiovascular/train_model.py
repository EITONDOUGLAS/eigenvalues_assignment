"""
Train and evaluate cardiovascular-disease risk models, then save a deployable bundle.

Usage:
    python train_model.py

Outputs
-------
models/model_bundle.joblib
models/feature_importance.csv
reports/metrics.json
reports/model_comparison.png
reports/roc_curve.png
reports/confusion_matrix.png
reports/feature_importance.png
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE = Path(__file__).resolve().parent
REPORTS = BASE / "reports"
MODELS = BASE / "models"
TARGET = "HeartDisease"

# Values that are physiologically impossible and are used as missing-value codes.
ZERO_AS_MISSING = ["Cholesterol", "RestingBP"]


def load_clean(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in ZERO_AS_MISSING:
        if col in df.columns:
            df[col] = df[col].replace(0, np.nan)
    return df


def is_categorical(series: pd.Series) -> bool:
    return (
        pd.api.types.is_string_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
        or series.dtype == object
    )


def build_preprocessor(num_cols, cat_cols) -> ColumnTransformer:
    numeric = Pipeline(
        [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    )
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [("num", numeric, num_cols), ("cat", categorical, cat_cols)], remainder="drop"
    )


def evaluate(y_true, prob, threshold=0.5) -> dict:
    pred = (prob >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, prob)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(BASE / "data" / "heart.csv"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    REPORTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)

    df = load_clean(args.data)
    if TARGET not in df.columns:
        raise SystemExit(f"Target column '{TARGET}' not found")

    X = df.drop(columns=[TARGET])
    y = df[TARGET].astype(int)
    cat_cols = [c for c in X.columns if is_categorical(X[c])]
    num_cols = [c for c in X.columns if c not in cat_cols]

    print(f"Patients={len(df):,}  features={X.shape[1]}  numeric={len(num_cols)}  categorical={len(cat_cols)}")
    print(f"Disease prevalence={y.mean():.2%}\n")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=args.seed, stratify=y
    )

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=args.seed),
        "Random Forest": RandomForestClassifier(
            n_estimators=400, min_samples_leaf=3, n_jobs=-1, random_state=args.seed
        ),
        "Histogram Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.06, random_state=args.seed
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    results, fitted, probabilities = {}, {}, {}

    for name, estimator in candidates.items():
        pipe = Pipeline([("preprocess", build_preprocessor(num_cols, cat_cols)), ("model", estimator)])
        start = time.time()
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        pipe.fit(X_train, y_train)
        prob = pipe.predict_proba(X_test)[:, 1]
        elapsed = time.time() - start

        results[name] = {
            "cv_roc_auc_mean": float(cv_auc.mean()),
            "cv_roc_auc_std": float(cv_auc.std()),
            "test": evaluate(y_test, prob),
            "fit_seconds": round(elapsed, 1),
        }
        fitted[name], probabilities[name] = pipe, prob
        t = results[name]["test"]
        print(
            f"{name:28s} CV-AUC={cv_auc.mean():.4f}  test AUC={t['roc_auc']:.4f}  "
            f"acc={t['accuracy']:.4f}  F1={t['f1']:.4f}  ({elapsed:.1f}s)"
        )

    # Prefer the simpler model when CV performance is effectively tied.
    best_name = max(results, key=lambda n: results[n]["cv_roc_auc_mean"])
    for name in ("Logistic Regression", "Random Forest"):
        if results[name]["cv_roc_auc_mean"] >= results[best_name]["cv_roc_auc_mean"] - 0.005:
            best_name = name
            break
    best_pipe = fitted[best_name]
    best_prob = probabilities[best_name]
    best_metrics = results[best_name]["test"]
    print(f"\nSelected model: {best_name}")

    pred = (best_prob >= 0.5).astype(int)
    cm = confusion_matrix(y_test, pred)
    fpr, tpr, _ = roc_curve(y_test, best_prob)

    print("Computing permutation importance ...")
    perm = permutation_importance(
        best_pipe, X_test, y_test, scoring="roc_auc", n_repeats=10, random_state=args.seed, n_jobs=-1
    )
    importance = (
        pd.DataFrame(
            {
                "feature": X.columns,
                "importance_mean": perm.importances_mean,
                "importance_std": perm.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )
    importance.to_csv(MODELS / "feature_importance.csv", index=False)

    metrics = {
        "dataset": {
            "patients": int(len(df)),
            "features": int(X.shape[1]),
            "numerical_features": num_cols,
            "categorical_features": cat_cols,
            "target": TARGET,
            "prevalence": float(y.mean()),
            "missing_cholesterol": int(df["Cholesterol"].isna().sum()),
            "missing_resting_bp": int(df["RestingBP"].isna().sum()),
        },
        "models": results,
        "selected_model": best_name,
        "selected_test": best_metrics,
        "confusion_matrix": cm.tolist(),
        "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "threshold": 0.5,
    }
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    bundle = {
        "model": best_pipe,
        "model_name": best_name,
        "target": TARGET,
        "feature_columns": list(X.columns),
        "numerical_features": num_cols,
        "categorical_features": cat_cols,
        "metrics": metrics,
        "threshold": 0.5,
        "zero_as_missing": ZERO_AS_MISSING,
    }
    joblib.dump(bundle, MODELS / "model_bundle.joblib")
    print(f"Saved bundle -> {MODELS / 'model_bundle.joblib'}")

    # ------------------------------------------------------------------ figures
    plt.style.use("seaborn-v0_8-whitegrid")
    names = list(results)
    cv_scores = [results[n]["cv_roc_auc_mean"] for n in names]
    test_scores = [results[n]["test"]["roc_auc"] for n in names]

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(names))
    ax.bar(x - 0.2, cv_scores, width=0.4, label="5-fold CV ROC-AUC")
    ax.bar(x + 0.2, test_scores, width=0.4, label="Test ROC-AUC")
    ax.set_xticks(x, names, rotation=12)
    ax.set_ylim(0.8, 1.0)
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Model comparison")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS / "model_comparison.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.plot(fpr, tpr, label=f"{best_name} (AUC={best_metrics['roc_auc']:.3f})", lw=2)
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Random")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve — held-out test set")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(REPORTS / "roc_curve.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(cm, cmap="Blues")
    labels = ["No disease", "Disease"]
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix — {best_name}")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(REPORTS / "confusion_matrix.png", dpi=130)
    plt.close(fig)

    top = importance.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"], color="#b5179e")
    ax.set_xlabel("Mean decrease in ROC-AUC when shuffled")
    ax.set_title("Permutation feature importance")
    fig.tight_layout()
    fig.savefig(REPORTS / "feature_importance.png", dpi=130)
    plt.close(fig)

    print("\nTop drivers:")
    for _, row in importance.head(8).iterrows():
        print(f"  {row['feature']:20s} {row['importance_mean']:.4f}")
    print("\nDone.")


if __name__ == "__main__":
    main()
