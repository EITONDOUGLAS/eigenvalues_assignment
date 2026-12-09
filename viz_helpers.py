"""
Shared visualization helpers for the Data Analytics Portfolio notebooks.

Import from a project notebook with:

    import sys; sys.path.insert(0, "..")
    from viz_helpers import *

All helpers build matplotlib/seaborn figures and are meant to be followed by
``plt.show()`` in the notebook cell.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    auc,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

PALETTE = ["#264653", "#2a9d8f", "#e9c46a", "#f4a261", "#e76f51", "#6a4c93", "#457b9d"]
TARGET_COLORS = ["#2a9d8f", "#d62828", "#f4a261", "#6a4c93", "#457b9d"]
POS = "#d62828"
NEG = "#2a9d8f"


def setup_style():
    """Consistent, readable notebook style."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 110,
            "figure.facecolor": "white",
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )
    sns.set_palette(PALETTE)


# --------------------------------------------------------------------------- #
# Data quality
# --------------------------------------------------------------------------- #
def missingness_overview(df: pd.DataFrame, title: str = "Missing-data overview"):
    """Missing-value pattern heatmap + missing counts per column."""
    sample = df.sample(min(1200, len(df)), random_state=1) if len(df) > 1200 else df
    fig, axes = plt.subplots(
        1, 2, figsize=(15, 4.6), gridspec_kw={"width_ratios": [2.4, 1]}
    )
    sns.heatmap(
        sample.isna().T,
        cbar=False,
        cmap="magma",
        ax=axes[0],
        xticklabels=False,
    )
    axes[0].set_title(f"{title} — pattern (sample of {len(sample):,} rows)")
    axes[0].set_xlabel("Rows")
    axes[0].set_ylabel("Columns")

    counts = df.isna().sum()
    counts = counts[counts > 0].sort_values()
    if len(counts):
        axes[1].barh(counts.index.astype(str), counts.values, color="#e76f51")
        axes[1].set_title("Missing values per column")
        axes[1].set_xlabel("Count")
        for i, v in enumerate(counts.values):
            axes[1].text(v, i, f" {v:,}", va="center", fontsize=7)
    else:
        axes[1].text(
            0.5,
            0.5,
            "No missing values ✓",
            ha="center",
            va="center",
            fontsize=14,
            color="#2a9d8f",
        )
        axes[1].axis("off")
    fig.suptitle(title, y=1.02, fontsize=13, fontweight="bold")
    return fig


# --------------------------------------------------------------------------- #
# Target / class balance
# --------------------------------------------------------------------------- #
def target_distribution(series, title="Target distribution", order=None, log=False):
    """Counts + share donut for a target (works for binary / multiclass)."""
    vc = series.value_counts(dropna=False)
    if order is not None:
        vc = vc.reindex(order).fillna(0).astype(int)
    else:
        vc = vc.sort_values(ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    bars = axes[0].bar([str(x) for x in vc.index], vc.values, color=PALETTE[: len(vc)])
    axes[0].bar_label(bars, fmt="%d", fontsize=9)
    if log:
        axes[0].set_yscale("log")
    axes[0].set_title(f"{title} — counts")
    axes[0].set_ylabel("Count" + (" (log)" if log else ""))
    axes[0].tick_params(axis="x", rotation=15)

    axes[1].pie(
        vc.values,
        labels=[f"{x}\n{v:,} ({v / vc.sum():.1%})" for x, v in zip(vc.index, vc.values)],
        colors=PALETTE[: len(vc)],
        startangle=90,
        wedgeprops={"width": 0.42, "edgecolor": "white"},
        textprops={"fontsize": 9},
    )
    axes[1].set_title(f"{title} — share")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Univariate / bivariate EDA
# --------------------------------------------------------------------------- #
def numeric_distributions(df, cols, ncols=4, bins=30, title="Numeric distributions"):
    """Grid of histograms for the given numeric columns."""
    cols = [c for c in cols if c in df.columns]
    rows = math.ceil(len(cols) / ncols)
    fig, axes = plt.subplots(rows, ncols, figsize=(3.6 * ncols, 2.45 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, col in zip(axes, cols):
        data = pd.to_numeric(df[col], errors="coerce").dropna()
        sns.histplot(data, bins=bins, ax=ax, color="#2a9d8f", edgecolor="white", linewidth=0.3)
        ax.set_title(col, fontsize=9)
        ax.set_xlabel("")
        ax.set_ylabel("")
    for ax in axes[len(cols):]:
        ax.axis("off")
    fig.suptitle(title, y=1.005, fontsize=13, fontweight="bold")
    fig.tight_layout()
    return fig


def categorical_distributions(df, cols, ncols=3, top=10, title="Categorical distributions"):
    """Grid of horizontal count bars for categorical columns."""
    cols = [c for c in cols if c in df.columns]
    rows = math.ceil(len(cols) / ncols)
    fig, axes = plt.subplots(rows, ncols, figsize=(4.6 * ncols, 2.9 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, col in zip(axes, cols):
        vc = df[col].astype(str).value_counts().head(top).sort_values()
        ax.barh(vc.index, vc.values, color="#457b9d")
        ax.set_title(col, fontsize=9)
        ax.set_xlabel("")
        ax.tick_params(axis="y", labelsize=7)
    for ax in axes[len(cols):]:
        ax.axis("off")
    fig.suptitle(title, y=1.005, fontsize=13, fontweight="bold")
    fig.tight_layout()
    return fig


def category_target_rates(df, cols, target, ncols=3, top=10, title="Rate by category"):
    """Horizontal bars of the positive-target rate for each categorical column."""
    cols = [c for c in cols if c in df.columns]
    rows = math.ceil(len(cols) / ncols)
    fig, axes = plt.subplots(rows, ncols, figsize=(4.9 * ncols, 3.0 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, col in zip(axes, cols):
        g = df.groupby(col, observed=True)[target].agg(["mean", "size"])
        g = g.sort_values("size", ascending=False).head(top)
        g = g.sort_values("mean")
        colors = [POS if v >= df[target].mean() else NEG for v in g["mean"]]
        ax.barh(g.index.astype(str), g["mean"].values * 100, color=colors)
        ax.axvline(df[target].mean() * 100, color="#264653", ls="--", lw=1,
                   label=f"overall {df[target].mean():.0%}")
        ax.set_title(col, fontsize=9)
        ax.set_xlabel("% positive")
        ax.tick_params(axis="y", labelsize=7)
        ax.legend(fontsize=6, loc="lower right")
        for i, (v, n) in enumerate(zip(g["mean"].values, g["size"].values)):
            ax.text(v * 100, i, f" {v*100:.0f}% (n={n:,})", va="center", fontsize=6)
    for ax in axes[len(cols):]:
        ax.axis("off")
    fig.suptitle(title, y=1.005, fontsize=13, fontweight="bold")
    fig.tight_layout()
    return fig


def numeric_by_target(df, cols, target, ncols=4, title="Numeric features by target"):
    """Grid of boxplots comparing each numeric feature across target classes."""
    cols = [c for c in cols if c in df.columns]
    rows = math.ceil(len(cols) / ncols)
    fig, axes = plt.subplots(rows, ncols, figsize=(3.7 * ncols, 2.6 * rows))
    axes = np.atleast_1d(axes).ravel()
    order = sorted(df[target].dropna().unique())
    palette = {v: TARGET_COLORS[i % len(TARGET_COLORS)] for i, v in enumerate(order)}
    for ax, col in zip(axes, cols):
        sns.boxplot(data=df, x=target, y=col, hue=target, order=order,
                    palette=palette, ax=ax, legend=False, linewidth=0.8)
        ax.set_title(col, fontsize=9)
        ax.set_xlabel("")
        ax.set_ylabel("")
    for ax in axes[len(cols):]:
        ax.axis("off")
    fig.suptitle(title, y=1.005, fontsize=13, fontweight="bold")
    fig.tight_layout()
    return fig


def correlation_heatmap(df, cols, title="Correlation matrix", annot=None):
    """Lower-triangle correlation heatmap for numeric columns."""
    cols = [c for c in cols if c in df.columns]
    data = df[cols].apply(pd.to_numeric, errors="coerce")
    if len(data) > 60000:
        data = data.sample(60000, random_state=1)
    corr = data.corr()
    if annot is None:
        annot = len(corr) <= 16
    size = min(16, 0.42 * len(corr) + 5)
    fig, ax = plt.subplots(figsize=(size, min(13, 0.38 * len(corr) + 4)))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, cmap="coolwarm", center=0, annot=annot,
        fmt=".2f", annot_kws={"size": 7}, square=True, linewidths=0.4,
        cbar_kws={"shrink": 0.7}, ax=ax,
    )
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.tick_params(axis="x", rotation=45, labelsize=7)
    ax.tick_params(axis="y", rotation=0, labelsize=7)
    fig.tight_layout()
    return fig


def rate_heatmap(df, index, columns, target, title=None, agg="mean", fmt=".1f", cmap="Reds"):
    """Pivot table heatmap of target rate (or any agg) across two categories."""
    pivot = df.pivot_table(index=index, columns=columns, values=target, aggfunc=agg)
    if agg == "mean":
        pivot = pivot * 100
    pivot = pivot.loc[pivot.mean(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(max(6, 1.1 * pivot.shape[1] + 3), max(4, 0.55 * pivot.shape[0] + 2)))
    sns.heatmap(pivot, annot=True, fmt=fmt, cmap=cmap, linewidths=0.5, ax=ax,
                cbar_kws={"label": "% positive" if agg == "mean" else agg})
    ax.set_title(title or f"{target} rate by {index} × {columns}", fontsize=12, fontweight="bold")
    ax.set_xlabel(columns)
    ax.set_ylabel(index)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Model diagnostics — classification
# --------------------------------------------------------------------------- #
def roc_pr_curves(y_true, proba, label="model", pos_label=1):
    """ROC and precision-recall curves side by side."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    fpr, tpr, _ = roc_curve(y_true, proba, pos_label=pos_label)
    roc_auc = auc(fpr, tpr)
    precision, recall, _ = precision_recall_curve(y_true, proba, pos_label=pos_label)
    ap = average_precision_score(y_true, proba, pos_label=pos_label)
    prevalence = (y_true == pos_label).mean()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    axes[0].plot(fpr, tpr, color="#d62828", lw=2, label=f"{label} (AUC = {roc_auc:.3f})")
    axes[0].plot([0, 1], [0, 1], color="#264653", ls="--", lw=1, label="Random")
    axes[0].fill_between(fpr, tpr, alpha=0.08, color="#d62828")
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_title("ROC curve")
    axes[0].legend(loc="lower right")

    axes[1].plot(recall, precision, color="#2a9d8f", lw=2, label=f"{label} (AP = {ap:.3f})")
    axes[1].axhline(prevalence, color="#264653", ls="--", lw=1, label=f"Baseline = {prevalence:.3f}")
    axes[1].fill_between(recall, precision, alpha=0.08, color="#2a9d8f")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision–recall curve")
    axes[1].legend(loc="lower left")
    fig.tight_layout()
    return fig


def calibration_plot(y_true, proba, label="model", n_bins=10):
    """Reliability diagram: predicted probability vs observed frequency."""
    frac, mean = calibration_curve(y_true, proba, n_bins=n_bins, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot([0, 1], [0, 1], ls="--", color="#264653", label="Perfectly calibrated")
    ax.plot(mean, frac, marker="o", color="#e76f51", lw=2, label=label)
    ax.fill_between(mean, frac, mean, alpha=0.12, color="#e76f51")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_title("Calibration curve")
    ax.legend()
    fig.tight_layout()
    return fig


def confusion_heatmap(cm, labels, title="Confusion matrix", normalize=False):
    """Annotated confusion-matrix heatmap."""
    cm = np.asarray(cm)
    if normalize:
        cm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    sns.heatmap(cm, annot=True, fmt=".2%" if normalize else ",d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, linewidths=0.6, ax=ax,
                cbar_kws={"shrink": 0.8})
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def threshold_curve(y_true, proba, metric="f1"):
    """Precision, recall and F1 as a function of the decision threshold."""
    thresholds = np.linspace(0.01, 0.99, 99)
    precision, recall, f1 = [], [], []
    y_true = np.asarray(y_true)
    for t in thresholds:
        pred = (proba >= t).astype(int)
        tp = ((pred == 1) & (y_true == 1)).sum()
        fp = ((pred == 1) & (y_true == 0)).sum()
        fn = ((pred == 0) & (y_true == 1)).sum()
        p = tp / (tp + fp) if tp + fp else 0
        r = tp / (tp + fn) if tp + fn else 0
        precision.append(p)
        recall.append(r)
        f1.append(2 * p * r / (p + r) if p + r else 0)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(thresholds, precision, label="Precision", color="#457b9d")
    ax.plot(thresholds, recall, label="Recall", color="#d62828")
    ax.plot(thresholds, f1, label="F1", color="#2a9d8f", lw=2)
    best = thresholds[int(np.argmax(f1))]
    ax.axvline(best, ls="--", color="#264653", label=f"Best F1 threshold = {best:.2f}")
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Score")
    ax.set_title("Threshold trade-off")
    ax.legend()
    fig.tight_layout()
    return fig


def multiclass_roc_pr(y_true, proba, classes):
    """One-vs-rest ROC and PR curves for a multiclass classifier."""
    y = np.asarray(y_true)
    proba = np.asarray(proba)
    classes = list(classes)
    Y = label_binarize(y, classes=classes)
    if Y.shape[1] == 2:
        Y = np.hstack([1 - Y, Y])
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for i, cls in enumerate(classes):
        fpr, tpr, _ = roc_curve(Y[:, i], proba[:, i])
        axes[0].plot(fpr, tpr, lw=1.8, label=f"{cls} (AUC={auc(fpr, tpr):.3f})")
        precision, recall, _ = precision_recall_curve(Y[:, i], proba[:, i])
        axes[1].plot(recall, precision, lw=1.8,
                     label=f"{cls} (AP={average_precision_score(Y[:, i], proba[:, i]):.3f})")
    axes[0].plot([0, 1], [0, 1], ls="--", color="#264653", lw=1)
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_title("ROC curves (one-vs-rest)")
    axes[0].legend(loc="lower right", fontsize=8)
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision–recall curves (one-vs-rest)")
    axes[1].legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Feature importance and regression diagnostics
# --------------------------------------------------------------------------- #
def importance_bar(source, top=15, title="Feature importance", color="#6a4c93"):
    """Horizontal feature-importance bars from a CSV path or DataFrame."""
    if isinstance(source, (str, Path)):
        imp = pd.read_csv(source)
    else:
        imp = source.copy()
    col = "importance" if "importance" in imp.columns else imp.columns[-1]
    imp = imp.sort_values(col, ascending=False).head(top).sort_values(col)
    fig, ax = plt.subplots(figsize=(8.2, max(3.5, 0.36 * len(imp) + 1.5)))
    ax.barh(imp.iloc[:, 0].astype(str), imp[col], color=color)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    return fig


def regression_diagnostics(actual, predicted, title="Model", dates=None):
    """Actual-vs-predicted scatter, residuals, error histogram and error over time."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    residual = predicted - actual
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5))

    axes[0, 0].scatter(actual, predicted, s=10, alpha=0.4, color="#2a9d8f")
    lims = [min(actual.min(), predicted.min()), max(actual.max(), predicted.max())]
    axes[0, 0].plot(lims, lims, ls="--", color="#d62828", lw=1.5, label="Perfect")
    axes[0, 0].set_xlabel("Actual")
    axes[0, 0].set_ylabel("Predicted")
    axes[0, 0].set_title("Actual vs predicted")
    axes[0, 0].legend()

    axes[0, 1].scatter(predicted, residual, s=10, alpha=0.4, color="#457b9d")
    axes[0, 1].axhline(0, ls="--", color="#d62828", lw=1.5)
    axes[0, 1].set_xlabel("Predicted")
    axes[0, 1].set_ylabel("Residual (pred − actual)")
    axes[0, 1].set_title("Residuals vs predicted")

    sns.histplot(residual, bins=40, ax=axes[1, 0], color="#e76f51", kde=True)
    axes[1, 0].axvline(0, ls="--", color="#264653")
    axes[1, 0].set_xlabel("Residual")
    axes[1, 0].set_title(
        f"Residual distribution (mean {residual.mean():,.2f}, std {residual.std():,.2f})"
    )

    if dates is not None:
        x = pd.to_datetime(pd.Series(dates))
        axes[1, 1].plot(x, residual, lw=0.9, color="#6a4c93")
        axes[1, 1].axhline(0, ls="--", color="#d62828", lw=1)
        axes[1, 1].set_xlabel("Date")
    else:
        axes[1, 1].plot(residual, lw=0.9, color="#6a4c93")
        axes[1, 1].axhline(0, ls="--", color="#d62828", lw=1)
        axes[1, 1].set_xlabel("Observation")
    axes[1, 1].set_title("Residuals over time")
    axes[1, 1].tick_params(axis="x", rotation=30)
    fig.suptitle(f"{title} — regression diagnostics", fontsize=13, fontweight="bold")
    fig.tight_layout()
    return fig
