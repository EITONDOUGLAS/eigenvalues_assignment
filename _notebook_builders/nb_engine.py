"""
Notebook-building engine for the portfolio visualization notebooks.

Each project calls ``build_notebook(...)`` with its own load code, column lists
and domain-specific cells. The generic EDA + model-diagnostic sections are
assembled automatically so all nine notebooks share the same structure.
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path("/home/anime/Desktop/Data-Analytics-Portfolio")

HEADER = """\
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display

# Shared plotting helpers live one level up, at the portfolio root.
sys.path.insert(0, str(Path.cwd().parent))
from viz_helpers import *

setup_style()
pd.set_option("display.max_columns", 80)
pd.set_option("display.width", 180)
print("Project:", Path.cwd().name)
print("Notebook ready — every chart is rendered inline below.")
"""


def build_notebook(
    project: str,
    title: str,
    intro: str,
    load_code: str,
    target_kind: str = "none",
    target_order=None,
    log_target: bool = False,
    correlation_cols=None,
    numeric_plot_cols=None,
    custom_sections=None,
    diagnostics_code: str | None = None,
    diagnostics_title: str = "Model diagnostics",
    importance_file: str | None = "models/feature_importance.csv",
    takeaways: str = "",
):
    """Assemble and write ``<project>/visualizations.ipynb``."""
    cells = [new_markdown_cell(f"# {title}\n\n{intro}"), new_markdown_cell("## 1. Setup")]
    cells.append(new_code_cell(HEADER))

    n = 2

    def section(heading):
        nonlocal n
        cells.append(new_markdown_cell(f"## {n}. {heading}"))
        n += 1

    def code(src):
        cells.append(new_code_cell(src.strip("\n")))

    section("Load and inspect the data")
    code(load_code)
    code(
        """\
print(f"Rows: {len(df):,}  ·  Columns: {df.shape[1]}")
display(df.head())
display(df.describe(include="all").T)
"""
    )

    section("Data quality: missing values")
    code(
        """\
missingness_overview(df, "Missing-data overview")
plt.show()
print("Total missing cells:", int(df.isna().sum().sum()))
"""
    )

    if target_kind != "none":
        section(f"Target distribution — `{'{TARGET}'}`")
        if target_kind == "regression":
            code(
                """\
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
sns.histplot(df[TARGET], bins=50, kde=True, color="#2a9d8f", ax=axes[0])
axes[0].set_title(f"{TARGET} distribution")
axes[0].set_xlabel(TARGET)
sns.boxplot(x=df[TARGET], color="#457b9d", ax=axes[1])
axes[1].set_title(f"{TARGET} box plot")
fig.tight_layout()
plt.show()
display(df[TARGET].describe().round(3))
"""
            )
        else:
            order = (
                f"order={target_order!r}" if target_order is not None else "order=None"
            )
            code(
                f"""\
target_distribution(df[TARGET], "Target distribution", {order}, log={log_target})
plt.show()
print(df[TARGET].value_counts(normalize=True).round(4))
"""
            )

    section("Univariate distributions — numeric features")
    num_expr = (
        f"{numeric_plot_cols!r}" if numeric_plot_cols is not None else "NUM"
    )
    code(
        f"""\
numeric_distributions(df, {num_expr}, ncols=4, bins=30)
plt.show()
"""
    )

    if target_kind != "none":
        section("Categorical breakdowns")
    else:
        section("Categorical breakdowns")
    code(
        """\
categorical_distributions(df, CAT, ncols=3, top=10)
plt.show()
"""
    )

    if target_kind == "binary":
        section("Positive rate by category")
        code(
            """\
category_target_rates(df, CAT, TARGET, ncols=3, top=8)
plt.show()
"""
        )

    section("Correlation heatmap")
    if correlation_cols is not None:
        corr_expr = f"corr_cols = {correlation_cols!r}"
    elif target_kind in ("binary", "regression"):
        corr_expr = "corr_cols = [c for c in NUM if c in df.columns] + [TARGET]"
    else:
        corr_expr = "corr_cols = [c for c in NUM if c in df.columns]"
    code(
        f"""\
{corr_expr}
corr_cols = [c for c in corr_cols if c in df.columns]
correlation_heatmap(df, corr_cols, "Correlation matrix — numeric features")
plt.show()
"""
    )

    if target_kind == "binary":
        section("Numeric features by outcome")
        code(
            """\
plot_cols = [c for c in NUM if c in df.columns]
numeric_by_target(df, plot_cols, TARGET, ncols=4,
                  title="Numeric features by outcome")
plt.show()
"""
        )

    for heading, src in custom_sections or []:
        section(heading)
        code(src)

    if diagnostics_code:
        section(diagnostics_title)
        code(diagnostics_code)

    if importance_file:
        section("Feature importance")
        code(
            f"""\
p = Path("{importance_file}")
if p.exists():
    importance_bar(p, top=15, title="Top features")
    plt.show()
else:
    print("No importance file found at", p)
"""
        )

    section("Key takeaways")
    cells.append(new_markdown_cell(takeaways or "_Add project notes here._"))

    path = ROOT / project / "visualizations.ipynb"
    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "version": "3.14"}
    nbf.write(nb, str(path))
    print(f"wrote {path}  ({len(cells)} cells)")
