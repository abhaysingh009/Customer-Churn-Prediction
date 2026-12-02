"""Static and interactive visualizations for baseline model evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns


def _configure_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
        }
    )


def generate_baseline_charts(
    results: dict[str, dict[str, Any]],
    comparison_df: pd.DataFrame,
    y_test: pd.Series,
    output_dir: str | Path = "reports/models/baseline",
) -> list[Path]:
    """Generate static PNG evaluation charts in output_dir."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _configure_style()
    saved: list[Path] = []

    # 1. Model comparison grouped bar chart (Precision, Recall, F1, ROC-AUC)
    melted = comparison_df.melt(
        id_vars=["model_name"],
        value_vars=["precision", "recall", "f1_score", "roc_auc"],
        var_name="Metric",
        value_name="Score",
    )
    melted["Metric"] = melted["Metric"].replace(
        {
            "precision": "Precision (Churn=Yes)",
            "recall": "Recall (Churn=Yes)",
            "f1_score": "F1-Score (Churn=Yes)",
            "roc_auc": "ROC-AUC",
        }
    )
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    sns.barplot(data=melted, x="model_name", y="Score", hue="Metric", ax=ax)
    ax.set_title("Baseline Model Comparison (Positive Class: Churn = Yes)")
    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper right", frameon=True)
    plt.tight_layout()
    p_comp = out_dir / "baseline_model_comparison.png"
    fig.savefig(p_comp, bbox_inches="tight")
    plt.close(fig)
    saved.append(p_comp)

    # 2. Confusion matrix heatmaps for the trained ML models
    for model_name in ["Logistic Regression", "Decision Tree", "Random Forest"]:
        if model_name not in results:
            continue
        cm = np.array(results[model_name]["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(5.2, 4.4))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Predicted No (0)", "Predicted Yes (1)"],
            yticklabels=["Actual No (0)", "Actual Yes (1)"],
            ax=ax,
        )
        ax.set_title(f"Confusion Matrix: {model_name}\n(Positive Class: Churn = Yes)")
        plt.tight_layout()
        slug = model_name.lower().replace(" ", "_")
        p_cm = out_dir / f"confusion_matrix_{slug}.png"
        fig.savefig(p_cm, bbox_inches="tight")
        plt.close(fig)
        saved.append(p_cm)

    # 3. Shared ROC Curves
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for model_name, res in results.items():
        rc = res.get("roc_curve")
        auc_val = res["metrics"].get("roc_auc")
        if rc and auc_val is not None:
            label = f"{model_name} (AUC = {auc_val:.3f})"
            ax.plot(rc["fpr"], rc["tpr"], linewidth=2, label=label)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Chance (AUC = 0.500)")
    ax.set_title("ROC Curves — Baseline Models (Positive Class: Churn = Yes)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    p_roc = out_dir / "roc_curves.png"
    fig.savefig(p_roc, bbox_inches="tight")
    plt.close(fig)
    saved.append(p_roc)

    # 4. Shared Precision-Recall Curves
    pos_rate = float(np.mean(y_test))
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for model_name, res in results.items():
        prc = res.get("pr_curve")
        ap_val = res["metrics"].get("pr_auc")
        if prc and ap_val is not None:
            label = f"{model_name} (PR-AUC = {ap_val:.3f})"
            ax.plot(prc["recall"], prc["precision"], linewidth=2, label=label)
    ax.axhline(
        pos_rate,
        linestyle="--",
        color="gray",
        label=f"Baseline Churn Rate = {pos_rate:.3f}",
    )
    ax.set_title("Precision-Recall Curves — Baseline Models (Positive Class: Churn = Yes)")
    ax.set_xlabel("Recall (Churn = Yes)")
    ax.set_ylabel("Precision (Churn = Yes)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="upper right", frameon=True)
    plt.tight_layout()
    p_pr = out_dir / "precision_recall_curves.png"
    fig.savefig(p_pr, bbox_inches="tight")
    plt.close(fig)
    saved.append(p_pr)

    return saved


def build_plotly_model_comparison(comparison_df: pd.DataFrame) -> go.Figure:
    """Create an interactive grouped bar chart comparing baseline model metrics."""
    melted = comparison_df.melt(
        id_vars=["model_name"],
        value_vars=["precision", "recall", "f1_score", "roc_auc", "pr_auc"],
        var_name="Metric",
        value_name="Score",
    )
    melted["Metric"] = melted["Metric"].replace(
        {
            "precision": "Precision",
            "recall": "Recall",
            "f1_score": "F1-Score",
            "roc_auc": "ROC-AUC",
            "pr_auc": "PR-AUC",
        }
    )
    fig = px.bar(
        melted,
        x="model_name",
        y="Score",
        color="Metric",
        barmode="group",
        title="Baseline Model Comparison (Positive Class: Churn = Yes)",
        labels={"model_name": "Model"},
    )
    fig.update_layout(yaxis_range=[0, 1.05], margin=dict(t=50, b=30))
    return fig
