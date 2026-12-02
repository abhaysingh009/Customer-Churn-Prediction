"""Static and interactive visualizations for Phase 5 model optimization."""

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


def generate_optimization_charts(
    class_weight_df: pd.DataFrame,
    cv_summary_df: pd.DataFrame,
    threshold_df: pd.DataFrame,
    selected_threshold: float,
    final_comparison_df: pd.DataFrame,
    final_results: dict[str, dict[str, Any]],
    output_dir: str | Path = "reports/models/optimization",
) -> list[Path]:
    """Generate static PNG charts for Phase 5 experiments and final test comparison."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _configure_style()
    saved: list[Path] = []

    # 1. Class-weight comparison chart (CV Precision, Recall, F1)
    cw_melt = class_weight_df.melt(
        id_vars=["model_family", "class_weight"],
        value_vars=["cv_precision_mean", "cv_recall_mean", "cv_f1_mean"],
        var_name="Metric",
        value_name="Score",
    )
    cw_melt["Metric"] = cw_melt["Metric"].replace(
        {
            "cv_precision_mean": "CV Precision",
            "cv_recall_mean": "CV Recall",
            "cv_f1_mean": "CV F1-Score",
        }
    )
    cw_melt["Model"] = cw_melt["model_family"] + "\n(" + cw_melt["class_weight"] + ")"
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    sns.barplot(data=cw_melt, x="Model", y="Score", hue="Metric", ax=ax)
    ax.set_title("Experiment A: Class Weighting Comparison (5-Fold Training CV)")
    ax.set_ylabel("Mean CV Score (Positive Class: Churn=1)")
    ax.set_ylim(0, 1.0)
    ax.legend(loc="upper right", frameon=True)
    plt.tight_layout()
    p_cw = out_dir / "class_weight_comparison.png"
    fig.savefig(p_cw, bbox_inches="tight")
    plt.close(fig)
    saved.append(p_cw)

    # 2. Hyperparameter tuning CV comparison (Mean F1 with +/- std + ROC-AUC)
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    x = np.arange(len(cv_summary_df))
    bars = ax.bar(
        x - 0.18,
        cv_summary_df["cv_f1_mean"],
        yerr=cv_summary_df["cv_f1_std"],
        width=0.35,
        capsize=4,
        color="#2b5c8f",
        label="Mean CV F1 (± std)",
    )
    ax.bar(
        x + 0.18,
        cv_summary_df["cv_roc_auc_mean"],
        width=0.35,
        color="#3b7a57",
        label="Mean CV ROC-AUC",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(cv_summary_df["model_name"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("5-Fold Training CV Score")
    ax.set_title("Experiment B: Tuned Model CV Performance (Training Set Only)")
    for b in bars:
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.02,
            f"{b.get_height():.3f}",
            ha="center",
            fontsize=9,
        )
    ax.legend(loc="upper right", frameon=True)
    plt.tight_layout()
    p_cv = out_dir / "hyperparameter_tuning_cv_comparison.png"
    fig.savefig(p_cv, bbox_inches="tight")
    plt.close(fig)
    saved.append(p_cv)

    # 3. Threshold vs Precision, Recall, and F1 (OOF Training Analysis)
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    ax.plot(threshold_df["threshold"], threshold_df["precision"], marker="o", label="Precision (Churn=1)")
    ax.plot(threshold_df["threshold"], threshold_df["recall"], marker="s", label="Recall (Churn=1)")
    ax.plot(threshold_df["threshold"], threshold_df["f1_score"], marker="^", linewidth=2.2, label="F1-Score (Churn=1)")
    ax.axvline(0.50, linestyle="--", color="gray", label="Default Threshold (0.50)")
    ax.axvline(selected_threshold, linestyle=":", color="#c0392b", linewidth=2, label=f"Selected OOF F1 Threshold ({selected_threshold:.2f})")
    ax.set_title("Experiment C: Decision Threshold Trade-off (Training OOF Predictions)")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Score")
    ax.set_xlim(0.08, 0.92)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="best", frameon=True)
    plt.tight_layout()
    p_th = out_dir / "threshold_vs_metrics.png"
    fig.savefig(p_th, bbox_inches="tight")
    plt.close(fig)
    saved.append(p_th)

    # 4. Final held-out test comparison
    fin_melt = final_comparison_df.melt(
        id_vars=["model_label"],
        value_vars=["precision", "recall", "f1_score", "roc_auc"],
        var_name="Metric",
        value_name="Score",
    )
    fin_melt["Metric"] = fin_melt["Metric"].replace(
        {
            "precision": "Precision",
            "recall": "Recall",
            "f1_score": "F1-Score",
            "roc_auc": "ROC-AUC",
        }
    )
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    sns.barplot(data=fin_melt, x="model_label", y="Score", hue="Metric", ax=ax)
    ax.set_title("Final Held-Out Test Comparison (Phase 4 Baseline vs Phase 5 Tuned)")
    ax.set_xlabel("Model Configuration")
    ax.set_ylabel("Test Score")
    ax.set_ylim(0, 1.05)
    plt.xticks(rotation=15, ha="right")
    ax.legend(loc="upper right", frameon=True)
    plt.tight_layout()
    p_fin = out_dir / "final_test_comparison.png"
    fig.savefig(p_fin, bbox_inches="tight")
    plt.close(fig)
    saved.append(p_fin)

    # 5. Confusion matrices for final tuned candidates
    for key, filename in [
        ("Tuned Best @ 0.50", "confusion_matrix_tuned_default_050.png"),
        ("Tuned Best @ Selected Threshold", "confusion_matrix_tuned_selected_threshold.png"),
    ]:
        if key not in final_results:
            continue
        cm = np.array(final_results[key]["confusion_matrix"])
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
        ax.set_title(f"Confusion Matrix: {key}\n(Held-Out Test Set, n={int(cm.sum()):,})")
        plt.tight_layout()
        p_cm = out_dir / filename
        fig.savefig(p_cm, bbox_inches="tight")
        plt.close(fig)
        saved.append(p_cm)

    return saved


def build_plotly_threshold_tradeoff(
    threshold_df: pd.DataFrame,
    selected_threshold: float,
) -> go.Figure:
    """Create interactive Plotly chart of Precision, Recall, and F1 vs Threshold."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=threshold_df["threshold"],
            y=threshold_df["precision"],
            mode="lines+markers",
            name="Precision (Churn=1)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=threshold_df["threshold"],
            y=threshold_df["recall"],
            mode="lines+markers",
            name="Recall (Churn=1)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=threshold_df["threshold"],
            y=threshold_df["f1_score"],
            mode="lines+markers",
            name="F1-Score (Churn=1)",
            line=dict(width=3),
        )
    )
    fig.add_vline(x=0.50, line_dash="dash", line_color="gray", annotation_text="Default 0.50")
    fig.add_vline(
        x=selected_threshold,
        line_dash="dot",
        line_color="#c0392b",
        annotation_text=f"Selected {selected_threshold:.2f}",
    )
    fig.update_layout(
        title="Decision Threshold Trade-off (Training OOF Predictions)",
        xaxis_title="Decision Threshold",
        yaxis_title="Score",
        yaxis_range=[0, 1.02],
        margin=dict(t=50, b=30),
    )
    return fig


def build_plotly_final_comparison(final_df: pd.DataFrame) -> go.Figure:
    """Create interactive Plotly bar chart comparing Phase 4 and Phase 5 test results."""
    melted = final_df.melt(
        id_vars=["model_label"],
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
        x="model_label",
        y="Score",
        color="Metric",
        barmode="group",
        title="Final Held-Out Test Comparison: Phase 4 Baseline vs Phase 5 Optimized",
        labels={"model_label": "Model Configuration"},
    )
    fig.update_layout(yaxis_range=[0, 1.05], margin=dict(t=50, b=30))
    return fig
