"""Static SHAP report charts and interactive Plotly explainability charts."""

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
import shap


def generate_static_shap_charts(
    shap_result: dict[str, Any],
    importance_df: pd.DataFrame,
    individual_example: dict[str, Any],
    output_dir: str | Path = "reports/models/explainability",
    max_display: int = 15,
) -> list[Path]:
    """Save SHAP bar importance, beeswarm summary, and example waterfall PNGs."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. Global SHAP Feature Importance Bar Chart
    top_df = importance_df.head(max_display).sort_values("mean_abs_shap", ascending=True)
    fig, ax = plt.subplots(figsize=(9.0, 6.0))
    bars = ax.barh(top_df["feature_label"], top_df["mean_abs_shap"], color="#2b5c8f")
    ax.set_title(f"Top {len(top_df)} Features by Mean |SHAP Value| (Class: Churn = Yes)")
    ax.set_xlabel("Mean |SHAP Value| (Impact on Predicted Churn Probability)")
    ax.set_ylabel("Feature")
    for b in bars:
        ax.text(
            b.get_width() + 0.001,
            b.get_y() + b.get_height() / 2,
            f"{b.get_width():.4f}",
            va="center",
            fontsize=8.5,
        )
    ax.set_xlim(0, float(top_df["mean_abs_shap"].max()) * 1.18)
    plt.tight_layout()
    p_bar = out_dir / "shap_feature_importance_bar.png"
    fig.savefig(p_bar, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p_bar)

    # 2. SHAP Beeswarm Summary Plot
    plt.figure(figsize=(9.5, 6.5))
    shap.summary_plot(
        shap_result["shap_values"],
        shap_result["X_transformed"],
        feature_names=shap_result["readable_feature_names"],
        max_display=max_display,
        show=False,
    )
    plt.title("SHAP Summary Plot (Positive Class: Churn = Yes)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    p_bee = out_dir / "shap_summary_beeswarm.png"
    plt.savefig(p_bee, dpi=150, bbox_inches="tight")
    plt.close("all")
    saved.append(p_bee)

    # 3. Individual Customer Waterfall Plot
    plt.figure(figsize=(9.5, 6.0))
    shap.plots.waterfall(individual_example["shap_explanation"], max_display=12, show=False)
    plt.title(
        f"Customer {individual_example['customer_id']} — Predicted Churn Prob: "
        f"{individual_example['predicted_probability']:.2%}",
        fontsize=11,
        fontweight="bold",
    )
    plt.tight_layout()
    p_wf = out_dir / "shap_waterfall_example.png"
    plt.savefig(p_wf, dpi=150, bbox_inches="tight")
    plt.close("all")
    saved.append(p_wf)

    return saved


def build_plotly_shap_importance(importance_df: pd.DataFrame, top_n: int = 15) -> go.Figure:
    """Create interactive horizontal bar chart of top SHAP features."""
    plot_df = importance_df.head(top_n).sort_values("mean_abs_shap", ascending=True)
    fig = px.bar(
        plot_df,
        x="mean_abs_shap",
        y="feature_label",
        orientation="h",
        color="direction_summary",
        title=f"Global SHAP Feature Importance (Top {top_n}, Class: Churn = Yes)",
        labels={
            "mean_abs_shap": "Mean |SHAP Value|",
            "feature_label": "Feature",
            "direction_summary": "Impact Direction",
        },
    )
    fig.update_layout(margin=dict(t=50, b=30))
    return fig


def build_plotly_individual_contributions(
    contrib_df: pd.DataFrame,
    customer_id: str,
    top_n: int = 12,
) -> go.Figure:
    """Create interactive horizontal bar chart of individual customer SHAP contributions."""
    plot_df = contrib_df.head(top_n).sort_values("shap_value", ascending=True).copy()
    plot_df["Direction"] = np.where(
        plot_df["shap_value"] >= 0, "Increases Churn Risk", "Decreases Churn Risk"
    )
    fig = px.bar(
        plot_df,
        x="shap_value",
        y="feature_label",
        orientation="h",
        color="Direction",
        color_discrete_map={
            "Increases Churn Risk": "#c0392b",
            "Decreases Churn Risk": "#3b7a57",
        },
        title=f"Top {top_n} SHAP Contributions for Customer {customer_id} (Churn = Yes)",
        labels={"shap_value": "SHAP Contribution to Churn Probability", "feature_label": "Feature"},
    )
    fig.update_layout(margin=dict(t=50, b=30))
    return fig


def build_plotly_shap_waterfall(
    individual_example: dict[str, Any],
    top_n: int = 10,
) -> go.Figure:
    """Create interactive Plotly waterfall chart from base probability to predicted probability."""
    contrib_df = individual_example["all_contributions"]
    top_df = contrib_df.head(top_n)
    other_sum = float(contrib_df.iloc[top_n:]["shap_value"].sum()) if len(contrib_df) > top_n else 0.0

    labels = ["Base Value (Expected Prob)"] + list(top_df["feature_label"])
    measures = ["absolute"] + ["relative"] * len(top_df)
    values = [float(individual_example["base_value"])] + [float(v) for v in top_df["shap_value"]]

    if len(contrib_df) > top_n:
        labels.append(f"Other {len(contrib_df) - top_n} features")
        measures.append("relative")
        values.append(other_sum)

    labels.append("Predicted Probability")
    measures.append("total")
    values.append(0.0)

    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=measures,
            x=labels,
            y=values,
            connector={"line": {"color": "rgba(128,128,128,0.4)"}},
            increasing={"marker": {"color": "#c0392b"}},
            decreasing={"marker": {"color": "#3b7a57"}},
            totals={"marker": {"color": "#2b5c8f"}},
        )
    )
    fig.update_layout(
        title=(
            f"SHAP Waterfall for Customer {individual_example['customer_id']} "
            f"(Predicted Prob: {individual_example['predicted_probability']:.2%})"
        ),
        yaxis_title="Predicted Churn Probability",
        xaxis_tickangle=-35,
        margin=dict(t=55, b=90),
    )
    return fig
