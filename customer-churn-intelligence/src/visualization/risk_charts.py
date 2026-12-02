"""Interactive Plotly and static Matplotlib charts for Phase 7 Risk Stratification."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.models.risk_stratification import RISK_LEVEL_ORDER

RISK_COLOR_MAP: dict[str, str] = {
    "Low Risk": "#3b7a57",
    "Medium Risk": "#d9822b",
    "High Risk": "#c0392b",
}


def build_plotly_risk_distribution(segment_df: pd.DataFrame) -> go.Figure:
    """A. Bar chart showing customer counts across Low, Medium, and High Risk."""
    plot_df = segment_df.copy()
    fig = px.bar(
        plot_df,
        x="risk_level",
        y="customer_count",
        color="risk_level",
        color_discrete_map=RISK_COLOR_MAP,
        category_orders={"risk_level": RISK_LEVEL_ORDER},
        text="customer_count",
        title="Customer Risk Distribution (Count by Segment)",
        labels={"risk_level": "Risk Segment", "customer_count": "Customer Count"},
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False, margin=dict(t=50, b=30))
    return fig


def build_plotly_risk_percentage(segment_df: pd.DataFrame) -> go.Figure:
    """B. Donut chart showing proportion of customers in each risk segment."""
    plot_df = segment_df.copy()
    fig = px.pie(
        plot_df,
        names="risk_level",
        values="customer_count",
        color="risk_level",
        color_discrete_map=RISK_COLOR_MAP,
        category_orders={"risk_level": RISK_LEVEL_ORDER},
        hole=0.45,
        title="Risk Percentage Distribution",
    )
    fig.update_traces(textinfo="label+percent", hovertemplate="%{label}: %{value:,} (%{percent})<extra></extra>")
    fig.update_layout(margin=dict(t=50, b=30))
    return fig


def build_plotly_avg_prob_by_risk(segment_df: pd.DataFrame) -> go.Figure:
    """C. Average predicted churn probability (%) by risk segment."""
    plot_df = segment_df.dropna(subset=["avg_churn_probability_pct"]).copy()
    fig = px.bar(
        plot_df,
        x="risk_level",
        y="avg_churn_probability_pct",
        color="risk_level",
        color_discrete_map=RISK_COLOR_MAP,
        category_orders={"risk_level": RISK_LEVEL_ORDER},
        text=plot_df["avg_churn_probability_pct"].map(lambda v: f"{v:.1f}%"),
        title="Average Predicted Churn Probability by Risk Segment",
        labels={
            "risk_level": "Risk Segment",
            "avg_churn_probability_pct": "Avg Predicted Churn Prob (%)",
        },
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False, yaxis_range=[0, 105], margin=dict(t=50, b=30))
    return fig


def build_plotly_risk_vs_tenure(scored_df: pd.DataFrame) -> go.Figure:
    """D. Box plot comparing customer tenure (months) across risk segments."""
    fig = px.box(
        scored_df,
        x="risk_level",
        y="tenure",
        color="risk_level",
        color_discrete_map=RISK_COLOR_MAP,
        category_orders={"risk_level": RISK_LEVEL_ORDER},
        title="Tenure Distribution by Risk Segment",
        labels={"risk_level": "Risk Segment", "tenure": "Tenure (Months)"},
    )
    fig.update_layout(showlegend=False, margin=dict(t=50, b=30))
    return fig


def build_plotly_risk_vs_monthly_charges(scored_df: pd.DataFrame) -> go.Figure:
    """E. Box plot comparing Monthly Charges ($) across risk segments."""
    fig = px.box(
        scored_df,
        x="risk_level",
        y="MonthlyCharges",
        color="risk_level",
        color_discrete_map=RISK_COLOR_MAP,
        category_orders={"risk_level": RISK_LEVEL_ORDER},
        title="Monthly Charges Distribution by Risk Segment",
        labels={"risk_level": "Risk Segment", "MonthlyCharges": "Monthly Charges ($)"},
    )
    fig.update_layout(showlegend=False, margin=dict(t=50, b=30))
    return fig


def build_plotly_contract_by_risk(contract_df: pd.DataFrame) -> go.Figure:
    """F. Stacked percentage bar chart showing Contract composition by risk segment."""
    fig = px.bar(
        contract_df,
        x="risk_level",
        y="pct_within_risk",
        color="Contract",
        barmode="stack",
        category_orders={"risk_level": RISK_LEVEL_ORDER},
        text=contract_df["pct_within_risk"].map(lambda v: f"{v:.1f}%"),
        title="Contract Type Composition Within Each Risk Segment",
        labels={
            "risk_level": "Risk Segment",
            "pct_within_risk": "Share Within Segment (%)",
            "Contract": "Contract Type",
        },
    )
    fig.update_layout(yaxis_range=[0, 105], margin=dict(t=50, b=30))
    return fig


def generate_static_risk_charts(
    scored_df: pd.DataFrame,
    analysis: dict[str, Any],
    output_dir: str | Path = "reports/models/risk_stratification",
) -> list[Path]:
    """Generate and save static PNG summary charts for the Phase 7 report."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    seg_df = analysis["segment_summary_df"]
    colors = [RISK_COLOR_MAP[lvl] for lvl in seg_df["risk_level"]]

    # 1. Customer Risk Distribution (Count & %)
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    bars = ax.bar(seg_df["risk_level"], seg_df["customer_count"], color=colors)
    ax.set_title("Customer Risk Distribution (Held-Out Test Set)")
    ax.set_ylabel("Customer Count")
    ax.set_xlabel("Risk Segment")
    for bar, (_, row) in zip(bars, seg_df.iterrows()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(seg_df["customer_count"].max() * 0.015, 2),
            f"{int(row['customer_count']):,} ({row['customer_pct']:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
        )
    ax.set_ylim(0, max(float(seg_df["customer_count"].max()) * 1.15, 10))
    plt.tight_layout()
    p_dist = out_dir / "risk_distribution_counts_pct.png"
    fig.savefig(p_dist, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p_dist)

    # 2. Risk vs Tenure & Monthly Charges
    if {"tenure", "MonthlyCharges"}.issubset(scored_df.columns):
        fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8))
        grouped_tenure = [
            scored_df.loc[scored_df["risk_level"] == lvl, "tenure"].dropna().values
            for lvl in RISK_LEVEL_ORDER
        ]
        bp1 = axes[0].boxplot(grouped_tenure, tick_labels=RISK_LEVEL_ORDER, patch_artist=True)
        for patch, lvl in zip(bp1["boxes"], RISK_LEVEL_ORDER):
            patch.set_facecolor(RISK_COLOR_MAP[lvl])
            patch.set_alpha(0.75)
        axes[0].set_title("Tenure by Risk Segment")
        axes[0].set_ylabel("Tenure (Months)")

        grouped_charges = [
            scored_df.loc[scored_df["risk_level"] == lvl, "MonthlyCharges"].dropna().values
            for lvl in RISK_LEVEL_ORDER
        ]
        bp2 = axes[1].boxplot(grouped_charges, tick_labels=RISK_LEVEL_ORDER, patch_artist=True)
        for patch, lvl in zip(bp2["boxes"], RISK_LEVEL_ORDER):
            patch.set_facecolor(RISK_COLOR_MAP[lvl])
            patch.set_alpha(0.75)
        axes[1].set_title("Monthly Charges by Risk Segment")
        axes[1].set_ylabel("Monthly Charges ($)")

        plt.tight_layout()
        p_box = out_dir / "risk_vs_tenure_and_charges.png"
        fig.savefig(p_box, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(p_box)

    # 3. Contract Composition by Risk Segment
    contract_df = analysis["contract_distribution_df"]
    if not contract_df.empty:
        pivot = (
            contract_df.pivot(index="risk_level", columns="Contract", values="pct_within_risk")
            .reindex(RISK_LEVEL_ORDER)
            .fillna(0.0)
        )
        fig, ax = plt.subplots(figsize=(8.5, 5.0))
        pivot.plot(kind="bar", stacked=True, ax=ax, colormap="Set2")
        ax.set_title("Contract Type Composition Within Each Risk Segment")
        ax.set_ylabel("Share Within Segment (%)")
        ax.set_xlabel("Risk Segment")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
        ax.legend(title="Contract", bbox_to_anchor=(1.02, 1), loc="upper left")
        plt.tight_layout()
        p_con = out_dir / "contract_by_risk_segment.png"
        fig.savefig(p_con, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(p_con)

    return saved
