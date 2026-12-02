"""Interactive Plotly and static Matplotlib charts for Phase 8 Retention Intelligence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.models.retention import PRIORITY_ORDER

PRIORITY_COLOR_MAP: dict[str, str] = {
    "Priority 1 - Immediate Outreach": "#c0392b",
    "Priority 2 - Proactive Nurture": "#d9822b",
    "Priority 3 - Standard Loyalty": "#3b7a57",
}


def build_plotly_retention_action_counts(action_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of recommended retention plays across at-risk customers."""
    plot_df = action_df.sort_values("at_risk_customers_targeted", ascending=True).copy()
    fig = px.bar(
        plot_df,
        x="at_risk_customers_targeted",
        y="recommended_action",
        orientation="h",
        text="at_risk_customers_targeted",
        title="Recommended Retention Plays Across At-Risk Customers (High + Medium Risk)",
        labels={
            "at_risk_customers_targeted": "Customers Targeted",
            "recommended_action": "Retention Play",
        },
        color_discrete_sequence=["#2b5c8f"],
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(margin=dict(t=50, b=30))
    return fig


def build_plotly_revenue_at_risk(priority_df: pd.DataFrame) -> go.Figure:
    """Bar chart of total monthly charges ($) across retention priority tiers."""
    plot_df = priority_df.copy()
    fig = px.bar(
        plot_df,
        x="priority_tier",
        y="total_monthly_charges",
        color="priority_tier",
        color_discrete_map=PRIORITY_COLOR_MAP,
        category_orders={"priority_tier": PRIORITY_ORDER},
        text=plot_df["total_monthly_charges"].map(lambda v: f"${v:,.0f}"),
        title="Total Monthly Revenue ($) by Retention Priority Tier",
        labels={
            "priority_tier": "Priority Tier",
            "total_monthly_charges": "Total Monthly Charges ($)",
        },
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False, margin=dict(t=50, b=30))
    return fig


def generate_static_retention_charts(
    summary: dict[str, Any],
    output_dir: str | Path = "reports/models/retention",
) -> list[Path]:
    """Generate and save static PNG charts for Phase 8 Retention Intelligence."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    action_df = summary["action_summary_df"]
    if not action_df.empty:
        plot_df = action_df.sort_values("at_risk_customers_targeted", ascending=True)
        fig, ax = plt.subplots(figsize=(9.5, 4.8))
        bars = ax.barh(plot_df["recommended_action"], plot_df["at_risk_customers_targeted"], color="#2b5c8f")
        ax.set_title("Retention Plays Across At-Risk Customers (High + Medium Risk)")
        ax.set_xlabel("Customers Targeted")
        for b in bars:
            ax.text(
                b.get_width() + max(plot_df["at_risk_customers_targeted"].max() * 0.015, 3),
                b.get_y() + b.get_height() / 2,
                f"{int(b.get_width()):,}",
                va="center",
                fontsize=9,
            )
        ax.set_xlim(0, max(float(plot_df["at_risk_customers_targeted"].max()) * 1.15, 10))
        plt.tight_layout()
        p1 = out_dir / "retention_action_frequency.png"
        fig.savefig(p1, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(p1)

    prio_df = summary["priority_summary_df"]
    colors = [PRIORITY_COLOR_MAP[t] for t in prio_df["priority_tier"]]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    bars = ax.bar(prio_df["priority_tier"], prio_df["total_monthly_charges"], color=colors)
    ax.set_title("Total Monthly Revenue ($) by Retention Priority Tier")
    ax.set_ylabel("Total Monthly Charges ($)")
    ax.set_xticks(range(len(prio_df)))
    ax.set_xticklabels(["Priority 1 (High)", "Priority 2 (Medium)", "Priority 3 (Low)"])
    for b in bars:
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + max(prio_df["total_monthly_charges"].max() * 0.015, 100),
            f"${b.get_height():,.0f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
        )
    ax.set_ylim(0, max(float(prio_df["total_monthly_charges"].max()) * 1.15, 100))
    plt.tight_layout()
    p2 = out_dir / "retention_revenue_at_risk.png"
    fig.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    return saved
