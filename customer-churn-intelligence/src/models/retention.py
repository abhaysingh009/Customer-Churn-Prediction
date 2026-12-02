"""Phase 8 Retention Intelligence Module.

Maps Phase 7 risk segments and SHAP-identified churn drivers into actionable,
prioritized retention recommendations and customer targeting summaries.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

PRIORITY_TIER_MAP: dict[str, str] = {
    "High Risk": "Priority 1 - Immediate Outreach",
    "Medium Risk": "Priority 2 - Proactive Nurture",
    "Low Risk": "Priority 3 - Standard Loyalty",
}

PRIORITY_ORDER: list[str] = [
    "Priority 1 - Immediate Outreach",
    "Priority 2 - Proactive Nurture",
    "Priority 3 - Standard Loyalty",
]

# Explicit, documented prioritization order when max_actions is capped:
# 1. Contract lock-in (SHAP #1/#4 strongest driver)
# 2. High-risk bill-shock review (direct revenue sensitivity for High Risk >= $70)
# 3. Early-tenure onboarding (SHAP #3/#9, tenure <= 12m)
# 4. Missing security/support add-ons (SHAP #5/#6)
# 5. Autopay migration (SHAP #7, electronic check)
# 6. General fallback check-in
ACTION_PRIORITY_RANK: dict[str, int] = {
    "Contract Upgrade Incentive (1-Yr / 2-Yr Lock-In)": 1,
    "Personalized Plan & Bill-Shock Review": 2,
    "Early-Tenure Onboarding & 90-Day Check-In": 3,
    "Bundle Online Security & Tech Support Add-On": 4,
    "Add Online Security Protection": 4,
    "Add Tech Support Add-On": 4,
    "Incentivize Autopay / Bank Transfer Switch": 5,
    "Proactive Account Satisfaction Check-In": 6,
    "Standard Loyalty Recognition (No Discount Needed)": 99,
}


def _safe_str(val: Any) -> str:
    """Safely normalize potentially missing/NaN categorical values to string."""
    if val is None or pd.isna(val):
        return ""
    return str(val).strip()


def _recommend_actions_for_row(
    row: pd.Series,
    max_actions: int | None = None,
) -> tuple[list[str], list[str]]:
    """Derive (eligible_actions, prioritized_recommended_actions) for a customer row.

    - Low Risk customers always receive only Standard Loyalty Recognition.
    - Add-on recommendations check OnlineSecurity and TechSupport individually so
      customers who already have a service are never recommended it again.
    - When max_actions is None (default), all eligible actions are returned without truncation.
    - When max_actions is set, actions are ordered by ACTION_PRIORITY_RANK before capping.
    """
    risk = _safe_str(row.get("risk_level", "Low Risk"))
    if risk == "Low Risk":
        loyalty = ["Standard Loyalty Recognition (No Discount Needed)"]
        return loyalty, loyalty

    eligible: list[str] = []
    contract = _safe_str(row.get("Contract", ""))
    sec = _safe_str(row.get("OnlineSecurity", ""))
    tech = _safe_str(row.get("TechSupport", ""))
    payment = _safe_str(row.get("PaymentMethod", ""))
    tenure = row.get("tenure", None)
    monthly = row.get("MonthlyCharges", None)

    if contract == "Month-to-month":
        eligible.append("Contract Upgrade Incentive (1-Yr / 2-Yr Lock-In)")

    if risk == "High Risk" and monthly is not None and pd.notna(monthly) and float(monthly) >= 70.0:
        eligible.append("Personalized Plan & Bill-Shock Review")

    if tenure is not None and pd.notna(tenure) and float(tenure) <= 12.0:
        eligible.append("Early-Tenure Onboarding & 90-Day Check-In")

    needs_sec = sec == "No"
    needs_tech = tech == "No"
    if needs_sec and needs_tech:
        eligible.append("Bundle Online Security & Tech Support Add-On")
    elif needs_sec:
        eligible.append("Add Online Security Protection")
    elif needs_tech:
        eligible.append("Add Tech Support Add-On")

    if payment == "Electronic check":
        eligible.append("Incentivize Autopay / Bank Transfer Switch")

    if not eligible:
        eligible.append("Proactive Account Satisfaction Check-In")

    ordered = sorted(eligible, key=lambda a: ACTION_PRIORITY_RANK.get(a, 50))
    if max_actions is not None:
        if max_actions < 1:
            raise ValueError(f"max_actions must be >= 1 or None, got {max_actions}.")
        recommended = ordered[:max_actions]
    else:
        recommended = ordered

    return ordered, recommended


def generate_retention_recommendations(
    scored_df: pd.DataFrame,
    max_actions: int | None = None,
) -> pd.DataFrame:
    """Attach priority tiers, eligible/recommended retention plays, and billing exposure."""
    if scored_df is None or scored_df.empty:
        raise ValueError("Scored DataFrame is empty; cannot generate retention recommendations.")
    if "risk_level" not in scored_df.columns or "churn_probability" not in scored_df.columns:
        raise ValueError("Scored DataFrame must contain 'risk_level' and 'churn_probability'.")
    if "customerID" in scored_df.columns and scored_df["customerID"].duplicated().any():
        raise ValueError("Scored DataFrame contains duplicate 'customerID' values.")

    out = scored_df.copy(deep=True)

    if "MonthlyCharges" in out.columns:
        charges_num = pd.to_numeric(out["MonthlyCharges"], errors="coerce")
        if (charges_num.dropna() < 0).any():
            raise ValueError("MonthlyCharges contains negative values.")
        out["MonthlyCharges"] = charges_num

    out["priority_tier"] = out["risk_level"].map(
        lambda r: PRIORITY_TIER_MAP.get(_safe_str(r), "Priority 3 - Standard Loyalty")
    )

    pairs = [_recommend_actions_for_row(row, max_actions=max_actions) for _, row in out.iterrows()]
    eligible_lists = [p[0] for p in pairs]
    rec_lists = [p[1] for p in pairs]

    out["primary_action"] = [acts[0] for acts in rec_lists]
    out["eligible_actions"] = [" | ".join(acts) for acts in eligible_lists]
    out["recommended_actions"] = [" | ".join(acts) for acts in rec_lists]
    out["eligible_action_count"] = [len(acts) for acts in eligible_lists]
    out["action_count"] = [len(acts) for acts in rec_lists]

    if "MonthlyCharges" in out.columns:
        out["monthly_revenue_at_risk"] = out.apply(
            lambda r: round(float(r["MonthlyCharges"]), 2)
            if r["risk_level"] in {"High Risk", "Medium Risk"} and pd.notna(r["MonthlyCharges"])
            else 0.0,
            axis=1,
        )
    else:
        out["monthly_revenue_at_risk"] = 0.0

    return out


def summarize_retention_intelligence(retention_df: pd.DataFrame) -> dict[str, Any]:
    """Compute portfolio-level targeting KPIs, priority summaries, and action eligibility/coverage."""
    if retention_df is None or retention_df.empty:
        raise ValueError("Retention DataFrame is empty; cannot summarize.")

    total = int(len(retention_df))
    has_charges = "MonthlyCharges" in retention_df.columns

    priority_rows: list[dict[str, Any]] = []
    for tier in PRIORITY_ORDER:
        sub = retention_df[retention_df["priority_tier"] == tier]
        cnt = int(len(sub))
        pct = round((cnt / total) * 100.0, 2) if total > 0 else 0.0
        tot_monthly = round(float(sub["MonthlyCharges"].fillna(0.0).sum()), 2) if (cnt > 0 and has_charges) else 0.0
        avg_monthly = round(float(sub["MonthlyCharges"].dropna().mean()), 2) if (cnt > 0 and has_charges and sub["MonthlyCharges"].notna().any()) else 0.0
        priority_rows.append(
            {
                "priority_tier": tier,
                "customer_count": cnt,
                "customer_pct": pct,
                "total_monthly_charges": tot_monthly,
                "avg_monthly_charges": avg_monthly,
                "avg_churn_probability_pct": round(float(sub["churn_probability"].mean()) * 100.0, 2)
                if cnt > 0
                else 0.0,
            }
        )
    priority_summary_df = pd.DataFrame(priority_rows)

    at_risk = retention_df[retention_df["risk_level"].isin(["High Risk", "Medium Risk"])]
    rec_counts: dict[str, int] = {}
    elig_counts: dict[str, int] = {}

    elig_col = "eligible_actions" if "eligible_actions" in at_risk.columns else "recommended_actions"
    for acts_str in at_risk[elig_col]:
        for act in str(acts_str).split(" | "):
            act = act.strip()
            if act:
                elig_counts[act] = elig_counts.get(act, 0) + 1

    for acts_str in at_risk["recommended_actions"]:
        for act in str(acts_str).split(" | "):
            act = act.strip()
            if act:
                rec_counts[act] = rec_counts.get(act, 0) + 1

    all_actions = sorted(set(elig_counts.keys()) | set(rec_counts.keys()))
    action_rows = []
    for act in all_actions:
        elig_n = elig_counts.get(act, 0)
        rec_n = rec_counts.get(act, 0)
        action_rows.append(
            {
                "recommended_action": act,
                "eligible_customers": elig_n,
                "at_risk_customers_targeted": rec_n,
                "suppressed_customers": elig_n - rec_n,
                "pct_of_at_risk": round((rec_n / len(at_risk)) * 100.0, 2) if len(at_risk) > 0 else 0.0,
            }
        )

    action_summary_df = (
        pd.DataFrame(
            action_rows,
            columns=[
                "recommended_action",
                "eligible_customers",
                "at_risk_customers_targeted",
                "suppressed_customers",
                "pct_of_at_risk",
            ],
        )
        .sort_values("at_risk_customers_targeted", ascending=False)
        .reset_index(drop=True)
    )

    high_risk_rev = float(
        retention_df.loc[retention_df["risk_level"] == "High Risk", "monthly_revenue_at_risk"].sum()
    )
    at_risk_rev = float(retention_df["monthly_revenue_at_risk"].sum())

    return {
        "total_customers": total,
        "at_risk_count": int(len(at_risk)),
        "high_risk_count": int((retention_df["risk_level"] == "High Risk").sum()),
        "high_risk_monthly_revenue": round(high_risk_rev, 2),
        "total_at_risk_monthly_revenue": round(at_risk_rev, 2),
        "priority_summary_df": priority_summary_df,
        "action_summary_df": action_summary_df,
    }
