"""Reusable Exploratory Data Analysis (EDA) module for Customer Churn Intelligence."""

from __future__ import annotations

import json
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

CONTINUOUS_NUMERIC_COLS: list[str] = ["tenure", "MonthlyCharges", "TotalCharges"]

SERVICE_COLS: list[str] = [
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

DEMOGRAPHIC_COLS: list[str] = ["gender", "SeniorCitizen", "Partner", "Dependents"]
BILLING_CAT_COLS: list[str] = ["Contract", "PaperlessBilling", "PaymentMethod"]


def prepare_eda_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return an analysis-safe copy of df without mutating the input DataFrame.

    Converts TotalCharges whitespace-only strings to NaN and parses valid values
    as numeric for exploratory analysis only.
    """
    eda_df = df.copy()
    quality_notes: dict[str, Any] = {
        "total_charges_converted_from_string": False,
        "total_charges_whitespace_or_empty_to_nan": 0,
        "total_charges_total_missing": 0,
    }

    if "TotalCharges" in eda_df.columns:
        col = eda_df["TotalCharges"]
        if not pd.api.types.is_numeric_dtype(col):
            raw_str = col.astype("string")
            pre_na = int(col.isna().sum())
            stripped = raw_str.str.strip()
            blank_mask = stripped.notna() & (stripped == "")
            blank_count = int(blank_mask.sum())
            numeric_col = pd.to_numeric(stripped.replace("", pd.NA), errors="coerce")
            post_na = int(numeric_col.isna().sum())
            eda_df["TotalCharges"] = numeric_col
            quality_notes["total_charges_converted_from_string"] = True
            quality_notes["total_charges_whitespace_or_empty_to_nan"] = blank_count
            quality_notes["total_charges_total_missing"] = post_na
            quality_notes["total_charges_preexisting_nan"] = pre_na
        else:
            quality_notes["total_charges_total_missing"] = int(col.isna().sum())

    return eda_df, quality_notes


def compute_dataset_overview(
    eda_df: pd.DataFrame,
    target_col: str = "Churn",
    id_col: str = "customerID",
) -> dict[str, Any]:
    """Compute high-level dataset counts and overall churn/retention rates."""
    total_customers = int(len(eda_df))
    total_columns = int(eda_df.shape[1])

    continuous_cols = [c for c in CONTINUOUS_NUMERIC_COLS if c in eda_df.columns]
    # Count other numeric columns excluding SeniorCitizen (binary indicator) and ID
    other_num = [
        c
        for c in eda_df.select_dtypes(include=["number"]).columns
        if c not in continuous_cols and c != "SeniorCitizen" and c != id_col
    ]
    numerical_cols = continuous_cols + other_num
    categorical_cols = [
        c for c in eda_df.columns if c not in numerical_cols and c != id_col and c != target_col
    ]

    if target_col not in eda_df.columns or total_customers == 0:
        return {
            "total_customers": total_customers,
            "total_columns": total_columns,
            "numerical_column_count": len(numerical_cols),
            "categorical_column_count": len(categorical_cols),
            "numerical_columns": numerical_cols,
            "categorical_columns": categorical_cols,
            "churned_customers": 0,
            "retained_customers": 0,
            "churn_rate_pct": None,
            "retention_rate_pct": None,
            "target_present": target_col in eda_df.columns,
        }

    target_series = eda_df[target_col].astype("string").str.strip()
    churned = int((target_series == "Yes").sum())
    retained = int((target_series == "No").sum())
    valid_total = churned + retained

    churn_rate = round((churned / valid_total) * 100, 2) if valid_total > 0 else None
    retention_rate = round((retained / valid_total) * 100, 2) if valid_total > 0 else None

    return {
        "total_customers": total_customers,
        "total_columns": total_columns,
        "numerical_column_count": len(numerical_cols),
        "categorical_column_count": len(categorical_cols),
        "numerical_columns": numerical_cols,
        "categorical_columns": categorical_cols,
        "churned_customers": churned,
        "retained_customers": retained,
        "churn_rate_pct": churn_rate,
        "retention_rate_pct": retention_rate,
        "target_present": True,
    }


def compute_churn_summary(
    eda_df: pd.DataFrame,
    target_col: str = "Churn",
) -> dict[str, Any]:
    """Compute detailed target variable counts, percentages, and imbalance ratio."""
    overview = compute_dataset_overview(eda_df, target_col=target_col)
    churned = overview["churned_customers"]
    retained = overview["retained_customers"]
    ratio = round(retained / churned, 2) if churned > 0 else None
    return {
        "target_present": overview["target_present"],
        "churn_count": churned,
        "non_churn_count": retained,
        "churn_pct": overview["churn_rate_pct"],
        "retention_pct": overview["retention_rate_pct"],
        "imbalance_ratio_no_to_yes": ratio,
    }


def _describe_series(series: pd.Series) -> dict[str, Any]:
    """Return summary stats and IQR outlier counts for a numeric series."""
    clean = series.dropna()
    if len(clean) == 0:
        return {
            "count": 0,
            "missing": int(series.isna().sum()),
            "mean": None,
            "std": None,
            "min": None,
            "q25": None,
            "median": None,
            "q75": None,
            "max": None,
            "iqr_outlier_count": 0,
        }

    q25 = float(clean.quantile(0.25))
    median = float(clean.quantile(0.50))
    q75 = float(clean.quantile(0.75))
    iqr = q75 - q25
    lower = q25 - 1.5 * iqr
    upper = q75 + 1.5 * iqr
    outliers = int(((clean < lower) | (clean > upper)).sum())

    return {
        "count": int(clean.count()),
        "missing": int(series.isna().sum()),
        "mean": round(float(clean.mean()), 2),
        "std": round(float(clean.std(ddof=1)), 2) if len(clean) > 1 else 0.0,
        "min": round(float(clean.min()), 2),
        "q25": round(q25, 2),
        "median": round(median, 2),
        "q75": round(q75, 2),
        "max": round(float(clean.max()), 2),
        "iqr_outlier_count": outliers,
    }


def compute_numerical_summary(
    eda_df: pd.DataFrame,
    numeric_cols: list[str] | None = None,
    target_col: str = "Churn",
) -> dict[str, Any]:
    """Compute overall and by-Churn numerical summaries for continuous features."""
    if numeric_cols is None:
        numeric_cols = [c for c in CONTINUOUS_NUMERIC_COLS if c in eda_df.columns]

    result: dict[str, Any] = {}
    has_target = target_col in eda_df.columns and len(eda_df) > 0

    for col in numeric_cols:
        if col not in eda_df.columns or not pd.api.types.is_numeric_dtype(eda_df[col]):
            continue
        col_stats: dict[str, Any] = {"overall": _describe_series(eda_df[col])}
        if has_target:
            by_churn: dict[str, Any] = {}
            for label in ["Yes", "No"]:
                subset = eda_df.loc[eda_df[target_col] == label, col]
                by_churn[label] = _describe_series(subset)
            col_stats["by_churn"] = by_churn
        result[col] = col_stats

    return result


def compute_categorical_churn_rates(
    eda_df: pd.DataFrame,
    col: str,
    target_col: str = "Churn",
    sort_by: str = "churn_rate",
) -> pd.DataFrame:
    """Compute customer counts, churn counts, and churn/retention rates per category."""
    expected_cols = [
        "category",
        "customer_count",
        "churn_count",
        "retained_count",
        "churn_rate_pct",
        "retention_rate_pct",
        "pct_of_total",
    ]
    if col not in eda_df.columns or target_col not in eda_df.columns or len(eda_df) == 0:
        return pd.DataFrame(columns=expected_cols)

    working = eda_df[[col, target_col]].copy()
    working[col] = working[col].fillna("<Missing>").astype(str)
    if col == "SeniorCitizen":
        working[col] = working[col].replace({"0": "No (0)", "1": "Yes (1)"})

    working["_is_churn"] = (working[target_col].astype(str).str.strip() == "Yes").astype(int)
    working["_is_retained"] = (working[target_col].astype(str).str.strip() == "No").astype(int)

    grouped = (
        working.groupby(col, dropna=False, observed=False)
        .agg(
            customer_count=("_is_churn", "count"),
            churn_count=("_is_churn", "sum"),
            retained_count=("_is_retained", "sum"),
        )
        .reset_index()
        .rename(columns={col: "category"})
    )

    total_rows = len(working)
    valid_denom = grouped["churn_count"] + grouped["retained_count"]
    grouped["churn_rate_pct"] = np.where(
        valid_denom > 0, (grouped["churn_count"] / valid_denom) * 100, 0.0
    ).round(2)
    grouped["retention_rate_pct"] = np.where(
        valid_denom > 0, (grouped["retained_count"] / valid_denom) * 100, 0.0
    ).round(2)
    grouped["pct_of_total"] = ((grouped["customer_count"] / total_rows) * 100).round(2)

    if sort_by == "churn_rate":
        grouped = grouped.sort_values(
            ["churn_rate_pct", "customer_count"], ascending=[False, False]
        )
    elif sort_by == "customer_count":
        grouped = grouped.sort_values("customer_count", ascending=False)

    return grouped.reset_index(drop=True)


def compute_tenure_group_analysis(
    eda_df: pd.DataFrame,
    tenure_col: str = "tenure",
    target_col: str = "Churn",
) -> pd.DataFrame:
    """Group tenure into interpretable bands and compute churn rates per band.

    Bin definitions (inclusive upper bound):
    - '0-12 months': 0 <= tenure <= 12 (first-year / early-tenure)
    - '13-24 months': 12 < tenure <= 24
    - '25-48 months': 24 < tenure <= 48
    - '49-72+ months': tenure > 48
    """
    expected_cols = [
        "tenure_group",
        "customer_count",
        "churn_count",
        "retained_count",
        "churn_rate_pct",
        "retention_rate_pct",
        "pct_of_total",
    ]
    if tenure_col not in eda_df.columns or target_col not in eda_df.columns or len(eda_df) == 0:
        return pd.DataFrame(columns=expected_cols)

    max_tenure = float(eda_df[tenure_col].dropna().max()) if eda_df[tenure_col].notna().any() else 72.0
    upper_bound = max(72.0, max_tenure) + 1.0
    bins = [-0.1, 12.0, 24.0, 48.0, upper_bound]
    labels = ["0-12 months", "13-24 months", "25-48 months", "49-72+ months"]

    working = eda_df[[tenure_col, target_col]].copy()
    working["tenure_group"] = pd.cut(
        working[tenure_col], bins=bins, labels=labels, right=True, include_lowest=True
    )
    working["_is_churn"] = (working[target_col].astype(str).str.strip() == "Yes").astype(int)
    working["_is_retained"] = (working[target_col].astype(str).str.strip() == "No").astype(int)

    grouped = (
        working.groupby("tenure_group", observed=False)
        .agg(
            customer_count=("_is_churn", "count"),
            churn_count=("_is_churn", "sum"),
            retained_count=("_is_retained", "sum"),
        )
        .reset_index()
    )
    grouped["tenure_group"] = grouped["tenure_group"].astype(str)

    total_rows = len(working)
    valid_denom = grouped["churn_count"] + grouped["retained_count"]
    grouped["churn_rate_pct"] = np.where(
        valid_denom > 0, (grouped["churn_count"] / valid_denom) * 100, 0.0
    ).round(2)
    grouped["retention_rate_pct"] = np.where(
        valid_denom > 0, (grouped["retained_count"] / valid_denom) * 100, 0.0
    ).round(2)
    grouped["pct_of_total"] = ((grouped["customer_count"] / total_rows) * 100).round(2)
    return grouped


def compute_numerical_correlation(
    eda_df: pd.DataFrame,
    numeric_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Compute Pearson correlation matrix for continuous numerical columns only.

    Explicitly excludes customerID and integer-coded categorical columns (e.g. SeniorCitizen).
    """
    if numeric_cols is None:
        numeric_cols = [c for c in CONTINUOUS_NUMERIC_COLS if c in eda_df.columns]
    valid_cols = [
        c
        for c in numeric_cols
        if c in eda_df.columns and c != "customerID" and c != "SeniorCitizen"
        and pd.api.types.is_numeric_dtype(eda_df[c])
    ]
    if len(valid_cols) < 2 or len(eda_df) == 0:
        return pd.DataFrame()
    return eda_df[valid_cols].corr(method="pearson").round(4)


def compute_segment_analysis(
    eda_df: pd.DataFrame,
    group_cols: list[str],
    target_col: str = "Churn",
    min_count: int = 20,
) -> pd.DataFrame:
    """Compute churn rates for multi-attribute segments with at least min_count observations."""
    if (
        len(eda_df) == 0
        or target_col not in eda_df.columns
        or any(c not in eda_df.columns for c in group_cols)
    ):
        return pd.DataFrame(
            columns=group_cols + ["customer_count", "churn_count", "churn_rate_pct"]
        )

    working = eda_df[group_cols + [target_col]].copy()
    working["_is_churn"] = (working[target_col].astype(str).str.strip() == "Yes").astype(int)
    working["_is_retained"] = (working[target_col].astype(str).str.strip() == "No").astype(int)

    grouped = (
        working.groupby(group_cols, observed=False)
        .agg(
            customer_count=("_is_churn", "count"),
            churn_count=("_is_churn", "sum"),
            retained_count=("_is_retained", "sum"),
        )
        .reset_index()
    )
    grouped = grouped[grouped["customer_count"] >= min_count].copy()
    valid_denom = grouped["churn_count"] + grouped["retained_count"]
    grouped["churn_rate_pct"] = np.where(
        valid_denom > 0, (grouped["churn_count"] / valid_denom) * 100, 0.0
    ).round(2)
    return (
        grouped.drop(columns=["retained_count"])
        .sort_values("churn_rate_pct", ascending=False)
        .reset_index(drop=True)
    )


def run_full_eda(df: pd.DataFrame) -> dict[str, Any]:
    """Run the complete Phase 2 EDA pipeline and return JSON-serializable results."""
    eda_df, quality_notes = prepare_eda_dataframe(df)
    overview = compute_dataset_overview(eda_df)
    churn_summary = compute_churn_summary(eda_df)
    numerical_summary = compute_numerical_summary(eda_df)
    tenure_groups = compute_tenure_group_analysis(eda_df)
    corr_matrix = compute_numerical_correlation(eda_df)

    categorical_analyses: dict[str, list[dict[str, Any]]] = {}
    for col in BILLING_CAT_COLS + SERVICE_COLS + DEMOGRAPHIC_COLS:
        if col in eda_df.columns:
            cat_df = compute_categorical_churn_rates(eda_df, col)
            categorical_analyses[col] = cat_df.to_dict(orient="records")

    segments: dict[str, list[dict[str, Any]]] = {}
    if {"Contract", "tenure"}.issubset(eda_df.columns) and len(eda_df) > 0:
        seg_df = eda_df.copy()
        max_t = max(72.0, float(seg_df["tenure"].dropna().max() or 72.0)) + 1.0
        seg_df["tenure_group"] = pd.cut(
            seg_df["tenure"],
            bins=[-0.1, 12.0, 24.0, 48.0, max_t],
            labels=["0-12 months", "13-24 months", "25-48 months", "49-72+ months"],
        ).astype(str)
        segments["contract_by_tenure_group"] = compute_segment_analysis(
            seg_df, ["Contract", "tenure_group"], min_count=20
        ).to_dict(orient="records")

    if {"Contract", "PaymentMethod"}.issubset(eda_df.columns):
        segments["contract_by_payment_method"] = compute_segment_analysis(
            eda_df, ["Contract", "PaymentMethod"], min_count=20
        ).to_dict(orient="records")

    if {"InternetService", "TechSupport"}.issubset(eda_df.columns):
        segments["internet_service_by_tech_support"] = compute_segment_analysis(
            eda_df, ["InternetService", "TechSupport"], min_count=20
        ).to_dict(orient="records")

    return {
        "data_quality_notes": quality_notes,
        "dataset_overview": overview,
        "churn_summary": churn_summary,
        "numerical_summary": numerical_summary,
        "tenure_group_analysis": tenure_groups.to_dict(orient="records"),
        "categorical_analyses": categorical_analyses,
        "numerical_correlation": corr_matrix.to_dict() if not corr_matrix.empty else {},
        "segment_analyses": segments,
    }


# ---------------------------------------------------------------------------
# Static Matplotlib/Seaborn Chart Generation for Reports
# ---------------------------------------------------------------------------

def _configure_matplotlib_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
        }
    )


def _save_categorical_churn_chart(
    cat_df: pd.DataFrame,
    title: str,
    xlabel: str,
    out_path: Path,
    horizontal: bool = False,
) -> Path:
    """Save a bar chart showing churn rate (%) with customer counts annotated."""
    _configure_matplotlib_style()
    fig, ax = plt.subplots(figsize=(8.5, 4.8))

    if horizontal:
        plot_df = cat_df.sort_values("churn_rate_pct", ascending=True)
        bars = ax.barh(plot_df["category"], plot_df["churn_rate_pct"], color="#2b5c8f")
        ax.set_xlabel("Churn Rate (%)")
        ax.set_ylabel(xlabel)
        ax.set_xlim(0, max(plot_df["churn_rate_pct"].max() * 1.25, 10))
        for bar, (_, row) in zip(bars, plot_df.iterrows()):
            ax.text(
                bar.get_width() + 0.8,
                bar.get_y() + bar.get_height() / 2,
                f"{row['churn_rate_pct']:.1f}% (n={int(row['customer_count']):,})",
                va="center",
                fontsize=9,
            )
    else:
        bars = ax.bar(cat_df["category"], cat_df["churn_rate_pct"], color="#2b5c8f", width=0.55)
        ax.set_ylabel("Churn Rate (%)")
        ax.set_xlabel(xlabel)
        ax.set_ylim(0, max(cat_df["churn_rate_pct"].max() * 1.22, 10))
        for bar, (_, row) in zip(bars, cat_df.iterrows()):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.8,
                f"{row['churn_rate_pct']:.1f}%\n(n={int(row['customer_count']):,})",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.set_title(title)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_static_charts(eda_df: pd.DataFrame, output_dir: str | Path) -> list[Path]:
    """Generate and save all Phase 2 EDA static PNG charts."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib_style()
    saved_paths: list[Path] = []

    # 1. Churn distribution
    if "Churn" in eda_df.columns:
        vc = eda_df["Churn"].value_counts()
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        colors = ["#3b7a57" if idx == "No" else "#c0392b" for idx in vc.index]
        bars = ax.bar(vc.index.astype(str), vc.values, color=colors, width=0.5)
        total = vc.sum()
        ax.set_ylim(0, total * 0.9)
        for bar, val in zip(bars, vc.values):
            pct = (val / total) * 100
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + total * 0.015,
                f"{val:,} ({pct:.1f}%)",
                ha="center",
                fontsize=10,
            )
        ax.set_title("Customer Churn Distribution")
        ax.set_xlabel("Churn")
        ax.set_ylabel("Customer Count")
        plt.tight_layout()
        p = out_dir / "churn_distribution.png"
        fig.savefig(p, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(p)

    # 2. Tenure distribution
    if "tenure" in eda_df.columns:
        fig, ax = plt.subplots(figsize=(8.0, 4.5))
        sns.histplot(eda_df["tenure"].dropna(), bins=24, kde=False, color="#2b5c8f", ax=ax)
        ax.set_title("Customer Tenure Distribution (Months)")
        ax.set_xlabel("Tenure (Months)")
        ax.set_ylabel("Customer Count")
        plt.tight_layout()
        p = out_dir / "tenure_distribution.png"
        fig.savefig(p, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(p)

    # 3. Tenure vs Churn (tenure groups)
    tenure_df = compute_tenure_group_analysis(eda_df)
    if not tenure_df.empty:
        tenure_plot_df = tenure_df.rename(columns={"tenure_group": "category"})
        saved_paths.append(
            _save_categorical_churn_chart(
                tenure_plot_df,
                title="Churn Rate by Tenure Group",
                xlabel="Tenure Group",
                out_path=out_dir / "tenure_vs_churn.png",
                horizontal=False,
            )
        )

    # 4. Churn by Contract
    contract_df = compute_categorical_churn_rates(eda_df, "Contract")
    if not contract_df.empty:
        saved_paths.append(
            _save_categorical_churn_chart(
                contract_df,
                title="Churn Rate by Contract Type",
                xlabel="Contract Type",
                out_path=out_dir / "churn_by_contract.png",
                horizontal=False,
            )
        )

    # 5. MonthlyCharges by Churn
    if {"MonthlyCharges", "Churn"}.issubset(eda_df.columns):
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        sns.boxplot(
            data=eda_df,
            x="Churn",
            y="MonthlyCharges",
            hue="Churn",
            palette={"No": "#3b7a57", "Yes": "#c0392b"},
            legend=False,
            ax=ax,
        )
        ax.set_title("Monthly Charges Distribution by Churn Status")
        ax.set_xlabel("Churn")
        ax.set_ylabel("Monthly Charges ($)")
        plt.tight_layout()
        p = out_dir / "monthly_charges_by_churn.png"
        fig.savefig(p, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(p)

    # 6. TotalCharges by Churn
    if {"TotalCharges", "Churn"}.issubset(eda_df.columns):
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        sns.boxplot(
            data=eda_df.dropna(subset=["TotalCharges"]),
            x="Churn",
            y="TotalCharges",
            hue="Churn",
            palette={"No": "#3b7a57", "Yes": "#c0392b"},
            legend=False,
            ax=ax,
        )
        ax.set_title("Total Charges Distribution by Churn Status (Excludes 11 Missing)")
        ax.set_xlabel("Churn")
        ax.set_ylabel("Total Charges ($)")
        plt.tight_layout()
        p = out_dir / "total_charges_by_churn.png"
        fig.savefig(p, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(p)

    # 7. Churn by Payment Method
    pay_df = compute_categorical_churn_rates(eda_df, "PaymentMethod")
    if not pay_df.empty:
        saved_paths.append(
            _save_categorical_churn_chart(
                pay_df,
                title="Churn Rate by Payment Method",
                xlabel="Payment Method",
                out_path=out_dir / "churn_by_payment_method.png",
                horizontal=True,
            )
        )

    # 8. Churn by Internet Service
    net_df = compute_categorical_churn_rates(eda_df, "InternetService")
    if not net_df.empty:
        saved_paths.append(
            _save_categorical_churn_chart(
                net_df,
                title="Churn Rate by Internet Service Type",
                xlabel="Internet Service",
                out_path=out_dir / "churn_by_internet_service.png",
                horizontal=False,
            )
        )

    # 9. Churn by Tech Support
    tech_df = compute_categorical_churn_rates(eda_df, "TechSupport")
    if not tech_df.empty:
        saved_paths.append(
            _save_categorical_churn_chart(
                tech_df,
                title="Churn Rate by Tech Support Subscription",
                xlabel="Tech Support",
                out_path=out_dir / "churn_by_tech_support.png",
                horizontal=False,
            )
        )

    # 10. Numerical Correlation Heatmap
    corr_df = compute_numerical_correlation(eda_df)
    if not corr_df.empty:
        fig, ax = plt.subplots(figsize=(6.0, 4.8))
        sns.heatmap(
            corr_df,
            annot=True,
            fmt=".2f",
            cmap="Blues",
            vmin=-1,
            vmax=1,
            square=True,
            ax=ax,
        )
        ax.set_title("Pearson Correlation (Continuous Numerical Features)")
        plt.tight_layout()
        p = out_dir / "numerical_correlation_heatmap.png"
        fig.savefig(p, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(p)

    return saved_paths


# ---------------------------------------------------------------------------
# Interactive Plotly Chart Builders for Streamlit
# ---------------------------------------------------------------------------

def build_plotly_churn_bar(eda_df: pd.DataFrame) -> go.Figure:
    """Create an interactive bar chart for target class distribution."""
    vc = eda_df["Churn"].value_counts().reset_index()
    vc.columns = ["Churn", "Count"]
    total = vc["Count"].sum()
    vc["Percentage"] = ((vc["Count"] / total) * 100).round(2)
    vc["Label"] = vc.apply(lambda r: f"{r['Count']:,} ({r['Percentage']:.1f}%)", axis=1)
    fig = px.bar(
        vc,
        x="Churn",
        y="Count",
        color="Churn",
        text="Label",
        color_discrete_map={"No": "#3b7a57", "Yes": "#c0392b"},
        title="Target Distribution: Customer Churn",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False, yaxis_title="Customer Count", margin=dict(t=50, b=30))
    return fig


def build_plotly_categorical_churn_rate(
    cat_df: pd.DataFrame,
    title: str,
    category_label: str,
) -> go.Figure:
    """Create an interactive bar chart of churn rates with customer counts."""
    plot_df = cat_df.copy()
    plot_df["Text"] = plot_df.apply(
        lambda r: f"{r['churn_rate_pct']:.1f}% (n={int(r['customer_count']):,})", axis=1
    )
    fig = px.bar(
        plot_df,
        x="category",
        y="churn_rate_pct",
        text="Text",
        title=title,
        labels={"category": category_label, "churn_rate_pct": "Churn Rate (%)"},
    )
    fig.update_traces(marker_color="#2b5c8f", textposition="outside")
    fig.update_layout(
        yaxis_range=[0, max(float(plot_df["churn_rate_pct"].max()) * 1.25, 10)],
        margin=dict(t=50, b=30),
    )
    return fig


def build_plotly_numeric_by_churn(eda_df: pd.DataFrame, col: str) -> go.Figure:
    """Create an interactive box plot comparing a numerical feature by Churn."""
    plot_df = eda_df.dropna(subset=[col, "Churn"])
    fig = px.box(
        plot_df,
        x="Churn",
        y=col,
        color="Churn",
        color_discrete_map={"No": "#3b7a57", "Yes": "#c0392b"},
        title=f"{col} by Churn Status",
    )
    fig.update_layout(showlegend=False, margin=dict(t=50, b=30))
    return fig


def build_plotly_correlation_heatmap(corr_df: pd.DataFrame) -> go.Figure:
    """Create an interactive Pearson correlation heatmap."""
    fig = px.imshow(
        corr_df,
        text_auto=".2f",
        color_continuous_scale="Blues",
        zmin=-1,
        zmax=1,
        title="Pearson Correlation (Continuous Numerical Features)",
    )
    fig.update_layout(margin=dict(t=50, b=30))
    return fig


# ---------------------------------------------------------------------------
# Report Generation
# ---------------------------------------------------------------------------

def format_eda_markdown(eda_summary: dict[str, Any]) -> str:
    """Format computed EDA results into a comprehensive Markdown report."""
    ov = eda_summary["dataset_overview"]
    ch = eda_summary["churn_summary"]
    dq = eda_summary["data_quality_notes"]
    num = eda_summary["numerical_summary"]
    tenure_groups = eda_summary["tenure_group_analysis"]
    cats = eda_summary["categorical_analyses"]
    corr = eda_summary["numerical_correlation"]
    segs = eda_summary["segment_analyses"]

    lines: list[str] = [
        "# Exploratory Data Analysis (EDA) Report",
        "",
        "## 1. Dataset Overview",
        f"- **Total Customers:** {ov['total_customers']:,}",
        f"- **Total Columns:** {ov['total_columns']}",
        f"- **Continuous Numerical Columns ({ov['numerical_column_count']}):** {', '.join(ov['numerical_columns'])}",
        f"- **Categorical / Binary Indicator Columns ({ov['categorical_column_count']}):** {', '.join(ov['categorical_columns'])}",
        f"- **Churned Customers (`Yes`):** {ov['churned_customers']:,} ({ov['churn_rate_pct']}%)",
        f"- **Retained Customers (`No`):** {ov['retained_customers']:,} ({ov['retention_rate_pct']}%)",
        f"- **Class Imbalance Ratio (No : Yes):** {ch['imbalance_ratio_no_to_yes']} : 1",
        "",
        "## 2. Data Quality Considerations",
        "- Raw CSV (`data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`) was **not modified**.",
        f"- `TotalCharges` was originally stored as `object`/string and contained **{dq['total_charges_whitespace_or_empty_to_nan']}** whitespace-only/empty entries.",
        "- For EDA calculations, whitespace was stripped and blank entries were converted to `NaN` in an analysis-only copy without silent imputation.",
        "- Those 11 rows correspond to customers with `tenure == 0`; they are excluded only from `TotalCharges` numeric summaries/plots.",
        "- `SeniorCitizen` is integer-coded (`0`/`1`) and treated as a binary categorical indicator rather than a continuous variable.",
        "- `customerID` is a unique identifier and excluded from numerical correlation and predictive feature discussions.",
        "",
        "## 3. Numerical Feature Analysis",
        "| Feature | Segment | Count | Mean | Std | Min | 25% | Median | 75% | Max | IQR Outliers |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for feat, info in num.items():
        o = info["overall"]
        lines.append(
            f"| `{feat}` | Overall | {o['count']:,} | {o['mean']} | {o['std']} | {o['min']} | {o['q25']} | {o['median']} | {o['q75']} | {o['max']} | {o['iqr_outlier_count']} |"
        )
        for lbl in ["Yes", "No"]:
            if "by_churn" in info and lbl in info["by_churn"]:
                s = info["by_churn"][lbl]
                lines.append(
                    f"| `{feat}` | Churn={lbl} | {s['count']:,} | {s['mean']} | {s['std']} | {s['min']} | {s['q25']} | {s['median']} | {s['q75']} | {s['max']} | {s['iqr_outlier_count']} |"
                )

    lines.extend([
        "",
        "> **Outlier Note:** Any values flagged by the 1.5×IQR rule represent valid high-tenure/high-spend customer accounts in telecom billing and should be **retained** (or investigated) rather than deleted.",
        "",
        "## 4. Tenure Group Analysis",
        "Bins: `0-12 months` (early tenure), `13-24 months`, `25-48 months`, `49-72+ months`.",
        "",
        "| Tenure Group | Customers | Churned | Churn Rate (%) | Retention Rate (%) | Share of Base (%) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for row in tenure_groups:
        lines.append(
            f"| {row['tenure_group']} | {row['customer_count']:,} | {row['churn_count']:,} | {row['churn_rate_pct']:.2f}% | {row['retention_rate_pct']:.2f}% | {row['pct_of_total']:.2f}% |"
        )

    lines.extend(["", "## 5. Categorical Feature Churn Rates (Billing, Services & Demographics)"])
    for col, records in cats.items():
        lines.extend([
            f"### `{col}`",
            "| Category | Customers | Churned | Churn Rate (%) | Retention Rate (%) |",
            "|---|---:|---:|---:|---:|",
        ])
        for r in records:
            lines.append(
                f"| {r['category']} | {r['customer_count']:,} | {r['churn_count']:,} | {r['churn_rate_pct']:.2f}% | {r['retention_rate_pct']:.2f}% |"
            )
        lines.append("")

    lines.extend([
        "## 6. Numerical Correlation Matrix",
        "Computed using Pearson correlation on continuous numerical columns (`tenure`, `MonthlyCharges`, `TotalCharges`) only.",
        "",
    ])
    if corr:
        cols = list(corr.keys())
        lines.append("| Feature | " + " | ".join(cols) + " |")
        lines.append("|---|" + "|".join(["---:"] * len(cols)) + "|")
        for r_col in cols:
            vals = " | ".join(f"{corr[r_col][c_col]:.4f}" for c_col in cols)
            lines.append(f"| `{r_col}` | {vals} |")
        lines.append("")
        lines.append(
            "> **Limitation:** Pearson correlation captures only linear associations between continuous variables and does not imply causation or measure categorical feature associations."
        )

    lines.extend(["", "## 7. Multi-Attribute Segment Insights (Minimum Segment Size n >= 20)"])
    for seg_name, rows in segs.items():
        if not rows:
            continue
        lines.append(f"### `{seg_name}` (Top Segments by Churn Rate)")
        keys = [k for k in rows[0].keys() if k not in {"customer_count", "churn_count", "churn_rate_pct"}]
        lines.append("| " + " | ".join(keys) + " | Customers | Churned | Churn Rate (%) |")
        lines.append("|" + "|".join(["---"] * len(keys)) + "|---:|---:|---:|")
        for r in rows[:8]:
            key_vals = " | ".join(str(r[k]) for k in keys)
            lines.append(
                f"| {key_vals} | {r['customer_count']:,} | {r['churn_count']:,} | {r['churn_rate_pct']:.2f}% |"
            )
        lines.append("")

    return "\n".join(lines)


def save_eda_outputs(
    df: pd.DataFrame,
    output_dir: str | Path = "reports/eda",
) -> dict[str, Any]:
    """Run EDA, generate static charts, and write eda_summary.json and eda_report.md."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    eda_df, _ = prepare_eda_dataframe(df)
    summary = run_full_eda(df)
    chart_paths = generate_static_charts(eda_df, out_dir)

    json_path = out_dir / "eda_summary.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    md_path = out_dir / "eda_report.md"
    md_path.write_text(format_eda_markdown(summary), encoding="utf-8")

    return {
        "summary": summary,
        "json_path": json_path,
        "md_path": md_path,
        "chart_paths": chart_paths,
    }
