"""Customer Churn Prediction & Retention Intelligence System — Full Streamlit Dashboard (Phase 9)."""

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.data.audit import get_basic_info, get_data_quality_metrics
from src.data.cleaning import clean_telco_data
from src.features.engineering import add_engineered_features
from src.visualization.eda import (
    build_plotly_categorical_churn_rate,
    build_plotly_churn_bar,
    build_plotly_correlation_heatmap,
    build_plotly_numeric_by_churn,
    compute_categorical_churn_rates,
    compute_dataset_overview,
    compute_numerical_correlation,
    compute_numerical_summary,
    compute_segment_analysis,
    compute_tenure_group_analysis,
    prepare_eda_dataframe,
)
from src.visualization.model_evaluation import build_plotly_model_comparison
from src.visualization.optimization_charts import (
    build_plotly_final_comparison,
    build_plotly_threshold_tradeoff,
)

# Phase 6 — SHAP explainability imports
try:
    from src.models.explainability import (
        compute_global_importance,
        compute_shap_values_for_churn,
        explain_individual_customer,
        load_authoritative_model_and_threshold,
    )
    from src.visualization.shap_charts import (
        build_plotly_individual_contributions,
        build_plotly_shap_importance,
        build_plotly_shap_waterfall,
    )
    _SHAP_AVAILABLE = True
except ImportError:
    _SHAP_AVAILABLE = False

# Phase 7 — Risk stratification imports
try:
    from src.models.risk_stratification import (
        DEFAULT_LOW_RISK_MAX,
        RISK_LEVEL_ORDER,
        analyze_risk_distribution,
        build_customer_risk_table,
        classify_risk_level,
        load_risk_model_and_thresholds,
        score_customer_risk,
    )
    from src.visualization.risk_charts import (
        build_plotly_avg_prob_by_risk,
        build_plotly_contract_by_risk,
        build_plotly_risk_distribution,
        build_plotly_risk_percentage,
        build_plotly_risk_vs_monthly_charges,
        build_plotly_risk_vs_tenure,
    )
    _RISK_AVAILABLE = True
except ImportError:
    _RISK_AVAILABLE = False

# Phase 8 — Retention intelligence imports
try:
    from src.models.retention import (
        PRIORITY_ORDER,
        generate_retention_recommendations,
        summarize_retention_intelligence,
    )
    from src.visualization.retention_charts import (
        build_plotly_retention_action_counts,
        build_plotly_revenue_at_risk,
    )
    _RETENTION_AVAILABLE = True
except ImportError:
    _RETENTION_AVAILABLE = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_DATASET_PATH = RAW_DATA_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
AUDIT_JSON_PATH = PROJECT_ROOT / "data" / "audit" / "data_audit.json"
BASELINE_REPORTS_DIR = PROJECT_ROOT / "reports" / "models" / "baseline"
OPT_REPORTS_DIR = PROJECT_ROOT / "reports" / "models" / "optimization"
OPT_REV1_REPORTS_DIR = OPT_REPORTS_DIR / "revision_1"
EXPLAIN_REPORTS_DIR = PROJECT_ROOT / "reports" / "models" / "explainability"
RISK_REPORTS_DIR = PROJECT_ROOT / "reports" / "models" / "risk_stratification"
RETENTION_REPORTS_DIR = PROJECT_ROOT / "reports" / "models" / "retention"

_REVISION1_MODEL_PATH = PROJECT_ROOT / "models" / "optimized" / "revision_1" / "best_tuned_model_refit.joblib"
_REVISION1_THRESHOLD_PATH = PROJECT_ROOT / "models" / "optimized" / "revision_1" / "selected_threshold.json"

PAGE_TITLE = "Customer Churn Prediction & Retention Intelligence"

NAVIGATION_SECTIONS: dict[str, str] = {
    "Dashboard": "Executive overview of dataset health, model performance, risk segments, and retention exposure.",
    "Data Overview": "Dataset schema, missing-value and whitespace audit, and target class distribution.",
    "Exploratory Data Analysis": "Interactive distributions, correlations, and historical churn pattern discovery.",
    "Model Training & Comparison": "Phase 4 baseline benchmarks, Phase 5 tuning, and authoritative revision_1 evaluation.",
    "Customer Predictions": "Interactive single-customer churn scoring, risk tiering, and top driver breakdown.",
    "Churn Insights": "High-risk segment profiles combining EDA patterns, risk tiers, and global SHAP drivers.",
    "Explainability": "Global and individual SHAP explanations on the probability scale.",
    "Risk Stratification": "Low, Medium, and High risk segmentation and held-out test distribution.",
    "Retention Intelligence": "Prioritized retention plays, billing exposure, and customer targeting lists.",
}


def apply_base_styles() -> None:
    """Apply clean, consistent typography and spacing styles."""
    st.markdown(
        """
        <style>
            .block-container {
                padding-top: 1.75rem;
                padding-bottom: 2rem;
                max-width: 1180px;
            }
            .section-card {
                border: 1px solid rgba(128, 128, 128, 0.25);
                border-radius: 6px;
                padding: 0.9rem 1.1rem;
                margin-bottom: 0.75rem;
            }
            .section-card h4 {
                margin: 0 0 0.3rem 0;
                font-size: 0.98rem;
                font-weight: 600;
            }
            .section-card p {
                margin: 0;
                font-size: 0.88rem;
                opacity: 0.85;
            }
            .status-label {
                font-size: 0.82rem;
                font-weight: 600;
                letter-spacing: 0.03em;
                text-transform: uppercase;
                opacity: 0.7;
                margin-bottom: 0.25rem;
            }
            .workflow-cue {
                font-size: 0.85rem;
                opacity: 0.78;
                margin-bottom: 0.75rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str, workflow_cue: str | None = None) -> None:
    """Render a consistent page header and optional analytical workflow cue."""
    st.subheader(title)
    st.write(subtitle)
    if workflow_cue:
        st.markdown(f'<div class="workflow-cue">{workflow_cue}</div>', unsafe_allow_html=True)


def _locate_dataset() -> Path | None:
    """Locate the raw CSV dataset without assuming an exact filename."""
    if DEFAULT_DATASET_PATH.exists():
        return DEFAULT_DATASET_PATH
    if RAW_DATA_DIR.exists():
        csvs = sorted(RAW_DATA_DIR.glob("*.csv"))
        if csvs:
            return csvs[0]
    return None


@st.cache_data(show_spinner=False)
def load_raw_dataset(path_str: str) -> pd.DataFrame:
    """Load the raw dataset CSV into a DataFrame."""
    return pd.read_csv(path_str)


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_csv_if_exists(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_resource(show_spinner="Loading authoritative model …")
def _load_shap_model():
    """Cache the Phase 5 revision_1 pipeline and threshold (loaded once per session)."""
    return load_authoritative_model_and_threshold(_REVISION1_MODEL_PATH, _REVISION1_THRESHOLD_PATH)


@st.cache_data(show_spinner="Computing SHAP values …")
def _cached_shap_result(_pipeline_hash: int, dataset_path_str: str):
    """Compute SHAP values on a 500-row sample of X_train (cached across reruns)."""
    from src.preprocessing.pipeline import separate_features_target_ids, split_train_test

    pipeline, _ = _load_shap_model()
    raw_df = pd.read_csv(dataset_path_str)
    cleaned, _ = clean_telco_data(raw_df)
    eng = add_engineered_features(cleaned)
    X, y, ids = separate_features_target_ids(eng)
    split = split_train_test(X, y, ids, test_size=0.2, random_state=42)
    X_train = split["X_train"]
    X_test = split["X_test"]
    y_test = split["y_test"]
    shap_result = compute_shap_values_for_churn(pipeline, X_train, sample_size=500, random_state=42)
    importance_df = compute_global_importance(
        shap_result["shap_values"],
        shap_result["X_transformed"],
        shap_result["feature_names"],
        shap_result["readable_feature_names"],
    )
    return shap_result, importance_df, X_test, y_test, ids


@st.cache_data(show_spinner="Scoring customer risk segments …")
def _cached_risk_scoring(dataset_path_str: str, scope: str):
    """Score customers using the Phase 5 revision_1 model without retraining."""
    from src.preprocessing.pipeline import separate_features_target_ids, split_train_test

    pipeline, thresholds = load_risk_model_and_thresholds(
        _REVISION1_MODEL_PATH, _REVISION1_THRESHOLD_PATH, low_max=DEFAULT_LOW_RISK_MAX
    )
    raw_df = pd.read_csv(dataset_path_str)
    cleaned_df, _ = clean_telco_data(raw_df)
    eng_df = add_engineered_features(cleaned_df)
    X, y, ids = separate_features_target_ids(eng_df)

    if scope == "Held-Out Test Set (n = 1,409)":
        split = split_train_test(X, y, ids, test_size=0.2, random_state=42)
        scored_df = score_customer_risk(
            pipeline,
            split["X_test"],
            customer_ids=split["ids_test"],
            actual_churn=split["y_test"],
            thresholds=thresholds,
        )
    else:
        scored_df = score_customer_risk(
            pipeline,
            X,
            customer_ids=ids,
            actual_churn=y,
            thresholds=thresholds,
        )

    analysis = analyze_risk_distribution(scored_df)
    return scored_df, analysis, thresholds


def render_sidebar(dataset_found: bool) -> str:
    """Render sidebar navigation and return the selected section name."""
    with st.sidebar:
        st.markdown("### Navigation")
        selected = st.radio(
            label="Select a module",
            options=list(NAVIGATION_SECTIONS.keys()),
            label_visibility="collapsed",
        )
        st.divider()
        st.markdown('<div class="status-label">System Status</div>', unsafe_allow_html=True)
        st.caption("Phase 9: Integrated Analytics Dashboard")
        st.caption(f"Dataset: {'Available' if dataset_found else 'Missing'}")
        st.caption(
            f"Model (rev_1): {'Loaded' if _REVISION1_MODEL_PATH.exists() else 'Missing'}"
        )
        st.divider()
        st.markdown('<div class="status-label">Workflow</div>', unsafe_allow_html=True)
        st.caption(
            "Data → EDA → Modeling → Predictions → Insights → Explainability → Risk → Retention"
        )
    return selected


def render_dashboard(dataset_path: Path | None) -> None:
    """Render the Executive Overview page backed strictly by real dataset and report artifacts."""
    render_page_header(
        "Executive Dashboard",
        "End-to-end overview of historical customer churn, authoritative model performance, "
        "key drivers, risk segments, and retention billing exposure.",
        "Workflow: Data Overview → EDA → Model Comparison → Customer Predictions → Churn Insights → Explainability → Risk Stratification → Retention Intelligence",
    )

    if dataset_path is None or not dataset_path.exists():
        st.warning("Raw dataset not found in `data/raw/`. Dataset-level KPIs are unavailable.")
        return

    raw_df = load_raw_dataset(str(dataset_path))
    eda_df, _ = prepare_eda_dataframe(raw_df)
    ov = compute_dataset_overview(eda_df)

    rev1_comp = _load_csv_if_exists(OPT_REV1_REPORTS_DIR / "revision_1_test_comparison.csv")
    shap_imp = _load_csv_if_exists(EXPLAIN_REPORTS_DIR / "shap_importance.csv")
    risk_sum = _load_csv_if_exists(RISK_REPORTS_DIR / "risk_segment_summary.csv")
    ret_meta = _load_json_if_exists(RETENTION_REPORTS_DIR / "retention_metadata.json")

    st.markdown("#### Historical Dataset & Model Snapshot")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Customers (Dataset)", f"{ov['total_customers']:,}", f"{ov['total_columns']} columns")
    k2.metric(
        "Historical Churn Rate",
        f"{ov['churn_rate_pct']}%" if ov["churn_rate_pct"] is not None else "N/A",
        f"{ov['churned_customers']:,} churned",
    )

    if rev1_comp is not None and not rev1_comp.empty:
        final_row = rev1_comp.iloc[-1]
        k3.metric(
            "Final Model ROC-AUC (Test)",
            f"{float(final_row['roc_auc']):.4f}",
            f"F1: {float(final_row['f1_score']):.4f} @ t={float(final_row['threshold']):.2f}",
        )
    else:
        k3.metric("Final Model ROC-AUC (Test)", "Unavailable")

    if ret_meta is not None:
        k4.metric(
            "High-Risk Billing Exposure (Test)",
            f"${float(ret_meta['high_risk_monthly_revenue']):,.2f}/mo",
            f"{int(ret_meta['high_risk_count']):,} High-Risk customers",
        )
    else:
        k4.metric("High-Risk Billing Exposure (Test)", "Unavailable")

    st.caption(
        "> **Metric Distinction:** *Historical Churn Rate* (26.54%) is the observed dataset baseline. "
        "*Model ROC-AUC / F1* measure held-out classification performance (`n = 1,409`). "
        "*Billing Exposure* is current monthly revenue of uncalibrated High-Risk test customers — not guaranteed loss or savings."
    )

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("#### Historical Churn Distribution")
        st.plotly_chart(build_plotly_churn_bar(eda_df), use_container_width=True)

    with c_right:
        st.markdown("#### Held-Out Test Risk Distribution (Phase 7)")
        if risk_sum is not None and not risk_sum.empty and _RISK_AVAILABLE:
            st.plotly_chart(build_plotly_risk_percentage(risk_sum), use_container_width=True)
        else:
            st.info("Run `python scripts/run_risk_stratification.py` to populate risk segment charts.")

    c_bot1, c_bot2 = st.columns(2)
    with c_bot1:
        st.markdown("#### Top 5 Global SHAP Drivers (Phase 6)")
        if shap_imp is not None and not shap_imp.empty:
            st.dataframe(
                shap_imp.head(5)[["rank", "feature_label", "mean_abs_shap", "direction_summary"]].rename(
                    columns={
                        "rank": "Rank",
                        "feature_label": "Feature",
                        "mean_abs_shap": "Mean |SHAP|",
                        "direction_summary": "Model Influence",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("Run `python scripts/run_shap.py` to generate global SHAP feature importance.")

    with c_bot2:
        st.markdown("#### Held-Out Test Risk Segment Summary")
        if risk_sum is not None and not risk_sum.empty:
            st.dataframe(
                risk_sum[
                    ["risk_level", "customer_count", "customer_pct", "avg_churn_probability_pct", "actual_churn_rate_pct"]
                ].rename(
                    columns={
                        "risk_level": "Risk Segment",
                        "customer_count": "Customers",
                        "customer_pct": "Share (%)",
                        "avg_churn_probability_pct": "Avg Pred Prob (%)",
                        "actual_churn_rate_pct": "Actual Churn (%)",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("Run `python scripts/run_risk_stratification.py` to generate risk summary.")


def render_data_overview_page(dataset_path: Path | None) -> None:
    """Render Phase 1 Data Overview & Audit page reusing src/data/audit.py."""
    render_page_header(
        "Data Overview & Quality Audit",
        "Inspect raw dataset dimensions, schema, whitespace/missing-value audit, and target distribution.",
        "Step 1 of Workflow → Next: Exploratory Data Analysis",
    )

    if dataset_path is None or not dataset_path.exists():
        st.warning("Dataset not found in `data/raw/`.")
        return

    raw_df = load_raw_dataset(str(dataset_path))
    basic = get_basic_info(raw_df)
    dq = get_data_quality_metrics(raw_df)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{basic['num_rows']:,}")
    c2.metric("Columns", f"{basic['num_columns']}")
    c3.metric("Duplicate Rows", f"{dq['duplicate_rows']}")
    c4.metric("Memory", f"{basic['memory_mb']:.2f} MB")

    ws_counts = dq.get("whitespace_only_counts", {})
    non_zero_ws = {k: v for k, v in ws_counts.items() if v > 0}
    if non_zero_ws:
        st.info(
            f"Data Quality Finding: Whitespace-only text entries detected in `{list(non_zero_ws.keys())[0]}` "
            f"({list(non_zero_ws.values())[0]} rows). Phase 3 cleaning coerces these to `NaN` for median imputation "
            "without mutating the raw CSV."
        )

    schema_df = pd.DataFrame(
        {
            "Column": basic["columns"],
            "Raw Dtype": [basic["dtypes"][c] for c in basic["columns"]],
            "Null Count": [dq["missing_counts"][c] for c in basic["columns"]],
            "Whitespace-Only": [ws_counts.get(c, 0) for c in basic["columns"]],
            "Unique Values": [dq["unique_counts"][c] for c in basic["columns"]],
        }
    )
    st.markdown("#### Schema & Quality Summary")
    st.dataframe(schema_df, use_container_width=True, hide_index=True)

    with st.expander("Preview Raw Records (First 20 Rows)"):
        st.dataframe(raw_df.head(20), use_container_width=True, hide_index=True)


def render_eda_page(dataset_path: Path | None) -> None:
    """Render the Exploratory Data Analysis module using real dataset computations."""
    render_page_header(
        "Exploratory Data Analysis",
        "Historical churn distributions, numerical summaries, category rates, and correlation analysis.",
        "Step 2 of Workflow → Next: Model Training & Comparison",
    )
    if dataset_path is None or not dataset_path.exists():
        st.warning(
            "Dataset not found in `data/raw/`. Place the Telco Customer Churn CSV "
            "in `data/raw/` to run exploratory data analysis."
        )
        return

    try:
        raw_df = load_raw_dataset(str(dataset_path))
    except Exception as exc:
        st.error(f"Failed to load dataset `{dataset_path.name}`: {exc}")
        return

    if raw_df.empty:
        st.warning(f"Loaded dataset `{dataset_path.name}` is empty.")
        return

    eda_df, dq = prepare_eda_dataframe(raw_df)
    ov = compute_dataset_overview(eda_df)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Customers", f"{ov['total_customers']:,}")
    c2.metric("Total Columns", f"{ov['total_columns']}")
    c3.metric(
        "Churned Customers",
        f"{ov['churned_customers']:,}",
        f"{ov['churn_rate_pct']}%" if ov["churn_rate_pct"] is not None else None,
    )
    c4.metric(
        "Retained Customers",
        f"{ov['retained_customers']:,}",
        f"{ov['retention_rate_pct']}%" if ov["retention_rate_pct"] is not None else None,
    )

    if dq["total_charges_whitespace_or_empty_to_nan"] > 0:
        st.info(
            f"Data Quality Note: `TotalCharges` contained "
            f"{dq['total_charges_whitespace_or_empty_to_nan']} whitespace-only/empty "
            "entries stored as text. For EDA only, these were converted to missing "
            "values (`NaN`) in an analysis copy without modifying the raw CSV."
        )

    col_left, col_right = st.columns(2)
    with col_left:
        st.plotly_chart(build_plotly_churn_bar(eda_df), use_container_width=True)
    with col_right:
        tenure_df = compute_tenure_group_analysis(eda_df)
        tenure_plot = tenure_df.rename(columns={"tenure_group": "category"})
        st.plotly_chart(
            build_plotly_categorical_churn_rate(
                tenure_plot, "Churn Rate by Tenure Group", "Tenure Group"
            ),
            use_container_width=True,
        )

    st.markdown("#### Numerical Feature Distributions & Summaries")
    num_summary = compute_numerical_summary(eda_df)
    num_choice = st.selectbox(
        "Select numerical feature",
        options=[c for c in ["tenure", "MonthlyCharges", "TotalCharges"] if c in eda_df.columns],
    )
    n_col1, n_col2 = st.columns([3, 2])
    with n_col1:
        st.plotly_chart(build_plotly_numeric_by_churn(eda_df, num_choice), use_container_width=True)
    with n_col2:
        if num_choice in num_summary:
            overall_stats = num_summary[num_choice]["overall"]
            st.dataframe(
                pd.DataFrame([overall_stats]).T.rename(columns={0: num_choice}),
                use_container_width=True,
            )

    st.markdown("#### Churn Rate by Category (Contract, Billing, Services & Demographics)")
    cat_options = [
        c
        for c in [
            "Contract",
            "PaymentMethod",
            "PaperlessBilling",
            "InternetService",
            "TechSupport",
            "OnlineSecurity",
            "PhoneService",
            "MultipleLines",
            "OnlineBackup",
            "DeviceProtection",
            "StreamingTV",
            "StreamingMovies",
            "SeniorCitizen",
            "Partner",
            "Dependents",
            "gender",
        ]
        if c in eda_df.columns
    ]
    selected_cat = st.selectbox("Select categorical feature", options=cat_options)
    cat_df = compute_categorical_churn_rates(eda_df, selected_cat)
    st.plotly_chart(
        build_plotly_categorical_churn_rate(
            cat_df, f"Churn Rate by {selected_cat}", selected_cat
        ),
        use_container_width=True,
    )
    st.dataframe(cat_df, use_container_width=True, hide_index=True)

    corr_col, seg_col = st.columns(2)
    with corr_col:
        st.markdown("#### Continuous Numerical Correlation")
        corr_df = compute_numerical_correlation(eda_df)
        if not corr_df.empty:
            st.plotly_chart(build_plotly_correlation_heatmap(corr_df), use_container_width=True)
            st.caption(
                "Pearson correlation covers continuous features only (`tenure`, "
                "`MonthlyCharges`, `TotalCharges`), excluding `customerID` and `SeniorCitizen`."
            )
    with seg_col:
        st.markdown("#### High-Risk Segment Highlights (Contract × Internet Service)")
        if {"Contract", "InternetService"}.issubset(eda_df.columns):
            seg_df = compute_segment_analysis(eda_df, ["Contract", "InternetService"], min_count=20)
            st.dataframe(seg_df, use_container_width=True, hide_index=True)


def render_baseline_models_page() -> None:
    """Render read-only Phase 4 Baseline, Phase 5 Optimization, and Phase 5 revision_1 results."""
    render_page_header(
        "Model Training & Comparison",
        "Compare Phase 4 baseline models, Phase 5 hyperparameter tuning, and the authoritative revision_1 evaluation.",
        "Step 3 of Workflow → Next: Customer Predictions & Explainability",
    )

    view_mode = st.radio(
        "Select Experiment Phase",
        options=[
            "Phase 5 (revision_1): Authoritative Final Model",
            "Phase 5: Original Optimization & Thresholds",
            "Phase 4: Baseline Models",
        ],
        horizontal=True,
    )

    if view_mode == "Phase 5 (revision_1): Authoritative Final Model":
        comp_path = OPT_REV1_REPORTS_DIR / "revision_1_test_comparison.csv"
        val_th_path = OPT_REV1_REPORTS_DIR / "validation_threshold_analysis.csv"
        dev_cv_path = OPT_REV1_REPORTS_DIR / "dev_cv_summary.csv"
        meta_path = OPT_REV1_REPORTS_DIR / "revision_1_metrics.json"

        if not all(p.exists() for p in [comp_path, val_th_path, dev_cv_path, meta_path]):
            st.warning("Phase 5 revision_1 artifacts not found. Run `python scripts/run_optimization_revision.py`.")
            return

        comp_df = pd.read_csv(comp_path)
        val_th_df = pd.read_csv(val_th_path)
        dev_cv_df = pd.read_csv(dev_cv_path)
        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)

        st.info(
            f"**Authoritative Model:** `{meta['best_model_name']}`  |  "
            f"**Params:** `{meta['best_params']}`  |  "
            f"**Validation-Selected Threshold:** `{meta['selected_threshold']:.2f}`"
        )
        st.markdown("#### Held-Out Test Set Comparison (`n = 1,409`)")
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Validation Threshold Trade-off")
            st.plotly_chart(
                build_plotly_threshold_tradeoff(val_th_df, float(meta["selected_threshold"])),
                use_container_width=True,
            )
        with c2:
            st.markdown("#### Development 5-Fold CV Summary")
            st.dataframe(dev_cv_df, use_container_width=True, hide_index=True)
        return

    if view_mode == "Phase 5: Original Optimization & Thresholds":
        cw_path = OPT_REPORTS_DIR / "class_weight_comparison.csv"
        cv_path = OPT_REPORTS_DIR / "cv_summary.csv"
        th_path = OPT_REPORTS_DIR / "threshold_analysis.csv"
        fin_path = OPT_REPORTS_DIR / "final_test_comparison.csv"
        meta_path = OPT_REPORTS_DIR / "selected_model_metrics.json"

        if not all(p.exists() for p in [cw_path, cv_path, th_path, fin_path, meta_path]):
            st.warning(
                "Phase 5 optimization artifacts have not been generated yet. "
                "Run `python scripts/run_optimization.py` first."
            )
            return

        cw_df = pd.read_csv(cw_path)
        cv_df = pd.read_csv(cv_path)
        th_df = pd.read_csv(th_path)
        fin_df = pd.read_csv(fin_path)
        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)

        st.info(
            f"Selected Model: **{meta['best_tuned_model']}** | "
            f"Best CV Params: `{meta['best_params']}` | "
            f"Selected OOF F1 Threshold: **{meta['selected_threshold']:.2f}**"
        )
        st.markdown("#### Final Held-Out Test Comparison (n = 1,409)")
        st.dataframe(fin_df, use_container_width=True, hide_index=True)
        st.plotly_chart(build_plotly_final_comparison(fin_df), use_container_width=True)

        st.markdown("#### Decision Threshold Trade-off (Training OOF Predictions)")
        st.plotly_chart(
            build_plotly_threshold_tradeoff(th_df, float(meta["selected_threshold"])),
            use_container_width=True,
        )

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Class-Weight Experiment (5-Fold CV)")
            st.dataframe(cw_df, use_container_width=True, hide_index=True)
        with c2:
            st.markdown("#### Tuned Model CV Summary (5-Fold CV)")
            st.dataframe(cv_df, use_container_width=True, hide_index=True)

        st.caption(
            "Limitation: Original Phase 5 threshold selection used 5-fold OOF training predictions; "
            "see `revision_1` for the independent validation-split threshold audit."
        )
        return

    comp_path = BASELINE_REPORTS_DIR / "baseline_model_comparison.csv"
    metrics_path = BASELINE_REPORTS_DIR / "baseline_metrics.json"
    if not comp_path.exists() or not metrics_path.exists():
        st.warning("Baseline evaluation artifacts not found. Run `python scripts/run_baseline.py` first.")
        return

    comp_df = pd.read_csv(comp_path)
    with metrics_path.open("r", encoding="utf-8") as f:
        metrics_data = json.load(f)

    st.info("Evaluation on held-out 20% stratified test set (1,409 customers; positive class: Churn = Yes).")
    st.dataframe(comp_df, use_container_width=True, hide_index=True)
    st.plotly_chart(build_plotly_model_comparison(comp_df), use_container_width=True)

    st.markdown("#### Confusion Matrices (TN / FP / FN / TP)")
    cm_rows = []
    for name, res in metrics_data.items():
        cm = res["confusion_matrix"]
        cm_rows.append(
            {
                "Model": name,
                "TN (No→No)": cm[0][0],
                "FP (No→Yes)": cm[0][1],
                "FN (Yes→No)": cm[1][0],
                "TP (Yes→Yes)": cm[1][1],
            }
        )
    st.dataframe(pd.DataFrame(cm_rows), use_container_width=True, hide_index=True)


def render_customer_predictions_page(dataset_path: Path | None) -> None:
    """Interactive single-customer scoring using the Phase 5 revision_1 pipeline."""
    render_page_header(
        "Customer Predictions",
        "Score an individual customer profile using the Phase 5 revision_1 pipeline, "
        "classify risk tier, and inspect model drivers and retention actions.",
        "Step 4 of Workflow → Connects Modeling, Explainability, Risk Stratification, and Retention",
    )

    if not (_SHAP_AVAILABLE and _RISK_AVAILABLE and _RETENTION_AVAILABLE):
        st.error("Required modeling, risk, or retention modules are unavailable.")
        return

    if not _REVISION1_MODEL_PATH.exists() or not _REVISION1_THRESHOLD_PATH.exists():
        st.warning("Phase 5 revision_1 model artifacts not found.")
        return

    pipeline, thresholds = load_risk_model_and_thresholds(
        _REVISION1_MODEL_PATH, _REVISION1_THRESHOLD_PATH, low_max=DEFAULT_LOW_RISK_MAX
    )

    with st.form("customer_prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            tenure = st.number_input("Tenure (Months)", min_value=0, max_value=100, value=6, step=1)
            monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=250.0, value=85.0, step=1.0)
            total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=15000.0, value=510.0, step=10.0)
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            payment_method = st.selectbox(
                "Payment Method",
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
            )
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
        with c2:
            internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
            online_sec = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
            online_bak = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
            dev_prot = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
            tech_supp = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
            streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        with c3:
            streaming_mov = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
            senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda v: "Yes (1)" if v == 1 else "No (0)")
            partner = st.selectbox("Partner", ["No", "Yes"])
            dependents = st.selectbox("Dependents", ["No", "Yes"])
            gender = st.selectbox("Gender", ["Female", "Male"])

        submitted = st.form_submit_button("Predict Customer Churn Risk")

    input_df = pd.DataFrame(
        [
            {
                "customerID": "CUSTOM-INPUT",
                "gender": gender,
                "SeniorCitizen": int(senior),
                "Partner": partner,
                "Dependents": dependents,
                "tenure": float(tenure),
                "PhoneService": phone_service,
                "MultipleLines": multiple_lines,
                "InternetService": internet,
                "OnlineSecurity": online_sec,
                "OnlineBackup": online_bak,
                "DeviceProtection": dev_prot,
                "TechSupport": tech_supp,
                "StreamingTV": streaming_tv,
                "StreamingMovies": streaming_mov,
                "Contract": contract,
                "PaperlessBilling": paperless,
                "PaymentMethod": payment_method,
                "MonthlyCharges": float(monthly_charges),
                "TotalCharges": float(total_charges),
            }
        ]
    )

    if submitted or True:
        scored = score_customer_risk(pipeline, input_df, thresholds=thresholds)
        rec_df = generate_retention_recommendations(scored, max_actions=None)
        prob = float(scored.loc[0, "churn_probability"])
        risk_lvl = str(scored.loc[0, "risk_level"])
        pred_cls = "Churn Risk (Yes)" if prob >= thresholds.high_min else "Retained (No)"

        m1, m2, m3 = st.columns(3)
        m1.metric("Model Score (Churn = Yes)", f"{prob:.1%}")
        m2.metric("Decision @ t=0.60", pred_cls)
        m3.metric("Risk Segment", risk_lvl)

        st.caption(
            "> **Interpretation Note:** The score above is produced by the `class_weight='balanced'` "
            "Random Forest and is **not** a calibrated real-world probability. Use the risk segment "
            "for relative prioritization rather than treating the percentage as a guaranteed churn rate."
        )

        st.markdown("#### Recommended Retention Plays")
        for act in str(rec_df.loc[0, "recommended_actions"]).split(" | "):
            st.markdown(f"- {act}")

        eng_input = add_engineered_features(input_df).drop(columns=["customerID"])
        indiv = explain_individual_customer(
            pipeline, eng_input, customer_id="CUSTOM-INPUT", threshold=thresholds.high_min
        )
        st.plotly_chart(build_plotly_shap_waterfall(indiv, top_n=8), use_container_width=True)


def render_churn_insights_page(dataset_path: Path | None) -> None:
    """Synthesize key churn patterns and high-risk profiles from EDA, SHAP, and Risk Stratification."""
    render_page_header(
        "Churn Insights & High-Risk Profiles",
        "Key behavioral, contract, and billing patterns associated with customer attrition across EDA, SHAP, and Risk Stratification.",
        "Step 5 of Workflow → Next: Detailed SHAP Explainability",
    )

    if dataset_path is None or not dataset_path.exists():
        st.warning("Dataset not found in `data/raw/`.")
        return

    raw_df = load_raw_dataset(str(dataset_path))
    eda_df, _ = prepare_eda_dataframe(raw_df)
    shap_imp = _load_csv_if_exists(EXPLAIN_REPORTS_DIR / "shap_importance.csv")
    risk_sum = _load_csv_if_exists(RISK_REPORTS_DIR / "risk_segment_summary.csv")
    contract_risk = _load_csv_if_exists(RISK_REPORTS_DIR / "contract_by_risk_summary.csv")

    st.markdown("#### High-Risk Segment Profiles (Historical EDA: Contract × Internet Service)")
    seg_eda = compute_segment_analysis(eda_df, ["Contract", "InternetService"], min_count=20)
    st.dataframe(seg_eda, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Top 10 Model Drivers (Global SHAP)")
        if shap_imp is not None and not shap_imp.empty:
            st.dataframe(
                shap_imp.head(10)[["rank", "feature_label", "mean_abs_shap", "direction_summary"]],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("Run `python scripts/run_shap.py` to generate global SHAP rankings.")

    with c2:
        st.markdown("#### Risk Segment Characteristics (Held-Out Test)")
        if risk_sum is not None and not risk_sum.empty:
            st.dataframe(
                risk_sum[["risk_level", "customer_count", "avg_tenure", "avg_monthly_charges", "actual_churn_rate_pct"]],
                use_container_width=True,
                hide_index=True,
            )
        if contract_risk is not None and not contract_risk.empty and _RISK_AVAILABLE:
            st.plotly_chart(build_plotly_contract_by_risk(contract_risk), use_container_width=True)

    st.caption(
        "> **Association vs. Causation:** Insights above describe historical associations and model feature "
        "influences; they do not establish causal proof that changing one attribute alone prevents churn."
    )


def render_explainability_page(dataset_path: Path | None) -> None:
    """Render the Phase 6 SHAP Explainability page (global & individual)."""
    render_page_header(
        "Model Explainability (SHAP)",
        "Global feature importance and individual customer SHAP waterfall explanations on the probability scale.",
        "Step 6 of Workflow → Next: Risk Stratification",
    )

    if not _SHAP_AVAILABLE:
        st.error(
            "SHAP explainability modules are not available. "
            "Install requirements: `pip install shap` and check `src/models/explainability.py`."
        )
        return

    if not _REVISION1_MODEL_PATH.exists() or not _REVISION1_THRESHOLD_PATH.exists():
        st.warning(
            "Phase 5 revision_1 model artifacts not found. "
            "Run `python scripts/run_optimization_revision.py` to generate them."
        )
        return

    if dataset_path is None or not dataset_path.exists():
        st.warning(
            "Dataset not found in `data/raw/`. "
            "Place the Telco Customer Churn CSV in `data/raw/` to run SHAP analysis."
        )
        return

    try:
        pipeline, threshold = _load_shap_model()
    except Exception as exc:
        st.error(f"Failed to load model: {exc}")
        return

    st.info(
        f"**Selected model:** Phase 5 revision_1 Random Forest  |  "
        f"**Decision threshold:** {threshold:.2f}  |  "
        f"**Explained class:** Churn = Yes (Probability Scale)"
    )

    try:
        pipeline_hash = id(pipeline)
        shap_result, importance_df, X_test, y_test, ids = _cached_shap_result(
            pipeline_hash, str(dataset_path)
        )
    except Exception as exc:
        st.error(f"SHAP computation failed: {exc}")
        return

    st.markdown("### Global Feature Importance")
    st.caption(
        "Mean absolute SHAP values computed on a 500-row sample of the training set (`random_state=42`). "
        "Larger values indicate stronger average influence on model output."
    )

    fig_global = build_plotly_shap_importance(importance_df, top_n=15)
    st.plotly_chart(fig_global, use_container_width=True)

    with st.expander("Top 10 features table"):
        st.dataframe(
            importance_df.head(10)[["rank", "feature_label", "mean_abs_shap", "direction_summary"]].rename(
                columns={
                    "rank": "Rank",
                    "feature_label": "Feature",
                    "mean_abs_shap": "Mean |SHAP|",
                    "direction_summary": "Impact Direction",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    st.caption(
        "> **Disclaimer:** SHAP values explain model outputs (statistical associations), not causal behavior."
    )

    st.divider()
    st.markdown("### Individual Customer Explanation")
    n_test = len(X_test)
    customer_idx = st.number_input(
        f"Customer index in test set (0 – {n_test - 1})",
        min_value=0,
        max_value=n_test - 1,
        value=0,
        step=1,
    )
    example_row = X_test.iloc[[int(customer_idx)]]
    iloc_index = X_test.index[int(customer_idx)]
    example_id = str(ids.loc[iloc_index]) if iloc_index in ids.index else str(iloc_index)

    try:
        indiv = explain_individual_customer(pipeline, example_row, customer_id=example_id, threshold=threshold)
    except Exception as exc:
        st.error(f"Individual explanation failed: {exc}")
        return

    prob = indiv["predicted_probability"]
    pred_label = indiv["predicted_class_at_threshold"]
    risk_badge = "High Risk (>= 0.60)" if "Churn" in pred_label else "Below Threshold (< 0.60)"

    c1, c2, c3 = st.columns(3)
    c1.metric("Customer ID", example_id)
    c2.metric("Model Output (Churn = Yes)", f"{prob:.1%}")
    c3.metric("Classification @ 0.60", risk_badge)

    contrib_df = indiv["all_contributions"]
    fig_wf = build_plotly_shap_waterfall(indiv, top_n=10)
    st.plotly_chart(fig_wf, use_container_width=True)

    fig_indiv = build_plotly_individual_contributions(contrib_df, customer_id=example_id, top_n=12)
    st.plotly_chart(fig_indiv, use_container_width=True)

    col_inc, col_dec = st.columns(2)
    with col_inc:
        st.markdown("**Top factors increasing model score**")
        for f in indiv["top_increasing_factors"][:5]:
            st.markdown(f"- {f['feature_label']} (+{f['shap_value']:.4f})")
    with col_dec:
        st.markdown("**Top factors decreasing model score**")
        for f in indiv["top_decreasing_factors"][:5]:
            st.markdown(f"- {f['feature_label']} ({f['shap_value']:.4f})")


def render_risk_stratification_page(dataset_path: Path | None) -> None:
    """Render Phase 7 Customer Risk Stratification page."""
    render_page_header(
        "Customer Risk Stratification",
        "Group customers into Low, Medium, and High churn risk tiers using Phase 5 revision_1 probabilities.",
        "Step 7 of Workflow → Next: Retention Intelligence",
    )

    if not _RISK_AVAILABLE:
        st.error("Risk stratification modules are not available. Check `src/models/risk_stratification.py`.")
        return

    if not _REVISION1_MODEL_PATH.exists() or not _REVISION1_THRESHOLD_PATH.exists():
        st.warning(
            "Phase 5 revision_1 model artifacts not found. "
            "Run `python scripts/run_optimization_revision.py` to generate them."
        )
        return

    if dataset_path is None or not dataset_path.exists():
        st.warning(
            "Dataset not found in `data/raw/`. "
            "Place the Telco Customer Churn CSV in `data/raw/` to run risk stratification."
        )
        return

    scope = st.radio(
        "Evaluation Scope",
        options=[
            "Held-Out Test Set (n = 1,409)",
            "Full Historical Dataset (Exploratory — includes training rows)",
        ],
        horizontal=True,
    )
    if scope.startswith("Full Historical"):
        st.warning(
            "Exploratory view: includes in-sample training customers. "
            "Use the Held-Out Test Set view for independent evaluation."
        )

    try:
        scored_df, analysis, thresholds = _cached_risk_scoring(str(dataset_path), scope)
    except Exception as exc:
        st.error(f"Risk scoring failed: {exc}")
        return

    st.info(
        f"**Risk Rules:** Low Risk `< {thresholds.low_max:.2f}`  |  "
        f"Medium Risk `[{thresholds.low_max:.2f}, {thresholds.high_min:.2f})`  |  "
        f"High Risk `>= {thresholds.high_min:.2f}` (aligned with Phase 5 selected threshold)."
    )
    st.caption(
        "> **Calibration Caution:** Predicted probabilities come from a `class_weight='balanced'` "
        "Random Forest and are **not calibrated** (they overestimate raw churn rates — e.g., "
        "39.88% avg predicted vs. 26.54% actual on the held-out test set). Use these scores for "
        "**relative risk ranking and segment separation**, not as guaranteed churn likelihoods. "
        "Observed segment churn rates reflect retrospective held-out test results."
    )

    counts = analysis["counts_by_risk"]
    pcts = analysis["pcts_by_risk"]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Scored", f"{analysis['total_customers']:,}")
    c2.metric("Low Risk", f"{counts['Low Risk']:,}", f"{pcts['Low Risk']:.1f}%")
    c3.metric("Medium Risk", f"{counts['Medium Risk']:,}", f"{pcts['Medium Risk']:.1f}%")
    c4.metric("High Risk", f"{counts['High Risk']:,}", f"{pcts['High Risk']:.1f}%")
    c5.metric("Avg Churn Prob", f"{analysis['overall_avg_churn_probability_pct']:.1f}%")

    seg_df = analysis["segment_summary_df"]
    contract_df = analysis["contract_distribution_df"]

    with st.expander("Segment Summary Table", expanded=True):
        st.dataframe(seg_df, use_container_width=True, hide_index=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.plotly_chart(build_plotly_risk_distribution(seg_df), use_container_width=True)
    with col_b:
        st.plotly_chart(build_plotly_risk_percentage(seg_df), use_container_width=True)

    col_c, col_d = st.columns(2)
    with col_c:
        st.plotly_chart(build_plotly_avg_prob_by_risk(seg_df), use_container_width=True)
    with col_d:
        if not contract_df.empty:
            st.plotly_chart(build_plotly_contract_by_risk(contract_df), use_container_width=True)

    if {"tenure", "MonthlyCharges"}.issubset(scored_df.columns):
        col_e, col_f = st.columns(2)
        with col_e:
            st.plotly_chart(build_plotly_risk_vs_tenure(scored_df), use_container_width=True)
        with col_f:
            st.plotly_chart(build_plotly_risk_vs_monthly_charges(scored_df), use_container_width=True)

    st.divider()
    st.markdown("### Customer Risk Table")
    f_col1, f_col2, f_col3 = st.columns([2, 1, 1])
    with f_col1:
        selected_levels = st.multiselect(
            "Filter by Risk Level",
            options=RISK_LEVEL_ORDER,
            default=RISK_LEVEL_ORDER,
        )
    with f_col2:
        sort_col = st.selectbox(
            "Sort by",
            options=[c for c in ["churn_probability", "tenure", "MonthlyCharges", "customerID"] if c in scored_df.columns],
        )
    with f_col3:
        sort_asc = st.checkbox("Ascending", value=False)

    table_df = build_customer_risk_table(
        scored_df,
        risk_filter=selected_levels,
        sort_by=sort_col,
        ascending=sort_asc,
    )
    st.dataframe(table_df, use_container_width=True, hide_index=True)

    csv_bytes = scored_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Scored Customers CSV",
        data=csv_bytes,
        file_name="customer_risk_stratification.csv",
        mime="text/csv",
    )


def render_retention_page(dataset_path: Path | None) -> None:
    """Render Phase 8/8.1 Retention Intelligence & Customer Targeting page."""
    render_page_header(
        "Retention Intelligence & Customer Targeting",
        "Actionable, driver-grounded retention plays, priority tiers, and billing exposure analysis.",
        "Step 8 of Workflow — Actionable Targeting Output",
    )

    if not _RETENTION_AVAILABLE or not _RISK_AVAILABLE:
        st.error("Retention intelligence modules are not available. Check `src/models/retention.py`.")
        return

    if not _REVISION1_MODEL_PATH.exists() or not _REVISION1_THRESHOLD_PATH.exists():
        st.warning(
            "Phase 5 revision_1 model artifacts not found. "
            "Run `python scripts/run_optimization_revision.py` to generate them."
        )
        return

    if dataset_path is None or not dataset_path.exists():
        st.warning(
            "Dataset not found in `data/raw/`. "
            "Place the Telco Customer Churn CSV in `data/raw/` to run retention intelligence."
        )
        return

    scope = st.radio(
        "Targeting Scope",
        options=[
            "Held-Out Test Set (n = 1,409)",
            "Full Historical Dataset (Exploratory — includes training rows)",
        ],
        horizontal=True,
        key="retention_scope",
    )
    if scope.startswith("Full Historical"):
        st.warning(
            "Exploratory view: includes in-sample training customers. "
            "Use the Held-Out Test Set view for independent evaluation."
        )

    try:
        scored_df, _, _ = _cached_risk_scoring(str(dataset_path), scope)
        retention_df = generate_retention_recommendations(scored_df, max_actions=None)
        summary = summarize_retention_intelligence(retention_df)
    except Exception as exc:
        st.error(f"Retention intelligence generation failed: {exc}")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Priority 1 (High Risk)", f"{summary['high_risk_count']:,}")
    c2.metric("At-Risk Total (High + Med)", f"{summary['at_risk_count']:,}")
    c3.metric("High-Risk Monthly Rev", f"${summary['high_risk_monthly_revenue']:,.2f}")
    c4.metric("Total At-Risk Monthly Rev", f"${summary['total_at_risk_monthly_revenue']:,.2f}")

    st.info(
        "**Billing Exposure Disclaimer:** Monthly revenue figures represent current billing exposure "
        "associated with customers in each risk tier — they are **not** guaranteed churn losses and "
        "**not** projected revenue saved by interventions. Risk probabilities from the `class_weight='balanced'` "
        "model are uncalibrated, and observed outcomes reflect retrospective held-out test-set results."
    )

    st.caption(
        "> **Note:** Recommendations map Phase 7 risk tiers and SHAP-identified drivers "
        "(`Contract`, `tenure`, `OnlineSecurity`, `TechSupport`, `PaymentMethod`, `MonthlyCharges`) "
        "to targeted plays. Low-risk customers receive standard loyalty recognition without unnecessary discounting."
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.plotly_chart(build_plotly_retention_action_counts(summary["action_summary_df"]), use_container_width=True)
    with col_b:
        st.plotly_chart(build_plotly_revenue_at_risk(summary["priority_summary_df"]), use_container_width=True)

    with st.expander("Priority Tier Summary", expanded=False):
        st.dataframe(summary["priority_summary_df"], use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("### Customer Targeting List")
    f1, f2 = st.columns(2)
    with f1:
        selected_tiers = st.multiselect(
            "Filter by Priority Tier",
            options=PRIORITY_ORDER,
            default=PRIORITY_ORDER[:2],
        )
    with f2:
        action_opts = sorted(retention_df["primary_action"].unique().tolist())
        selected_actions = st.multiselect(
            "Filter by Primary Retention Play",
            options=action_opts,
            default=action_opts,
        )

    filtered = retention_df[
        retention_df["priority_tier"].isin(selected_tiers)
        & retention_df["primary_action"].isin(selected_actions)
    ].copy()

    display_cols = [
        c
        for c in [
            "customerID",
            "priority_tier",
            "risk_level",
            "churn_probability_pct",
            "MonthlyCharges",
            "tenure",
            "Contract",
            "primary_action",
            "recommended_actions",
        ]
        if c in filtered.columns
    ]
    st.dataframe(filtered[display_cols], use_container_width=True, hide_index=True)

    st.download_button(
        label="Download Targeting List CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="retention_targeting_list.csv",
        mime="text/csv",
    )


def main() -> None:
    """Run the Streamlit application."""
    st.set_page_config(
        page_title=PAGE_TITLE,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_base_styles()

    dataset_path = _locate_dataset()
    selected_section = render_sidebar(dataset_found=dataset_path is not None)

    st.title(PAGE_TITLE)
    st.caption(
        "Applied Predictive Analytics — Integrated platform for churn prediction, "
        "model evaluation, SHAP explainability, risk stratification, and retention intelligence."
    )
    st.divider()

    page_dispatch = {
        "Dashboard": lambda: render_dashboard(dataset_path),
        "Data Overview": lambda: render_data_overview_page(dataset_path),
        "Exploratory Data Analysis": lambda: render_eda_page(dataset_path),
        "Model Training & Comparison": render_baseline_models_page,
        "Customer Predictions": lambda: render_customer_predictions_page(dataset_path),
        "Churn Insights": lambda: render_churn_insights_page(dataset_path),
        "Explainability": lambda: render_explainability_page(dataset_path),
        "Risk Stratification": lambda: render_risk_stratification_page(dataset_path),
        "Retention Intelligence": lambda: render_retention_page(dataset_path),
    }
    page_dispatch[selected_section]()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        logger.exception("Unhandled error in Streamlit application.")
        st.error(f"An unexpected error occurred: {exc}")
