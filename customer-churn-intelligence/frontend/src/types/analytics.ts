export interface DashboardKPIs {
  total_customers: number;
  total_columns: number;
  churned_customers: number;
  historical_churn_rate_pct: number;
  retained_customers: number;
  historical_retention_rate_pct: number;
  final_model_roc_auc: number;
  final_model_f1: number;
  decision_threshold: number;
  high_risk_customer_count: number;
  high_risk_billing_exposure_monthly: number;
}

export interface DashboardOverviewResponse {
  kpis: DashboardKPIs;
  charts: {
    historical_churn_distribution: Array<{
      label: string;
      count: number;
      percentage: number;
    }>;
    held_out_risk_distribution: Array<{
      risk_level: string;
      customer_count: number;
      customer_pct: number;
    }>;
  };
  tables: {
    top_shap_drivers: Array<{
      rank: number;
      feature_label: string;
      mean_abs_shap: number;
      direction_summary: string;
    }>;
    risk_segment_summary: Array<{
      risk_level: string;
      customer_count: number;
      customer_pct: number;
      avg_churn_probability_pct: number;
      actual_churn_rate_pct: number;
    }>;
  };
}

export interface DataSchemaColumn {
  column: string;
  raw_dtype: string;
  null_count: number;
  whitespace_only_count: number;
  unique_count: number;
}

export interface DataOverviewResponse {
  summary: {
    num_rows: number;
    num_columns: number;
    duplicate_rows: number;
    memory_mb: number;
  };
  whitespace_findings: Record<string, number>;
  schema_summary: DataSchemaColumn[];
  sample_preview: Array<Record<string, string | number | null>>;
}

export interface EdaOverviewResponse {
  kpis: {
    total_customers: number;
    total_columns: number;
    churned_customers: number;
    churn_rate_pct: number | null;
    retained_customers: number;
    retention_rate_pct: number | null;
  };
  data_quality_note: {
    total_charges_whitespace_or_empty_to_nan?: number;
    [key: string]: unknown;
  };
  supported_numerical_columns: string[];
  supported_categorical_columns: string[];
  churn_distribution: Array<{ label: string; count: number; pct: number }>;
  tenure_groups: Array<{
    tenure_group: string;
    customer_count: number;
    churn_count: number;
    retained_count: number;
    churn_rate_pct: number;
    retention_rate_pct: number;
    pct_of_total: number;
  }>;
  numerical_correlation: Array<{
    feature: string;
    [key: string]: string | number;
  }>;
}

export interface EdaCategoryResponse {
  column: string;
  categories: Array<{
    category: string;
    customer_count: number;
    churn_count: number;
    retained_count: number;
    churn_rate_pct: number;
    retention_rate_pct: number;
    pct_of_total: number;
  }>;
}

export interface EdaNumericResponse {
  column: string;
  summary: {
    overall?: Record<string, number | null>;
    by_churn?: {
      Yes?: Record<string, number | null>;
      No?: Record<string, number | null>;
    };
  };
  histogram: Array<{
    bin_start: number;
    bin_end: number;
    bin_label: string;
    churn_yes_count: number;
    churn_no_count: number;
  }>;
}

export interface EdaSegmentsResponse {
  group_columns: string[];
  min_count: number;
  segments: Array<{
    Contract: string;
    InternetService: string;
    customer_count: number;
    churn_count: number;
    churn_rate_pct: number;
  }>;
}

export type ModelPhase = "revision_1" | "optimization" | "baseline";

export interface ModelComparisonResponse {
  phase: ModelPhase;
  metadata?: {
    best_model_name?: string;
    best_tuned_model?: string;
    best_params?: Record<string, unknown>;
    selected_threshold?: number;
    threshold_method?: string;
  };
  test_comparison: Array<Record<string, string | number | boolean>>;
  threshold_tradeoff?: Array<{
    threshold: number;
    precision: number;
    recall: number;
    f1_score: number;
    accuracy?: number;
  }>;
  cv_summary?: Array<Record<string, string | number>>;
  class_weight_comparison?: Array<Record<string, string | number>>;
  confusion_matrices?: Array<{
    model: string;
    tn: number;
    fp: number;
    fn: number;
    tp: number;
  }>;
}

export interface ChurnInsightsResponse {
  eda_segments: Array<{
    Contract: string;
    InternetService: string;
    customer_count: number;
    churn_count: number;
    churn_rate_pct: number;
  }>;
  top_shap_drivers: Array<{
    rank: number;
    feature_label: string;
    mean_abs_shap: number;
    direction_summary: string;
  }>;
  risk_segment_characteristics: Array<{
    risk_level: string;
    customer_count: number;
    avg_tenure: number;
    avg_monthly_charges: number;
    actual_churn_rate_pct: number;
  }>;
  contract_by_risk: Array<{
    risk_level: string;
    Contract: string;
    customer_count: number;
    pct_within_risk: number;
  }>;
  disclaimer: string;
}
