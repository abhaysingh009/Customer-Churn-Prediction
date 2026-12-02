export type RiskLevel = "Low Risk" | "Medium Risk" | "High Risk";
export type DataScope = "test" | "full";

export interface CustomerPredictionRequest {
  gender: "Female" | "Male";
  SeniorCitizen: 0 | 1;
  Partner: "Yes" | "No";
  Dependents: "Yes" | "No";
  tenure: number;
  PhoneService: "Yes" | "No";
  MultipleLines: "No" | "Yes" | "No phone service";
  InternetService: "Fiber optic" | "DSL" | "No";
  OnlineSecurity: "No" | "Yes" | "No internet service";
  OnlineBackup: "No" | "Yes" | "No internet service";
  DeviceProtection: "No" | "Yes" | "No internet service";
  TechSupport: "No" | "Yes" | "No internet service";
  StreamingTV: "Yes" | "No" | "No internet service";
  StreamingMovies: "Yes" | "No" | "No internet service";
  Contract: "Month-to-month" | "One year" | "Two year";
  PaperlessBilling: "Yes" | "No";
  PaymentMethod:
    | "Electronic check"
    | "Mailed check"
    | "Bank transfer (automatic)"
    | "Credit card (automatic)";
  MonthlyCharges: number;
  TotalCharges: number;
}

export interface ShapFeatureContribution {
  feature_name: string;
  raw_feature: string;
  feature_value: number;
  shap_value: number;
  abs_shap: number;
  impact: "increases_churn" | "decreases_churn" | "neutral";
}

export interface CustomerFullPredictionResponse {
  churn_probability: number;
  churn_probability_pct: number;
  predicted_churn: boolean;
  decision: "Churn" | "No Churn";
  risk_tier: RiskLevel;
  threshold_used: number;
  interpretation: string;
  priority_tier: string;
  primary_action: string;
  recommended_actions: string[];
  monthly_revenue_at_risk: number;
  base_value: number;
  output_scale: "probability";
  feature_value_type: "transformed_model_input";
  features: ShapFeatureContribution[];
  explanation_summary: string;
}

export interface GlobalExplainabilityFeature {
  rank: number;
  feature_label: string;
  mean_abs_shap: number;
  direction_summary: string;
}

export interface GlobalExplainabilityResponse {
  model_name: string;
  threshold_used: number;
  base_value: number;
  sample_size: number;
  random_state: number;
  output_scale: "probability";
  test_set_size: number;
  top_features: GlobalExplainabilityFeature[];
  disclaimer: string;
}

export interface ExplainabilityFactorItem {
  feature_label: string;
  raw_feature?: string;
  shap_value: number;
  abs_shap?: number;
  transformed_value?: number;
}

export interface TestCustomerExplanationResponse {
  customer_index: number;
  customer_id: string;
  churn_probability: number;
  churn_probability_pct: number;
  predicted_churn: boolean;
  decision: "Churn" | "No Churn";
  threshold_used: number;
  base_value: number;
  output_scale: "probability";
  feature_value_type: "transformed_model_input";
  features: ShapFeatureContribution[];
  top_increasing_factors: ExplainabilityFactorItem[];
  top_decreasing_factors: ExplainabilityFactorItem[];
  explanation_summary: string;
}

export interface RiskThresholdRule {
  risk_level: RiskLevel;
  range_label: string;
  basis: string;
}

export interface RiskSegmentSummaryItem {
  risk_level: RiskLevel;
  customer_count: number;
  customer_pct: number;
  avg_churn_probability: number | null;
  avg_churn_probability_pct: number | null;
  avg_monthly_charges: number | null;
  avg_tenure: number | null;
  actual_churn_count: number | null;
  actual_churn_rate_pct: number | null;
}

export interface ContractByRiskItem {
  risk_level: RiskLevel;
  Contract: string;
  customer_count: number;
  pct_within_risk: number;
}

export interface RiskBoxQuantileItem {
  risk_level: RiskLevel;
  min: number;
  q1: number;
  median: number;
  q3: number;
  max: number;
}

export interface RiskOverviewResponse {
  scope: DataScope;
  scope_warning: string | null;
  thresholds: {
    low_max: number;
    high_min: number;
    rules: RiskThresholdRule[];
  };
  calibration_caution: string;
  kpis: {
    total_customers: number;
    counts_by_risk: Record<string, number>;
    pcts_by_risk: Record<string, number>;
    overall_avg_churn_probability: number;
    overall_avg_churn_probability_pct: number;
    has_actual_churn: boolean;
  };
  segment_summary: RiskSegmentSummaryItem[];
  contract_distribution: ContractByRiskItem[];
  tenure_quantiles: RiskBoxQuantileItem[];
  monthly_charges_quantiles: RiskBoxQuantileItem[];
}

export interface RiskCustomerItem {
  customerID: string;
  churn_probability: number;
  churn_probability_pct: number;
  risk_level: RiskLevel;
  tenure: number | null;
  Contract: string | null;
  MonthlyCharges: number | null;
  InternetService: string | null;
  TechSupport: string | null;
}

export interface RiskCustomersResponse {
  scope: DataScope;
  total_filtered: number;
  page: number;
  page_size: number;
  total_pages: number;
  customers: RiskCustomerItem[];
}

export type RiskSortColumn =
  | "churn_probability"
  | "tenure"
  | "MonthlyCharges"
  | "customerID";

export interface RetentionPrioritySummaryItem {
  priority_tier: string;
  customer_count: number;
  customer_pct: number;
  total_monthly_charges: number;
  avg_monthly_charges: number;
  avg_churn_probability_pct: number;
}

export interface RetentionActionSummaryItem {
  recommended_action: string;
  eligible_customers: number;
  at_risk_customers_targeted: number;
  suppressed_customers: number;
  pct_of_at_risk: number;
}

export interface RetentionOverviewResponse {
  scope: DataScope;
  scope_warning: string | null;
  kpis: {
    total_customers: number;
    at_risk_count: number;
    high_risk_count: number;
    high_risk_monthly_revenue: number;
    total_at_risk_monthly_revenue: number;
  };
  priority_summary: RetentionPrioritySummaryItem[];
  action_summary: RetentionActionSummaryItem[];
  available_priority_tiers: string[];
  available_primary_actions: string[];
  billing_exposure_disclaimer: string;
  methodology_note: string;
}

export interface RetentionCustomerItem {
  customerID: string;
  priority_tier: string;
  risk_level: RiskLevel;
  churn_probability: number;
  churn_probability_pct: number;
  MonthlyCharges: number | null;
  tenure: number | null;
  Contract: string | null;
  primary_action: string;
  recommended_actions: string;
  monthly_revenue_at_risk: number;
}

export interface RetentionCustomersResponse {
  scope: DataScope;
  total_filtered: number;
  page: number;
  page_size: number;
  total_pages: number;
  customers: RetentionCustomerItem[];
}

export type RetentionSortColumn =
  | "churn_probability"
  | "MonthlyCharges"
  | "tenure"
  | "priority_tier"
  | "customerID";
