export interface NavItem {
  path: string;
  label: string;
  title: string;
  description: string;
  group: "Overview" | "Analytics" | "Customer Management";
  iconName:
    | "LayoutDashboard"
    | "Database"
    | "BarChart3"
    | "GitCompare"
    | "Lightbulb"
    | "Sparkles"
    | "UserCheck"
    | "ShieldAlert"
    | "Target";
}

export const NAV_ITEMS: NavItem[] = [
  {
    path: "/",
    label: "Dashboard",
    title: "Executive Overview",
    description:
      "Overall churn KPIs, authoritative model performance, top drivers, and risk exposure will be integrated here.",
    group: "Overview",
    iconName: "LayoutDashboard",
  },
  {
    path: "/data-overview",
    label: "Data Overview",
    title: "Data Overview & Quality Audit",
    description:
      "Dataset dimensions, schema inspection, whitespace/missing-value audit, and raw record preview will appear here.",
    group: "Analytics",
    iconName: "Database",
  },
  {
    path: "/eda",
    label: "Exploratory Data Analysis",
    title: "Exploratory Data Analysis",
    description:
      "Interactive churn distributions, numerical summaries, category churn rates, and correlations will appear here.",
    group: "Analytics",
    iconName: "BarChart3",
  },
  {
    path: "/models",
    label: "Model Comparison",
    title: "Model Training & Comparison",
    description:
      "Phase 4 baselines, Phase 5 tuning results, and revision_1 evaluation metrics will appear here.",
    group: "Analytics",
    iconName: "GitCompare",
  },
  {
    path: "/insights",
    label: "Churn Insights",
    title: "Churn Insights & Profiles",
    description:
      "High-risk customer segment profiles combining EDA, risk tiers, and global SHAP drivers will appear here.",
    group: "Analytics",
    iconName: "Lightbulb",
  },
  {
    path: "/explainability",
    label: "Explainability",
    title: "SHAP Model Explainability",
    description:
      "Global SHAP feature importance and individual held-out customer waterfall explanations will appear here.",
    group: "Analytics",
    iconName: "Sparkles",
  },
  {
    path: "/predictions",
    label: "Customer Predictions",
    title: "Single-Customer Predictions",
    description:
      "Interactive customer scoring form, risk tier classification, retention plays, and SHAP waterfall will appear here.",
    group: "Customer Management",
    iconName: "UserCheck",
  },
  {
    path: "/risk",
    label: "Risk Stratification",
    title: "Customer Risk Stratification",
    description:
      "Low, Medium, and High risk segmentation charts, filterable customer table, and CSV export will appear here.",
    group: "Customer Management",
    iconName: "ShieldAlert",
  },
  {
    path: "/retention",
    label: "Retention Intelligence",
    title: "Retention Intelligence & Targeting",
    description:
      "Priority tiers, driver-grounded retention plays, billing exposure, and targeting export will appear here.",
    group: "Customer Management",
    iconName: "Target",
  },
];

export const NAV_GROUPS: Array<NavItem["group"]> = [
  "Overview",
  "Analytics",
  "Customer Management",
];
