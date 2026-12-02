import { useCallback, useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { ChartCard } from "../components/cards/ChartCard";
import { MetricCard } from "../components/cards/MetricCard";
import { EmptyState } from "../components/common/EmptyState";
import { ErrorState } from "../components/common/ErrorState";
import { LoadingState } from "../components/common/LoadingState";
import { PageContainer } from "../components/common/PageContainer";
import { PageHeader } from "../components/common/PageHeader";
import { fetchDashboardOverview } from "../services/dashboardService";
import type { DashboardOverviewResponse } from "../types/analytics";

const RISK_COLOR_MAP: Record<string, string> = {
  "Low Risk": "#10b981",
  "Medium Risk": "#f59e0b",
  "High Risk": "#ef4444",
};

const CHURN_COLOR_MAP: Record<string, string> = {
  Retained: "#0d9488",
  Churned: "#ef4444",
  No: "#0d9488",
  Yes: "#ef4444",
};

export function DashboardPage() {
  const [data, setData] = useState<DashboardOverviewResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetchDashboardOverview();
      setData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load dashboard overview.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  return (
    <PageContainer>
      <PageHeader
        title="Executive Churn Dashboard"
        description="Authoritative customer churn KPIs, held-out risk segmentation, and global SHAP churn drivers from the FastAPI analytics backend."
        badge="Live Analytics"
      />

      {loading && <LoadingState message="Loading dashboard metrics and risk distributions..." />}

      {!loading && error && (
        <ErrorState
          title="Unable to load dashboard"
          message={error}
          onRetry={() => void load()}
        />
      )}

      {!loading && !error && !data && (
        <EmptyState
          title="No dashboard data"
          description="The backend returned an empty dashboard overview payload."
        />
      )}

      {!loading && !error && data && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <MetricCard
              label="Total Customers"
              value={data.kpis.total_customers.toLocaleString()}
              sublabel={`${data.kpis.total_columns} dataset columns`}
            />
            <MetricCard
              label="Historical Churn Rate"
              value={`${data.kpis.historical_churn_rate_pct.toFixed(1)}%`}
              sublabel={`${data.kpis.churned_customers.toLocaleString()} churned / ${data.kpis.retained_customers.toLocaleString()} retained`}
              accent="medium"
            />
            <MetricCard
              label="Final Model ROC-AUC"
              value={data.kpis.final_model_roc_auc.toFixed(3)}
              sublabel={`F1: ${data.kpis.final_model_f1.toFixed(3)} @ threshold ${data.kpis.decision_threshold.toFixed(2)}`}
              accent="low"
            />
            <MetricCard
              label="High-Risk Customers (Held-Out)"
              value={data.kpis.high_risk_customer_count.toLocaleString()}
              sublabel={`\$${data.kpis.high_risk_billing_exposure_monthly.toLocaleString(undefined, {
                maximumFractionDigits: 0,
              })}/mo billing exposure`}
              accent="high"
            />
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <ChartCard
              title="Historical Churn Distribution"
              subtitle="Customer split across the full Telco dataset"
            >
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={data.charts.historical_churn_distribution}
                    margin={{ top: 10, right: 16, left: 0, bottom: 5 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                    <XAxis dataKey="label" tick={{ fontSize: 12, fill: "#475569" }} />
                    <YAxis tick={{ fontSize: 12, fill: "#475569" }} />
                    <Tooltip
                      formatter={(val, _name, item) => {
                        const pct = (item?.payload as { percentage?: number } | undefined)?.percentage;
                        return [
                          `${Number(val ?? 0).toLocaleString()} (${pct?.toFixed(1) ?? "0.0"}%)`,
                          "Customers",
                        ];
                      }}
                    />
                    <Bar dataKey="count" radius={[6, 6, 0, 0]} maxBarSize={64}>
                      {data.charts.historical_churn_distribution.map((entry) => (
                        <Cell
                          key={entry.label}
                          fill={CHURN_COLOR_MAP[entry.label] ?? "#2563eb"}
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </ChartCard>

            <ChartCard
              title="Held-Out Risk Segmentation"
              subtitle="Distribution of held-out test customers across risk tiers"
            >
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={data.charts.held_out_risk_distribution}
                    margin={{ top: 10, right: 16, left: 0, bottom: 5 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                    <XAxis dataKey="risk_level" tick={{ fontSize: 12, fill: "#475569" }} />
                    <YAxis tick={{ fontSize: 12, fill: "#475569" }} />
                    <Tooltip
                      formatter={(val, _name, item) => {
                        const pct = (item?.payload as { customer_pct?: number } | undefined)
                          ?.customer_pct;
                        return [
                          `${Number(val ?? 0).toLocaleString()} (${pct?.toFixed(1) ?? "0.0"}%)`,
                          "Customers",
                        ];
                      }}
                    />
                    <Bar dataKey="customer_count" radius={[6, 6, 0, 0]} maxBarSize={64}>
                      {data.charts.held_out_risk_distribution.map((entry) => (
                        <Cell
                          key={entry.risk_level}
                          fill={RISK_COLOR_MAP[entry.risk_level] ?? "#2563eb"}
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </ChartCard>
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <ChartCard
              title="Top Global SHAP Churn Drivers"
              subtitle="Features with highest mean absolute SHAP impact on churn predictions"
            >
              <div className="overflow-x-auto">
                <table className="min-w-full divide-y divide-slate-200 text-sm">
                  <thead>
                    <tr className="text-left text-xs font-semibold uppercase tracking-wider text-slate-500">
                      <th className="py-2 pr-3">#</th>
                      <th className="py-2 pr-3">Feature</th>
                      <th className="py-2 pr-3 text-right">Mean |SHAP|</th>
                      <th className="py-2">Direction</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {data.tables.top_shap_drivers.map((row) => (
                      <tr key={row.rank} className="hover:bg-slate-50">
                        <td className="py-2.5 pr-3 font-medium text-slate-500">{row.rank}</td>
                        <td className="py-2.5 pr-3 font-medium text-slate-800">
                          {row.feature_label}
                        </td>
                        <td className="py-2.5 pr-3 text-right font-mono text-xs text-slate-700">
                          {row.mean_abs_shap.toFixed(4)}
                        </td>
                        <td className="py-2.5 text-xs text-slate-600">{row.direction_summary}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </ChartCard>

            <ChartCard
              title="Risk Segment Summary"
              subtitle="Calibration check: predicted churn probability vs. actual held-out churn rate"
            >
              <div className="overflow-x-auto">
                <table className="min-w-full divide-y divide-slate-200 text-sm">
                  <thead>
                    <tr className="text-left text-xs font-semibold uppercase tracking-wider text-slate-500">
                      <th className="py-2 pr-3">Risk Level</th>
                      <th className="py-2 pr-3 text-right">Customers</th>
                      <th className="py-2 pr-3 text-right">Share</th>
                      <th className="py-2 pr-3 text-right">Avg Prob</th>
                      <th className="py-2 text-right">Actual Churn</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {data.tables.risk_segment_summary.map((row) => (
                      <tr key={row.risk_level} className="hover:bg-slate-50">
                        <td className="py-2.5 pr-3 font-medium text-slate-800">
                          <span className="inline-flex items-center gap-2">
                            <span
                              className="h-2.5 w-2.5 rounded-full"
                              style={{
                                backgroundColor: RISK_COLOR_MAP[row.risk_level] ?? "#64748b",
                              }}
                            />
                            {row.risk_level}
                          </span>
                        </td>
                        <td className="py-2.5 pr-3 text-right text-slate-700">
                          {row.customer_count.toLocaleString()}
                        </td>
                        <td className="py-2.5 pr-3 text-right text-slate-600">
                          {row.customer_pct.toFixed(1)}%
                        </td>
                        <td className="py-2.5 pr-3 text-right font-medium text-slate-700">
                          {row.avg_churn_probability_pct.toFixed(1)}%
                        </td>
                        <td className="py-2.5 text-right font-semibold text-slate-900">
                          {row.actual_churn_rate_pct.toFixed(1)}%
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </ChartCard>
          </div>
        </div>
      )}
    </PageContainer>
  );
}
