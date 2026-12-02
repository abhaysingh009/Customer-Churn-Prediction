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
import { EmptyState } from "../components/common/EmptyState";
import { ErrorState } from "../components/common/ErrorState";
import { LoadingState } from "../components/common/LoadingState";
import { PageContainer } from "../components/common/PageContainer";
import { PageHeader } from "../components/common/PageHeader";
import { fetchChurnInsights } from "../services/insightsService";
import type { ChurnInsightsResponse } from "../types/analytics";

const RISK_COLORS: Record<string, string> = {
  "Low Risk": "#10b981",
  "Medium Risk": "#f59e0b",
  "High Risk": "#ef4444",
};

export function ChurnInsightsPage() {
  const [data, setData] = useState<ChurnInsightsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetchChurnInsights();
      setData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load churn insights.");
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
        title="Churn Insights & Drivers"
        description="Global SHAP feature drivers, high-risk contract/service segments, and risk-tier behavioral characteristics."
        badge="Driver Intelligence"
      />

      {loading && <LoadingState message="Loading churn insights and SHAP drivers..." />}

      {!loading && error && (
        <ErrorState
          title="Unable to load churn insights"
          message={error}
          onRetry={() => void load()}
        />
      )}

      {!loading && !error && !data && (
        <EmptyState
          title="No churn insights available"
          description="The backend returned an empty insights payload."
        />
      )}

      {!loading && !error && data && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <ChartCard
              title="Top Global SHAP Drivers"
              subtitle="Mean |SHAP| magnitude across the held-out dataset"
            >
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={data.top_shap_drivers.slice(0, 8)}
                    layout="vertical"
                    margin={{ top: 5, right: 20, left: 30, bottom: 5 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" horizontal={false} />
                    <XAxis type="number" tick={{ fontSize: 11, fill: "#475569" }} />
                    <YAxis
                      type="category"
                      dataKey="feature_label"
                      width={150}
                      tick={{ fontSize: 11, fill: "#334155" }}
                    />
                    <Tooltip formatter={(val) => [Number(val ?? 0).toFixed(4), "Mean |SHAP|"]} />
                    <Bar dataKey="mean_abs_shap" fill="#2563eb" radius={[0, 4, 4, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </ChartCard>

            <ChartCard
              title="Actual Churn Rate by Risk Segment"
              subtitle="Observed churn outcomes across predicted risk tiers"
            >
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={data.risk_segment_characteristics}
                    margin={{ top: 10, right: 16, left: 0, bottom: 5 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                    <XAxis dataKey="risk_level" tick={{ fontSize: 12, fill: "#475569" }} />
                    <YAxis unit="%" tick={{ fontSize: 12, fill: "#475569" }} />
                    <Tooltip
                      formatter={(val) => [`${Number(val ?? 0).toFixed(1)}%`, "Actual Churn Rate"]}
                    />
                    <Bar dataKey="actual_churn_rate_pct" radius={[6, 6, 0, 0]} maxBarSize={64}>
                      {data.risk_segment_characteristics.map((entry) => (
                        <Cell
                          key={entry.risk_level}
                          fill={RISK_COLORS[entry.risk_level] ?? "#2563eb"}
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
              title="Risk Segment Behavioral Profile"
              subtitle="Average tenure and monthly charges per predicted risk tier"
            >
              <div className="overflow-x-auto">
                <table className="min-w-full divide-y divide-slate-200 text-sm">
                  <thead>
                    <tr className="text-left text-xs font-semibold uppercase tracking-wider text-slate-500">
                      <th className="py-2 pr-3">Risk Level</th>
                      <th className="py-2 pr-3 text-right">Customers</th>
                      <th className="py-2 pr-3 text-right">Avg Tenure</th>
                      <th className="py-2 pr-3 text-right">Avg Monthly</th>
                      <th className="py-2 text-right">Actual Churn</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {data.risk_segment_characteristics.map((row) => (
                      <tr key={row.risk_level} className="hover:bg-slate-50">
                        <td className="py-2.5 pr-3 font-medium text-slate-800">
                          {row.risk_level}
                        </td>
                        <td className="py-2.5 pr-3 text-right text-slate-700">
                          {row.customer_count.toLocaleString()}
                        </td>
                        <td className="py-2.5 pr-3 text-right text-slate-700">
                          {row.avg_tenure.toFixed(1)} mo
                        </td>
                        <td className="py-2.5 pr-3 text-right text-slate-700">
                          ${row.avg_monthly_charges.toFixed(2)}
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

            <ChartCard
              title="Contract Mix Within Risk Tiers"
              subtitle="Share of Month-to-month, One year, and Two year contracts per risk level"
            >
              <div className="overflow-x-auto">
                <table className="min-w-full divide-y divide-slate-200 text-sm">
                  <thead>
                    <tr className="text-left text-xs font-semibold uppercase tracking-wider text-slate-500">
                      <th className="py-2 pr-3">Risk Level</th>
                      <th className="py-2 pr-3">Contract</th>
                      <th className="py-2 pr-3 text-right">Customers</th>
                      <th className="py-2 text-right">Share in Tier</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {data.contract_by_risk.map((row) => (
                      <tr
                        key={`${row.risk_level}-${row.Contract}`}
                        className="hover:bg-slate-50"
                      >
                        <td className="py-2 pr-3 font-medium text-slate-800">{row.risk_level}</td>
                        <td className="py-2 pr-3 text-slate-600">{row.Contract}</td>
                        <td className="py-2 pr-3 text-right text-slate-700">
                          {row.customer_count.toLocaleString()}
                        </td>
                        <td className="py-2 text-right font-semibold text-slate-900">
                          {row.pct_within_risk.toFixed(1)}%
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </ChartCard>
          </div>

          <ChartCard
            title="Top Historical Churn Segments"
            subtitle="Contract and Internet Service combinations ranked by observed churn rate"
          >
            <div className="overflow-x-auto">
              <table className="min-w-full divide-y divide-slate-200 text-sm">
                <thead>
                  <tr className="text-left text-xs font-semibold uppercase tracking-wider text-slate-500">
                    <th className="py-2 pr-4">Contract</th>
                    <th className="py-2 pr-4">Internet Service</th>
                    <th className="py-2 pr-4 text-right">Customers</th>
                    <th className="py-2 pr-4 text-right">Churned</th>
                    <th className="py-2 text-right">Churn Rate</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {data.eda_segments.map((seg) => (
                    <tr
                      key={`${seg.Contract}-${seg.InternetService}`}
                      className="hover:bg-slate-50"
                    >
                      <td className="py-2 pr-4 font-medium text-slate-800">{seg.Contract}</td>
                      <td className="py-2 pr-4 text-slate-600">{seg.InternetService}</td>
                      <td className="py-2 pr-4 text-right text-slate-700">
                        {seg.customer_count.toLocaleString()}
                      </td>
                      <td className="py-2 pr-4 text-right text-slate-700">
                        {seg.churn_count.toLocaleString()}
                      </td>
                      <td className="py-2 text-right font-semibold text-slate-900">
                        {seg.churn_rate_pct.toFixed(1)}%
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </ChartCard>

          {data.disclaimer && (
            <p className="rounded-lg border border-slate-200 bg-slate-50 px-4 py-3 text-xs text-slate-600">
              {data.disclaimer}
            </p>
          )}
        </div>
      )}
    </PageContainer>
  );
}
