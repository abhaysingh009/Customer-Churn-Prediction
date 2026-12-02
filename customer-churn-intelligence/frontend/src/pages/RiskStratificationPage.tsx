import { useCallback, useEffect, useMemo, useState } from "react";
import { ArrowUpDown, Download } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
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
import { PaginationControls } from "../components/common/PaginationControls";
import { RiskBadge } from "../components/common/RiskBadge";
import {
  fetchRiskCustomers,
  fetchRiskOverview,
  getRiskExportUrl,
} from "../services/riskService";
import type {
  DataScope,
  RiskCustomersResponse,
  RiskLevel,
  RiskOverviewResponse,
  RiskSortColumn,
} from "../types/customer";
import { downloadCsvFromEndpoint } from "../utils/csvDownload";

const ALL_RISK_LEVELS: RiskLevel[] = ["Low Risk", "Medium Risk", "High Risk"];
const RISK_COLORS: Record<string, string> = {
  "Low Risk": "#10b981",
  "Medium Risk": "#f59e0b",
  "High Risk": "#ef4444",
};

export function RiskStratificationPage() {
  const [scope, setScope] = useState<DataScope>("test");
  const [overview, setOverview] = useState<RiskOverviewResponse | null>(null);
  const [overviewLoading, setOverviewLoading] = useState(true);
  const [overviewError, setOverviewError] = useState<string | null>(null);

  const [selectedRiskLevels, setSelectedRiskLevels] = useState<RiskLevel[]>([]);
  const [sortBy, setSortBy] = useState<RiskSortColumn>("churn_probability");
  const [ascending, setAscending] = useState<boolean>(false);
  const [page, setPage] = useState<number>(1);
  const [pageSize, setPageSize] = useState<number>(25);

  const [customersData, setCustomersData] = useState<RiskCustomersResponse | null>(null);
  const [customersLoading, setCustomersLoading] = useState(true);
  const [customersError, setCustomersError] = useState<string | null>(null);

  const [exporting, setExporting] = useState(false);
  const [exportError, setExportError] = useState<string | null>(null);

  const loadOverview = useCallback(async (targetScope: DataScope) => {
    setOverviewLoading(true);
    setOverviewError(null);
    try {
      const res = await fetchRiskOverview(targetScope);
      setOverview(res);
    } catch (err) {
      setOverviewError(
        err instanceof Error ? err.message : "Failed to load risk stratification overview."
      );
    } finally {
      setOverviewLoading(false);
    }
  }, []);

  const loadCustomers = useCallback(async () => {
    setCustomersLoading(true);
    setCustomersError(null);
    try {
      const res = await fetchRiskCustomers({
        scope,
        riskLevels: selectedRiskLevels.length > 0 ? selectedRiskLevels : undefined,
        sortBy,
        ascending,
        page,
        pageSize,
      });
      setCustomersData(res);
    } catch (err) {
      setCustomersError(
        err instanceof Error ? err.message : "Failed to load customer risk records."
      );
    } finally {
      setCustomersLoading(false);
    }
  }, [scope, selectedRiskLevels, sortBy, ascending, page, pageSize]);

  useEffect(() => {
    void loadOverview(scope);
  }, [scope, loadOverview]);

  useEffect(() => {
    void loadCustomers();
  }, [loadCustomers]);

  const handleScopeChange = (nextScope: DataScope) => {
    setScope(nextScope);
    setPage(1);
  };

  const toggleRiskLevel = (level: RiskLevel) => {
    setSelectedRiskLevels((prev) =>
      prev.includes(level) ? prev.filter((item) => item !== level) : [...prev, level]
    );
    setPage(1);
  };

  const handleExport = async () => {
    setExporting(true);
    setExportError(null);
    try {
      await downloadCsvFromEndpoint(
        getRiskExportUrl(scope),
        `customer_risk_stratification_${scope}.csv`
      );
    } catch (err) {
      setExportError(err instanceof Error ? err.message : "CSV export failed.");
    } finally {
      setExporting(false);
    }
  };

  const contractChartData = useMemo(() => {
    if (!overview) return [];
    const grouped: Record<string, Record<string, string | number>> = {};
    for (const row of overview.contract_distribution) {
      if (!grouped[row.risk_level]) {
        grouped[row.risk_level] = { risk_level: row.risk_level };
      }
      grouped[row.risk_level][row.Contract] = Number(row.pct_within_risk.toFixed(1));
    }
    return ALL_RISK_LEVELS.map((lvl) => grouped[lvl]).filter(Boolean);
  }, [overview]);

  return (
    <PageContainer>
      <PageHeader
        title="Risk Stratification"
        description="Segment customers into Low, Medium, and High churn risk tiers, inspect segment calibration and tenure/charge quantiles, and export scored lists."
        badge="Risk Segmentation"
      />

      <div className="mb-6 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-2">
          <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">
            Evaluation Scope:
          </span>
          {(
            [
              { value: "test", label: "Held-Out Test Set (n=1,409)" },
              { value: "full", label: "Full Dataset (Exploratory)" },
            ] as const
          ).map((opt) => (
            <button
              key={opt.value}
              type="button"
              onClick={() => handleScopeChange(opt.value)}
              className={`rounded-lg border px-3.5 py-1.5 text-xs font-semibold transition-colors ${
                scope === opt.value
                  ? "border-brand-600 bg-brand-600 text-white"
                  : "border-slate-200 bg-white text-slate-700 hover:bg-slate-50"
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>

        <div className="flex flex-col items-start gap-1 sm:items-end">
          <button
            type="button"
            onClick={() => void handleExport()}
            disabled={exporting}
            className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-4 py-2 text-xs font-semibold text-slate-800 shadow-sm hover:bg-slate-50 disabled:opacity-50"
          >
            <Download className="h-4 w-4" />
            {exporting
              ? "Exporting CSV..."
              : `Export Full ${scope.toUpperCase()} Scope CSV`}
          </button>
          <span className="text-[11px] text-slate-500">
            Exports all customers in the selected {scope} scope (ignores table risk-tier filters).
          </span>
        </div>
      </div>

      {exportError && (
        <div className="mb-4 rounded-lg border border-rose-200 bg-rose-50 px-4 py-2.5 text-xs text-rose-700">
          {exportError}
        </div>
      )}

      {overviewLoading && <LoadingState message="Loading risk stratification overview..." />}

      {!overviewLoading && overviewError && (
        <ErrorState
          title="Unable to load risk overview"
          message={overviewError}
          onRetry={() => void loadOverview(scope)}
        />
      )}

      {!overviewLoading && !overviewError && overview && (
        <div className="space-y-6">
          {overview.scope_warning && (
            <div className="rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-xs font-medium text-amber-900">
              {overview.scope_warning}
            </div>
          )}

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <MetricCard
              label="Total Customers"
              value={overview.kpis.total_customers.toLocaleString()}
              sublabel={`Avg model score: ${overview.kpis.overall_avg_churn_probability_pct.toFixed(1)}%`}
            />
            <MetricCard
              label="High Risk"
              value={(overview.kpis.counts_by_risk["High Risk"] ?? 0).toLocaleString()}
              sublabel={`${(overview.kpis.pcts_by_risk["High Risk"] ?? 0).toFixed(1)}% (score >= ${overview.thresholds.high_min.toFixed(2)})`}
              accent="high"
            />
            <MetricCard
              label="Medium Risk"
              value={(overview.kpis.counts_by_risk["Medium Risk"] ?? 0).toLocaleString()}
              sublabel={`${(overview.kpis.pcts_by_risk["Medium Risk"] ?? 0).toFixed(1)}% (${overview.thresholds.low_max.toFixed(2)}–${overview.thresholds.high_min.toFixed(2)})`}
              accent="medium"
            />
            <MetricCard
              label="Low Risk"
              value={(overview.kpis.counts_by_risk["Low Risk"] ?? 0).toLocaleString()}
              sublabel={`${(overview.kpis.pcts_by_risk["Low Risk"] ?? 0).toFixed(1)}% (score < ${overview.thresholds.low_max.toFixed(2)})`}
              accent="low"
            />
          </div>

          <div className="rounded-xl border border-slate-200 bg-slate-50 px-4 py-3 text-xs text-slate-700">
            <strong className="text-slate-900">Calibration Caution:</strong>{" "}
            {overview.calibration_caution}
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <ChartCard
              title="Risk Tier Customer Distribution"
              subtitle="Customer counts across Low, Medium, and High risk segments"
            >
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={overview.segment_summary}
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
                      {overview.segment_summary.map((entry) => (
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

            <ChartCard
              title="Contract Mix Within Risk Tiers (%)"
              subtitle="Share of Month-to-month, One year, and Two year contracts per tier"
            >
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={contractChartData}
                    margin={{ top: 10, right: 16, left: 0, bottom: 5 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                    <XAxis dataKey="risk_level" tick={{ fontSize: 12, fill: "#475569" }} />
                    <YAxis unit="%" tick={{ fontSize: 12, fill: "#475569" }} />
                    <Tooltip formatter={(val) => `${Number(val ?? 0).toFixed(1)}%`} />
                    <Legend />
                    <Bar dataKey="Month-to-month" stackId="a" fill="#ef4444" />
                    <Bar dataKey="One year" stackId="a" fill="#f59e0b" />
                    <Bar dataKey="Two year" stackId="a" fill="#10b981" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </ChartCard>
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <ChartCard
              title="Segment Calibration & Profile Summary"
              subtitle="Average model score vs. observed churn rate and billing/tenure averages"
            >
              <div className="overflow-x-auto">
                <table className="min-w-full divide-y divide-slate-200 text-xs">
                  <thead>
                    <tr className="text-left font-semibold uppercase tracking-wider text-slate-500">
                      <th className="py-2 pr-3">Risk Level</th>
                      <th className="py-2 pr-3 text-right">Count</th>
                      <th className="py-2 pr-3 text-right">Avg Score</th>
                      <th className="py-2 pr-3 text-right">Avg Tenure</th>
                      <th className="py-2 pr-3 text-right">Avg Monthly</th>
                      {overview.kpis.has_actual_churn && (
                        <th className="py-2 text-right">Actual Churn</th>
                      )}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {overview.segment_summary.map((row) => (
                      <tr key={row.risk_level} className="hover:bg-slate-50">
                        <td className="py-2 pr-3">
                          <RiskBadge level={row.risk_level} />
                        </td>
                        <td className="py-2 pr-3 text-right font-medium text-slate-800">
                          {row.customer_count.toLocaleString()}
                        </td>
                        <td className="py-2 pr-3 text-right text-slate-700">
                          {row.avg_churn_probability_pct?.toFixed(1) ?? "—"}%
                        </td>
                        <td className="py-2 pr-3 text-right text-slate-700">
                          {row.avg_tenure?.toFixed(1) ?? "—"} mo
                        </td>
                        <td className="py-2 pr-3 text-right text-slate-700">
                          ${row.avg_monthly_charges?.toFixed(2) ?? "—"}
                        </td>
                        {overview.kpis.has_actual_churn && (
                          <td className="py-2 text-right font-semibold text-slate-900">
                            {row.actual_churn_rate_pct !== null
                              ? `${row.actual_churn_rate_pct.toFixed(1)}%`
                              : "—"}
                          </td>
                        )}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </ChartCard>

            <ChartCard
              title="Tenure & Monthly Charges Quantiles"
              subtitle="Median and interquartile range (Q1–Q3) by risk tier"
            >
              <div className="overflow-x-auto">
                <table className="min-w-full divide-y divide-slate-200 text-xs">
                  <thead>
                    <tr className="text-left font-semibold uppercase tracking-wider text-slate-500">
                      <th className="py-2 pr-3">Risk Level</th>
                      <th className="py-2 pr-3 text-right">Tenure Median (IQR)</th>
                      <th className="py-2 text-right">Monthly Median (IQR)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {ALL_RISK_LEVELS.map((lvl) => {
                      const tq = overview.tenure_quantiles.find((q) => q.risk_level === lvl);
                      const mq = overview.monthly_charges_quantiles.find(
                        (q) => q.risk_level === lvl
                      );
                      return (
                        <tr key={lvl} className="hover:bg-slate-50">
                          <td className="py-2 pr-3">
                            <RiskBadge level={lvl} />
                          </td>
                          <td className="py-2 pr-3 text-right text-slate-700">
                            {tq
                              ? `${tq.median.toFixed(0)} mo (${tq.q1.toFixed(0)}–${tq.q3.toFixed(0)})`
                              : "—"}
                          </td>
                          <td className="py-2 text-right text-slate-700">
                            {mq
                              ? `$${mq.median.toFixed(2)} ($${mq.q1.toFixed(0)}–$${mq.q3.toFixed(0)})`
                              : "—"}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </ChartCard>
          </div>
        </div>
      )}

      {/* Server-side Filtered & Paginated Customer Table */}
      <div className="mt-6">
        <ChartCard
          title="Scored Customer Risk Explorer"
          subtitle="Server-side filtered, sorted, and paginated customer risk records"
        >
          <div className="mb-4 flex flex-wrap items-center justify-between gap-4">
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-xs font-medium text-slate-600">Risk Tier:</span>
              {ALL_RISK_LEVELS.map((lvl) => {
                const active = selectedRiskLevels.includes(lvl);
                return (
                  <button
                    key={lvl}
                    type="button"
                    onClick={() => toggleRiskLevel(lvl)}
                    className={`rounded-full border px-3 py-1 text-xs font-semibold transition-colors ${
                      active
                        ? "border-brand-600 bg-brand-600 text-white"
                        : "border-slate-300 bg-white text-slate-700 hover:bg-slate-50"
                    }`}
                  >
                    {lvl}
                  </button>
                );
              })}
              {selectedRiskLevels.length > 0 && (
                <button
                  type="button"
                  onClick={() => {
                    setSelectedRiskLevels([]);
                    setPage(1);
                  }}
                  className="text-xs font-medium text-brand-600 hover:underline"
                >
                  Clear
                </button>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <label htmlFor="risk-sort-by" className="text-xs font-medium text-slate-600">
                Sort by:
              </label>
              <select
                id="risk-sort-by"
                value={sortBy}
                onChange={(e) => {
                  setSortBy(e.target.value as RiskSortColumn);
                  setPage(1);
                }}
                className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-800 focus:border-brand-500 focus:outline-none"
              >
                <option value="churn_probability">Churn Score</option>
                <option value="MonthlyCharges">Monthly Charges</option>
                <option value="tenure">Tenure</option>
                <option value="customerID">Customer ID</option>
              </select>
              <button
                type="button"
                onClick={() => {
                  setAscending((prev) => !prev);
                  setPage(1);
                }}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                <ArrowUpDown className="h-3.5 w-3.5" />
                {ascending ? "Asc" : "Desc"}
              </button>
            </div>
          </div>

          {customersLoading && <LoadingState message="Loading customer risk table..." />}

          {!customersLoading && customersError && (
            <ErrorState
              title="Unable to load customers"
              message={customersError}
              onRetry={() => void loadCustomers()}
            />
          )}

          {!customersLoading && !customersError && customersData && (
            <>
              {customersData.customers.length === 0 ? (
                <EmptyState
                  title="No matching customers"
                  description="Try clearing or adjusting your risk-level filter."
                />
              ) : (
                <div className="overflow-x-auto">
                  <table className="min-w-full divide-y divide-slate-200 text-xs">
                    <thead>
                      <tr className="text-left font-semibold uppercase tracking-wider text-slate-500">
                        <th className="py-2 pr-4">Customer ID</th>
                        <th className="py-2 pr-4">Risk Tier</th>
                        <th className="py-2 pr-4 text-right">Churn Score</th>
                        <th className="py-2 pr-4 text-right">Tenure</th>
                        <th className="py-2 pr-4">Contract</th>
                        <th className="py-2 pr-4 text-right">Monthly Charges</th>
                        <th className="py-2 pr-4">Internet</th>
                        <th className="py-2">Tech Support</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {customersData.customers.map((row) => (
                        <tr key={row.customerID} className="hover:bg-slate-50">
                          <td className="py-2 pr-4 font-mono font-semibold text-slate-800">
                            {row.customerID}
                          </td>
                          <td className="py-2 pr-4">
                            <RiskBadge level={row.risk_level} />
                          </td>
                          <td className="py-2 pr-4 text-right font-semibold text-slate-900">
                            {row.churn_probability_pct.toFixed(1)}%
                          </td>
                          <td className="py-2 pr-4 text-right text-slate-700">
                            {row.tenure !== null ? `${row.tenure} mo` : "—"}
                          </td>
                          <td className="py-2 pr-4 text-slate-700">{row.Contract ?? "—"}</td>
                          <td className="py-2 pr-4 text-right text-slate-700">
                            {row.MonthlyCharges !== null
                              ? `$${row.MonthlyCharges.toFixed(2)}`
                              : "—"}
                          </td>
                          <td className="py-2 pr-4 text-slate-600">
                            {row.InternetService ?? "—"}
                          </td>
                          <td className="py-2 text-slate-600">{row.TechSupport ?? "—"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              <PaginationControls
                page={customersData.page}
                totalPages={customersData.total_pages}
                totalItems={customersData.total_filtered}
                pageSize={customersData.page_size}
                onPageChange={setPage}
                onPageSizeChange={(nextSize) => {
                  setPageSize(nextSize);
                  setPage(1);
                }}
                disabled={customersLoading}
              />
            </>
          )}
        </ChartCard>
      </div>
    </PageContainer>
  );
}
