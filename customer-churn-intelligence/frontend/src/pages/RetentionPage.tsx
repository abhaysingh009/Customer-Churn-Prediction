import { useCallback, useEffect, useState } from "react";
import { ArrowUpDown, Download } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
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
import { PriorityBadge } from "../components/common/PriorityBadge";
import { RiskBadge } from "../components/common/RiskBadge";
import {
  fetchRetentionCustomers,
  fetchRetentionOverview,
  getRetentionExportUrl,
} from "../services/retentionService";
import type {
  DataScope,
  RetentionCustomersResponse,
  RetentionOverviewResponse,
  RetentionSortColumn,
  RiskLevel,
} from "../types/customer";
import { downloadCsvFromEndpoint } from "../utils/csvDownload";

const ALL_RISK_LEVELS: RiskLevel[] = ["Low Risk", "Medium Risk", "High Risk"];

export function RetentionPage() {
  const [scope, setScope] = useState<DataScope>("test");
  const [overview, setOverview] = useState<RetentionOverviewResponse | null>(null);
  const [overviewLoading, setOverviewLoading] = useState(true);
  const [overviewError, setOverviewError] = useState<string | null>(null);

  const [selectedPriorityTiers, setSelectedPriorityTiers] = useState<string[]>([]);
  const [selectedRiskLevels, setSelectedRiskLevels] = useState<RiskLevel[]>([]);
  const [selectedAction, setSelectedAction] = useState<string>("");
  const [sortBy, setSortBy] = useState<RetentionSortColumn>("churn_probability");
  const [ascending, setAscending] = useState<boolean>(false);
  const [page, setPage] = useState<number>(1);
  const [pageSize, setPageSize] = useState<number>(25);

  const [customersData, setCustomersData] = useState<RetentionCustomersResponse | null>(
    null
  );
  const [customersLoading, setCustomersLoading] = useState(true);
  const [customersError, setCustomersError] = useState<string | null>(null);

  const [exporting, setExporting] = useState(false);
  const [exportError, setExportError] = useState<string | null>(null);

  const loadOverview = useCallback(async (targetScope: DataScope) => {
    setOverviewLoading(true);
    setOverviewError(null);
    try {
      const res = await fetchRetentionOverview(targetScope);
      setOverview(res);
    } catch (err) {
      setOverviewError(
        err instanceof Error ? err.message : "Failed to load retention intelligence overview."
      );
    } finally {
      setOverviewLoading(false);
    }
  }, []);

  const loadCustomers = useCallback(async () => {
    setCustomersLoading(true);
    setCustomersError(null);
    try {
      const res = await fetchRetentionCustomers({
        scope,
        priorityTiers:
          selectedPriorityTiers.length > 0 ? selectedPriorityTiers : undefined,
        riskLevels: selectedRiskLevels.length > 0 ? selectedRiskLevels : undefined,
        primaryActions: selectedAction ? [selectedAction] : undefined,
        sortBy,
        ascending,
        page,
        pageSize,
      });
      setCustomersData(res);
    } catch (err) {
      setCustomersError(
        err instanceof Error ? err.message : "Failed to load retention customer list."
      );
    } finally {
      setCustomersLoading(false);
    }
  }, [
    scope,
    selectedPriorityTiers,
    selectedRiskLevels,
    selectedAction,
    sortBy,
    ascending,
    page,
    pageSize,
  ]);

  useEffect(() => {
    void loadOverview(scope);
  }, [scope, loadOverview]);

  useEffect(() => {
    void loadCustomers();
  }, [loadCustomers]);

  const handleScopeChange = (nextScope: DataScope) => {
    setScope(nextScope);
    setSelectedPriorityTiers([]);
    setSelectedRiskLevels([]);
    setSelectedAction("");
    setPage(1);
  };

  const togglePriorityTier = (tier: string) => {
    setSelectedPriorityTiers((prev) =>
      prev.includes(tier) ? prev.filter((item) => item !== tier) : [...prev, tier]
    );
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
      const url = getRetentionExportUrl({
        scope,
        priorityTiers:
          selectedPriorityTiers.length > 0 ? selectedPriorityTiers : undefined,
        riskLevels: selectedRiskLevels.length > 0 ? selectedRiskLevels : undefined,
        primaryActions: selectedAction ? [selectedAction] : undefined,
      });
      await downloadCsvFromEndpoint(url, `retention_targeting_list_${scope}.csv`);
    } catch (err) {
      setExportError(err instanceof Error ? err.message : "Retention CSV export failed.");
    } finally {
      setExporting(false);
    }
  };

  return (
    <PageContainer>
      <PageHeader
        title="Retention Intelligence"
        description="Prioritize customer outreach by risk tier and billing exposure, inspect recommended retention plays, and export targeted customer lists."
        badge="Action Planning"
      />

      <div className="mb-6 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-2">
          <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">
            Targeting Scope:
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

        <button
          type="button"
          onClick={() => void handleExport()}
          disabled={exporting}
          className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-4 py-2 text-xs font-semibold text-slate-800 shadow-sm hover:bg-slate-50 disabled:opacity-50"
        >
          <Download className="h-4 w-4" />
          {exporting ? "Exporting CSV..." : "Export Filtered Targeting CSV"}
        </button>
      </div>

      {exportError && (
        <div className="mb-4 rounded-lg border border-rose-200 bg-rose-50 px-4 py-2.5 text-xs text-rose-700">
          {exportError}
        </div>
      )}

      {overviewLoading && <LoadingState message="Loading retention intelligence overview..." />}

      {!overviewLoading && overviewError && (
        <ErrorState
          title="Unable to load retention overview"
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
              sublabel={`${overview.kpis.at_risk_count.toLocaleString()} at-risk (Medium + High)`}
            />
            <MetricCard
              label="High-Risk Customers"
              value={overview.kpis.high_risk_count.toLocaleString()}
              sublabel="Immediate outreach priority"
              accent="high"
            />
            <MetricCard
              label="High-Risk Billing Exposure"
              value={`\$${overview.kpis.high_risk_monthly_revenue.toLocaleString(undefined, {
                maximumFractionDigits: 0,
              })}/mo`}
              sublabel="Monthly charges in High Risk tier"
              accent="high"
            />
            <MetricCard
              label="At-Risk Billing Exposure"
              value={`\$${overview.kpis.total_at_risk_monthly_revenue.toLocaleString(undefined, {
                maximumFractionDigits: 0,
              })}/mo`}
              sublabel="Monthly charges across Medium + High Risk"
              accent="medium"
            />
          </div>

          <div className="space-y-2 rounded-xl border border-slate-200 bg-slate-50 px-4 py-3 text-xs text-slate-700">
            <p>{overview.billing_exposure_disclaimer}</p>
            <p className="text-slate-600">{overview.methodology_note}</p>
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <ChartCard
              title="Priority Tier Distribution"
              subtitle="Customer counts across retention priority tiers"
            >
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={overview.priority_summary}
                    margin={{ top: 10, right: 16, left: 0, bottom: 5 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                    <XAxis dataKey="priority_tier" tick={{ fontSize: 11, fill: "#475569" }} />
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
                    <Bar
                      dataKey="customer_count"
                      fill="#2563eb"
                      radius={[6, 6, 0, 0]}
                      maxBarSize={64}
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </ChartCard>

            <ChartCard
              title="Recommended Play Coverage (At-Risk)"
              subtitle="At-risk customers targeted by each retention action"
            >
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={overview.action_summary}
                    layout="vertical"
                    margin={{ top: 5, right: 20, left: 20, bottom: 5 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" horizontal={false} />
                    <XAxis type="number" tick={{ fontSize: 11, fill: "#475569" }} />
                    <YAxis
                      type="category"
                      dataKey="recommended_action"
                      width={170}
                      tick={{ fontSize: 11, fill: "#334155" }}
                    />
                    <Tooltip
                      formatter={(val) => [
                        Number(val ?? 0).toLocaleString(),
                        "At-Risk Customers Targeted",
                      ]}
                    />
                    <Bar
                      dataKey="at_risk_customers_targeted"
                      fill="#0d9488"
                      radius={[0, 4, 4, 0]}
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </ChartCard>
          </div>

          <ChartCard
            title="Priority Tier Summary"
            subtitle="Customer counts, monthly billing exposure, and average churn score per priority tier"
          >
            <div className="overflow-x-auto">
              <table className="min-w-full divide-y divide-slate-200 text-xs">
                <thead>
                  <tr className="text-left font-semibold uppercase tracking-wider text-slate-500">
                    <th className="py-2 pr-4">Priority Tier</th>
                    <th className="py-2 pr-4 text-right">Customers</th>
                    <th className="py-2 pr-4 text-right">Share</th>
                    <th className="py-2 pr-4 text-right">Total Monthly Billing</th>
                    <th className="py-2 pr-4 text-right">Avg Monthly</th>
                    <th className="py-2 text-right">Avg Churn Score</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {overview.priority_summary.map((row) => (
                    <tr key={row.priority_tier} className="hover:bg-slate-50">
                      <td className="py-2 pr-4">
                        <PriorityBadge tier={row.priority_tier} />
                      </td>
                      <td className="py-2 pr-4 text-right font-medium text-slate-800">
                        {row.customer_count.toLocaleString()}
                      </td>
                      <td className="py-2 pr-4 text-right text-slate-600">
                        {row.customer_pct.toFixed(1)}%
                      </td>
                      <td className="py-2 pr-4 text-right font-medium text-slate-800">
                        ${row.total_monthly_charges.toLocaleString(undefined, {
                          maximumFractionDigits: 0,
                        })}
                      </td>
                      <td className="py-2 pr-4 text-right text-slate-700">
                        ${row.avg_monthly_charges.toFixed(2)}
                      </td>
                      <td className="py-2 text-right font-semibold text-slate-900">
                        {row.avg_churn_probability_pct.toFixed(1)}%
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </ChartCard>
        </div>
      )}

      {/* Retention Customer Targeting Table */}
      <div className="mt-6">
        <ChartCard
          title="Retention Customer Targeting List"
          subtitle="Filter by priority tier, risk level, and primary retention play (server-side)"
        >
          <div className="mb-4 space-y-3">
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-xs font-medium text-slate-600">Priority:</span>
              {(overview?.available_priority_tiers ?? []).map((tier) => {
                const active = selectedPriorityTiers.includes(tier);
                return (
                  <button
                    key={tier}
                    type="button"
                    onClick={() => togglePriorityTier(tier)}
                    className={`rounded-full border px-3 py-1 text-xs font-semibold transition-colors ${
                      active
                        ? "border-brand-600 bg-brand-600 text-white"
                        : "border-slate-300 bg-white text-slate-700 hover:bg-slate-50"
                    }`}
                  >
                    {tier}
                  </button>
                );
              })}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-xs font-medium text-slate-600">Risk:</span>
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

                <select
                  aria-label="Filter by primary retention action"
                  value={selectedAction}
                  onChange={(e) => {
                    setSelectedAction(e.target.value);
                    setPage(1);
                  }}
                  className="ml-2 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-800 focus:border-brand-500 focus:outline-none"
                >
                  <option value="">All Primary Plays</option>
                  {(overview?.available_primary_actions ?? []).map((act) => (
                    <option key={act} value={act}>
                      {act}
                    </option>
                  ))}
                </select>
              </div>

              <div className="flex items-center gap-2">
                <label htmlFor="retention-sort" className="text-xs font-medium text-slate-600">
                  Sort:
                </label>
                <select
                  id="retention-sort"
                  value={sortBy}
                  onChange={(e) => {
                    setSortBy(e.target.value as RetentionSortColumn);
                    setPage(1);
                  }}
                  className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-800 focus:border-brand-500 focus:outline-none"
                >
                  <option value="churn_probability">Churn Score</option>
                  <option value="MonthlyCharges">Monthly Charges</option>
                  <option value="tenure">Tenure</option>
                  <option value="priority_tier">Priority Tier</option>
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
          </div>

          {customersLoading && <LoadingState message="Loading retention targeting list..." />}

          {!customersLoading && customersError && (
            <ErrorState
              title="Unable to load retention customers"
              message={customersError}
              onRetry={() => void loadCustomers()}
            />
          )}

          {!customersLoading && !customersError && customersData && (
            <>
              {customersData.customers.length === 0 ? (
                <EmptyState
                  title="No customers match these filters"
                  description="Adjust priority tier, risk level, or primary play filters."
                />
              ) : (
                <div className="overflow-x-auto">
                  <table className="min-w-full divide-y divide-slate-200 text-xs">
                    <thead>
                      <tr className="text-left font-semibold uppercase tracking-wider text-slate-500">
                        <th className="py-2 pr-3">Customer ID</th>
                        <th className="py-2 pr-3">Priority</th>
                        <th className="py-2 pr-3">Risk</th>
                        <th className="py-2 pr-3 text-right">Score</th>
                        <th className="py-2 pr-3 text-right">Monthly</th>
                        <th className="py-2 pr-3 text-right">Tenure</th>
                        <th className="py-2 pr-3">Contract</th>
                        <th className="py-2 pr-3">Primary Play</th>
                        <th className="py-2">All Recommended Actions</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {customersData.customers.map((row) => (
                        <tr key={row.customerID} className="hover:bg-slate-50">
                          <td className="py-2.5 pr-3 font-mono font-semibold text-slate-800">
                            {row.customerID}
                          </td>
                          <td className="py-2.5 pr-3">
                            <PriorityBadge tier={row.priority_tier} />
                          </td>
                          <td className="py-2.5 pr-3">
                            <RiskBadge level={row.risk_level} />
                          </td>
                          <td className="py-2.5 pr-3 text-right font-semibold text-slate-900">
                            {row.churn_probability_pct.toFixed(1)}%
                          </td>
                          <td className="py-2.5 pr-3 text-right text-slate-700">
                            {row.MonthlyCharges !== null
                              ? `$${row.MonthlyCharges.toFixed(2)}`
                              : "—"}
                          </td>
                          <td className="py-2.5 pr-3 text-right text-slate-700">
                            {row.tenure !== null ? `${row.tenure} mo` : "—"}
                          </td>
                          <td className="py-2.5 pr-3 text-slate-700">{row.Contract ?? "—"}</td>
                          <td className="py-2.5 pr-3 font-medium text-slate-800">
                            {row.primary_action}
                          </td>
                          <td className="max-w-xs py-2.5 text-slate-600">
                            {row.recommended_actions}
                          </td>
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
