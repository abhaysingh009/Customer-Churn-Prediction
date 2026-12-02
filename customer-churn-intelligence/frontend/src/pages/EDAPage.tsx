import { useCallback, useEffect, useState } from "react";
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
import { ErrorState } from "../components/common/ErrorState";
import { LoadingState } from "../components/common/LoadingState";
import { PageContainer } from "../components/common/PageContainer";
import { PageHeader } from "../components/common/PageHeader";
import {
  fetchEdaCategory,
  fetchEdaNumeric,
  fetchEdaOverview,
  fetchEdaSegments,
} from "../services/edaService";
import type {
  EdaCategoryResponse,
  EdaNumericResponse,
  EdaOverviewResponse,
  EdaSegmentsResponse,
} from "../types/analytics";

export function EDAPage() {
  const [overview, setOverview] = useState<EdaOverviewResponse | null>(null);
  const [segments, setSegments] = useState<EdaSegmentsResponse | null>(null);
  const [selectedCategory, setSelectedCategory] = useState<string>("");
  const [categoryData, setCategoryData] = useState<EdaCategoryResponse | null>(null);
  const [selectedNumeric, setSelectedNumeric] = useState<string>("");
  const [numericData, setNumericData] = useState<EdaNumericResponse | null>(null);

  const [loading, setLoading] = useState(true);
  const [catLoading, setCatLoading] = useState(false);
  const [numLoading, setNumLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadInitial = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [ov, seg] = await Promise.all([fetchEdaOverview(), fetchEdaSegments()]);
      setOverview(ov);
      setSegments(seg);

      const defaultCat =
        ov.supported_categorical_columns.includes("Contract")
          ? "Contract"
          : ov.supported_categorical_columns[0] ?? "";
      const defaultNum =
        ov.supported_numerical_columns.includes("tenure")
          ? "tenure"
          : ov.supported_numerical_columns[0] ?? "";

      setSelectedCategory(defaultCat);
      setSelectedNumeric(defaultNum);

      const [catRes, numRes] = await Promise.all([
        defaultCat ? fetchEdaCategory(defaultCat) : Promise.resolve(null),
        defaultNum ? fetchEdaNumeric(defaultNum, 15) : Promise.resolve(null),
      ]);
      setCategoryData(catRes);
      setNumericData(numRes);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load EDA analytics.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadInitial();
  }, [loadInitial]);

  const handleCategoryChange = async (col: string) => {
    setSelectedCategory(col);
    setCatLoading(true);
    try {
      const res = await fetchEdaCategory(col);
      setCategoryData(res);
    } catch {
      setCategoryData(null);
    } finally {
      setCatLoading(false);
    }
  };

  const handleNumericChange = async (col: string) => {
    setSelectedNumeric(col);
    setNumLoading(true);
    try {
      const res = await fetchEdaNumeric(col, 15);
      setNumericData(res);
    } catch {
      setNumericData(null);
    } finally {
      setNumLoading(false);
    }
  };

  const numericFeatures = overview
    ? overview.numerical_correlation.map((row) => row.feature)
    : [];

  return (
    <PageContainer>
      <PageHeader
        title="Exploratory Data Analysis"
        description="Interactive categorical churn breakdowns, numerical distributions by churn status, tenure cohorts, correlations, and segment risk."
        badge="Interactive EDA"
      />

      {loading && <LoadingState message="Loading exploratory data analysis..." />}

      {!loading && error && (
        <ErrorState title="Unable to load EDA" message={error} onRetry={() => void loadInitial()} />
      )}

      {!loading && !error && overview && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <MetricCard
              label="Total Customers"
              value={overview.kpis.total_customers.toLocaleString()}
              sublabel={`${overview.kpis.total_columns} columns`}
            />
            <MetricCard
              label="Churned Customers"
              value={overview.kpis.churned_customers.toLocaleString()}
              sublabel={
                overview.kpis.churn_rate_pct !== null
                  ? `${overview.kpis.churn_rate_pct.toFixed(1)}% churn rate`
                  : undefined
              }
              accent="high"
            />
            <MetricCard
              label="Retained Customers"
              value={overview.kpis.retained_customers.toLocaleString()}
              sublabel={
                overview.kpis.retention_rate_pct !== null
                  ? `${overview.kpis.retention_rate_pct.toFixed(1)}% retention rate`
                  : undefined
              }
              accent="low"
            />
            <MetricCard
              label="Coerced TotalCharges"
              value={
                overview.data_quality_note.total_charges_whitespace_or_empty_to_nan ?? 0
              }
              sublabel="Blank values converted to NaN"
              accent="medium"
            />
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <ChartCard
              title="Churn Rate by Tenure Group"
              subtitle="Customer churn percentage across lifecycle tenure bands"
            >
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={overview.tenure_groups}
                    margin={{ top: 10, right: 16, left: 0, bottom: 5 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                    <XAxis dataKey="tenure_group" tick={{ fontSize: 12, fill: "#475569" }} />
                    <YAxis unit="%" tick={{ fontSize: 12, fill: "#475569" }} />
                    <Tooltip
                      formatter={(val, _name, item) => {
                        const cnt = (item?.payload as { customer_count?: number } | undefined)
                          ?.customer_count;
                        return [
                          `${Number(val ?? 0).toFixed(1)}% (${cnt ?? 0} customers)`,
                          "Churn Rate",
                        ];
                      }}
                    />
                    <Bar dataKey="churn_rate_pct" fill="#ef4444" radius={[6, 6, 0, 0]} maxBarSize={56} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </ChartCard>

            <ChartCard
              title="Categorical Feature Churn Breakdown"
              subtitle="Select a categorical feature to inspect churn rate by category"
            >
              <div className="mb-3 flex items-center justify-between gap-3">
                <label
                  htmlFor="eda-category-select"
                  className="text-xs font-medium text-slate-600"
                >
                  Feature:
                </label>
                <select
                  id="eda-category-select"
                  value={selectedCategory}
                  onChange={(e) => void handleCategoryChange(e.target.value)}
                  className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-800 focus:border-brand-500 focus:outline-none"
                >
                  {overview.supported_categorical_columns.map((col) => (
                    <option key={col} value={col}>
                      {col}
                    </option>
                  ))}
                </select>
              </div>

              {catLoading ? (
                <div className="flex h-56 items-center justify-center text-xs text-slate-500">
                  Loading {selectedCategory}...
                </div>
              ) : (
                <div className="h-56 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={categoryData?.categories ?? []}
                      margin={{ top: 10, right: 16, left: 0, bottom: 5 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                      <XAxis dataKey="category" tick={{ fontSize: 11, fill: "#475569" }} />
                      <YAxis unit="%" tick={{ fontSize: 12, fill: "#475569" }} />
                      <Tooltip
                        formatter={(val, _name, item) => {
                          const cnt = (item?.payload as { customer_count?: number } | undefined)
                            ?.customer_count;
                          return [
                            `${Number(val ?? 0).toFixed(1)}% (${cnt ?? 0} customers)`,
                            "Churn Rate",
                          ];
                        }}
                      />
                      <Bar dataKey="churn_rate_pct" radius={[6, 6, 0, 0]} maxBarSize={52}>
                        {(categoryData?.categories ?? []).map((entry) => (
                          <Cell
                            key={entry.category}
                            fill={
                              entry.churn_rate_pct >= 35
                                ? "#ef4444"
                                : entry.churn_rate_pct >= 20
                                  ? "#f59e0b"
                                  : "#0d9488"
                            }
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              )}
            </ChartCard>
          </div>

          <ChartCard
            title="Numerical Distribution by Churn Status"
            subtitle="Histogram comparing Churned (Yes) vs. Retained (No) customers"
          >
            <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2">
                <label htmlFor="eda-numeric-select" className="text-xs font-medium text-slate-600">
                  Numerical Feature:
                </label>
                <select
                  id="eda-numeric-select"
                  value={selectedNumeric}
                  onChange={(e) => void handleNumericChange(e.target.value)}
                  className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-800 focus:border-brand-500 focus:outline-none"
                >
                  {overview.supported_numerical_columns.map((col) => (
                    <option key={col} value={col}>
                      {col}
                    </option>
                  ))}
                </select>
              </div>

              {numericData?.summary.overall && (
                <div className="flex flex-wrap gap-4 text-xs text-slate-600">
                  <span>
                    Mean:{" "}
                    <strong className="text-slate-900">
                      {numericData.summary.overall.mean?.toFixed(2) ?? "—"}
                    </strong>
                  </span>
                  <span>
                    Median:{" "}
                    <strong className="text-slate-900">
                      {numericData.summary.overall.median?.toFixed(2) ?? "—"}
                    </strong>
                  </span>
                  <span>
                    Std:{" "}
                    <strong className="text-slate-900">
                      {numericData.summary.overall.std?.toFixed(2) ?? "—"}
                    </strong>
                  </span>
                </div>
              )}
            </div>

            {numLoading ? (
              <div className="flex h-64 items-center justify-center text-xs text-slate-500">
                Loading {selectedNumeric} distribution...
              </div>
            ) : (
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={numericData?.histogram ?? []}
                    margin={{ top: 10, right: 16, left: 0, bottom: 20 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                    <XAxis
                      dataKey="bin_label"
                      tick={{ fontSize: 10, fill: "#475569" }}
                      interval={1}
                      angle={-20}
                      textAnchor="end"
                    />
                    <YAxis tick={{ fontSize: 12, fill: "#475569" }} />
                    <Tooltip />
                    <Legend verticalAlign="top" height={28} />
                    <Bar
                      dataKey="churn_no_count"
                      name="Retained (No)"
                      fill="#0d9488"
                      radius={[3, 3, 0, 0]}
                    />
                    <Bar
                      dataKey="churn_yes_count"
                      name="Churned (Yes)"
                      fill="#ef4444"
                      radius={[3, 3, 0, 0]}
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            )}
          </ChartCard>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <ChartCard
              title="High-Risk Contract & Internet Segments"
              subtitle={`Segments with at least ${segments?.min_count ?? 30} customers sorted by churn rate`}
            >
              <div className="overflow-x-auto">
                <table className="min-w-full divide-y divide-slate-200 text-sm">
                  <thead>
                    <tr className="text-left text-xs font-semibold uppercase tracking-wider text-slate-500">
                      <th className="py-2 pr-3">Contract</th>
                      <th className="py-2 pr-3">Internet Service</th>
                      <th className="py-2 pr-3 text-right">Customers</th>
                      <th className="py-2 text-right">Churn Rate</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {(segments?.segments ?? []).map((seg) => (
                      <tr
                        key={`${seg.Contract}-${seg.InternetService}`}
                        className="hover:bg-slate-50"
                      >
                        <td className="py-2 pr-3 font-medium text-slate-800">{seg.Contract}</td>
                        <td className="py-2 pr-3 text-slate-600">{seg.InternetService}</td>
                        <td className="py-2 pr-3 text-right text-slate-700">
                          {seg.customer_count.toLocaleString()}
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

            <ChartCard
              title="Numerical Correlation Matrix"
              subtitle="Pearson correlation across numerical features and encoded churn"
            >
              <div className="overflow-x-auto">
                <table className="min-w-full divide-y divide-slate-200 text-xs">
                  <thead>
                    <tr className="text-left font-semibold uppercase tracking-wider text-slate-500">
                      <th className="py-2 pr-3">Feature</th>
                      {numericFeatures.map((col) => (
                        <th key={col} className="py-2 pr-3 text-right">
                          {col}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {overview.numerical_correlation.map((row) => (
                      <tr key={row.feature} className="hover:bg-slate-50">
                        <td className="py-2 pr-3 font-semibold text-slate-800">{row.feature}</td>
                        {numericFeatures.map((col) => {
                          const val = row[col];
                          return (
                            <td key={col} className="py-2 pr-3 text-right font-mono text-slate-700">
                              {typeof val === "number" ? val.toFixed(2) : String(val ?? "—")}
                            </td>
                          );
                        })}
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
