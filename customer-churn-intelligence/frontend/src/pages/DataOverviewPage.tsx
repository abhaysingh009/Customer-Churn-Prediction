import { useCallback, useEffect, useState } from "react";
import { ChartCard } from "../components/cards/ChartCard";
import { MetricCard } from "../components/cards/MetricCard";
import { EmptyState } from "../components/common/EmptyState";
import { ErrorState } from "../components/common/ErrorState";
import { LoadingState } from "../components/common/LoadingState";
import { PageContainer } from "../components/common/PageContainer";
import { PageHeader } from "../components/common/PageHeader";
import { fetchDataOverview } from "../services/dataService";
import type { DataOverviewResponse } from "../types/analytics";

export function DataOverviewPage() {
  const [data, setData] = useState<DataOverviewResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetchDataOverview();
      setData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load data overview.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const whitespaceEntries = data ? Object.entries(data.whitespace_findings) : [];
  const sampleColumns =
    data && data.sample_preview.length > 0 ? Object.keys(data.sample_preview[0]) : [];

  return (
    <PageContainer>
      <PageHeader
        title="Data Overview"
        description="Dataset structure, schema inspection, whitespace-only quality findings, and sample customer records."
        badge="Dataset Inspection"
      />

      {loading && <LoadingState message="Loading dataset schema and sample records..." />}

      {!loading && error && (
        <ErrorState
          title="Unable to load data overview"
          message={error}
          onRetry={() => void load()}
        />
      )}

      {!loading && !error && !data && (
        <EmptyState
          title="No dataset summary available"
          description="The backend returned no data overview."
        />
      )}

      {!loading && !error && data && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <MetricCard
              label="Total Rows"
              value={data.summary.num_rows.toLocaleString()}
              sublabel="Raw customer records"
            />
            <MetricCard
              label="Total Columns"
              value={data.summary.num_columns}
              sublabel="Features + identifier + target"
            />
            <MetricCard
              label="Duplicate Rows"
              value={data.summary.duplicate_rows}
              accent={data.summary.duplicate_rows === 0 ? "low" : "medium"}
              sublabel="Exact duplicate check"
            />
            <MetricCard
              label="Memory Footprint"
              value={`${data.summary.memory_mb.toFixed(2)} MB`}
              sublabel="In-memory DataFrame usage"
            />
          </div>

          {whitespaceEntries.length > 0 && (
            <div className="rounded-xl border border-amber-200 bg-amber-50/70 px-5 py-4 text-sm text-amber-900">
              <p className="font-semibold">Data Quality Finding: Whitespace-Only Values</p>
              <div className="mt-1.5 flex flex-wrap gap-3 text-xs">
                {whitespaceEntries.map(([col, count]) => (
                  <span
                    key={col}
                    className="rounded-md bg-white px-2.5 py-1 font-medium text-amber-900 ring-1 ring-amber-200"
                  >
                    <code className="font-mono">{col}</code>: {count} whitespace-only rows
                  </span>
                ))}
              </div>
            </div>
          )}

          <ChartCard
            title="Schema & Data Quality Summary"
            subtitle="Column data types, missing values, whitespace-only entries, and cardinality"
          >
            <div className="overflow-x-auto">
              <table className="min-w-full divide-y divide-slate-200 text-sm">
                <thead>
                  <tr className="text-left text-xs font-semibold uppercase tracking-wider text-slate-500">
                    <th className="py-2 pr-4">Column</th>
                    <th className="py-2 pr-4">Raw Dtype</th>
                    <th className="py-2 pr-4 text-right">Null Count</th>
                    <th className="py-2 pr-4 text-right">Whitespace-Only</th>
                    <th className="py-2 text-right">Unique Values</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {data.schema_summary.map((col) => (
                    <tr key={col.column} className="hover:bg-slate-50">
                      <td className="py-2 pr-4 font-mono text-xs font-semibold text-slate-800">
                        {col.column}
                      </td>
                      <td className="py-2 pr-4 font-mono text-xs text-slate-600">
                        {col.raw_dtype}
                      </td>
                      <td className="py-2 pr-4 text-right text-slate-700">{col.null_count}</td>
                      <td className="py-2 pr-4 text-right">
                        <span
                          className={
                            col.whitespace_only_count > 0
                              ? "rounded bg-amber-100 px-1.5 py-0.5 font-semibold text-amber-800"
                              : "text-slate-600"
                          }
                        >
                          {col.whitespace_only_count}
                        </span>
                      </td>
                      <td className="py-2 text-right text-slate-700">
                        {col.unique_count.toLocaleString()}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </ChartCard>

          <ChartCard
            title="Sample Records Preview"
            subtitle={`Showing ${data.sample_preview.length} raw records from the dataset`}
          >
            {data.sample_preview.length === 0 ? (
              <EmptyState title="No preview rows" description="Sample preview is empty." />
            ) : (
              <div className="overflow-x-auto">
                <table className="min-w-full divide-y divide-slate-200 text-xs">
                  <thead>
                    <tr className="text-left font-semibold uppercase tracking-wider text-slate-500">
                      {sampleColumns.map((col) => (
                        <th key={col} className="whitespace-nowrap py-2 pr-4">
                          {col}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {data.sample_preview.map((row, idx) => (
                      <tr key={idx} className="hover:bg-slate-50">
                        {sampleColumns.map((col) => (
                          <td key={col} className="whitespace-nowrap py-2 pr-4 text-slate-700">
                            {row[col] === null || row[col] === undefined ? "—" : String(row[col])}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </ChartCard>
        </div>
      )}
    </PageContainer>
  );
}
