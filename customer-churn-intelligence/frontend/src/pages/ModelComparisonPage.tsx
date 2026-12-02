import { useCallback, useEffect, useState } from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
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
import { fetchModelComparison } from "../services/modelService";
import type { ModelComparisonResponse, ModelPhase } from "../types/analytics";

const PHASE_OPTIONS: Array<{ value: ModelPhase; label: string; description: string }> = [
  {
    value: "revision_1",
    label: "Revision 1 (Authoritative)",
    description: "Threshold-tuned final model comparison with balanced F1 optimization.",
  },
  {
    value: "optimization",
    label: "Hyperparameter Optimization",
    description: "Tuned candidate models and threshold tradeoff evaluation.",
  },
  {
    value: "baseline",
    label: "Baseline Models",
    description: "Initial untuned baseline classifiers on the held-out test set.",
  },
];

function formatCell(val: string | number | boolean | undefined): string {
  if (val === undefined || val === null) return "—";
  if (typeof val === "boolean") return val ? "Yes" : "No";
  if (typeof val === "number") return Number.isInteger(val) ? String(val) : val.toFixed(4);
  return String(val);
}

export function ModelComparisonPage() {
  const [phase, setPhase] = useState<ModelPhase>("revision_1");
  const [data, setData] = useState<ModelComparisonResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async (selectedPhase: ModelPhase) => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetchModelComparison(selectedPhase);
      setData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load model comparison.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load(phase);
  }, [phase, load]);

  const tableColumns =
    data && data.test_comparison.length > 0 ? Object.keys(data.test_comparison[0]) : [];

  return (
    <PageContainer>
      <PageHeader
        title="Model Training & Comparison"
        description="Compare baseline, hyperparameter-tuned, and threshold-optimized models using saved evaluation artifacts."
        badge="Model Governance"
      />

      <div className="mb-6 flex flex-wrap gap-2">
        {PHASE_OPTIONS.map((opt) => {
          const active = phase === opt.value;
          return (
            <button
              key={opt.value}
              type="button"
              onClick={() => setPhase(opt.value)}
              className={`rounded-lg border px-4 py-2 text-xs font-semibold transition-colors ${
                active
                  ? "border-brand-600 bg-brand-600 text-white shadow-sm"
                  : "border-slate-200 bg-white text-slate-700 hover:bg-slate-50"
              }`}
            >
              {opt.label}
            </button>
          );
        })}
      </div>

      {loading && <LoadingState message={`Loading ${phase} evaluation artifacts...`} />}

      {!loading && error && (
        <ErrorState
          title="Unable to load model comparison"
          message={error}
          onRetry={() => void load(phase)}
        />
      )}

      {!loading && !error && !data && (
        <EmptyState
          title="No model comparison data"
          description="No evaluation records were returned for this phase."
        />
      )}

      {!loading && !error && data && (
        <div className="space-y-6">
          {data.metadata && (
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
              <MetricCard
                label="Best Model"
                value={
                  data.metadata.best_model_name ?? data.metadata.best_tuned_model ?? "—"
                }
                sublabel={`Phase: ${data.phase}`}
                accent="low"
              />
              <MetricCard
                label="Selected Threshold"
                value={
                  data.metadata.selected_threshold !== undefined
                    ? data.metadata.selected_threshold.toFixed(2)
                    : "0.50"
                }
                sublabel={data.metadata.threshold_method ?? "Default decision boundary"}
              />
              <MetricCard
                label="Evaluated Models"
                value={data.test_comparison.length}
                sublabel="Held-out test comparison"
              />
              <MetricCard
                label="Confusion Matrices"
                value={data.confusion_matrices?.length ?? 0}
                sublabel="Available error breakdowns"
              />
            </div>
          )}

          <ChartCard
            title="Held-Out Test Set Model Comparison"
            subtitle={PHASE_OPTIONS.find((p) => p.value === phase)?.description}
          >
            {data.test_comparison.length === 0 ? (
              <EmptyState
                title="No comparison rows"
                description="No model metrics were found for this phase."
              />
            ) : (
              <div className="overflow-x-auto">
                <table className="min-w-full divide-y divide-slate-200 text-xs">
                  <thead>
                    <tr className="text-left font-semibold uppercase tracking-wider text-slate-500">
                      {tableColumns.map((col) => (
                        <th key={col} className="whitespace-nowrap py-2 pr-4">
                          {col.replace(/_/g, " ")}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {data.test_comparison.map((row, idx) => (
                      <tr key={idx} className="hover:bg-slate-50">
                        {tableColumns.map((col) => (
                          <td
                            key={col}
                            className="whitespace-nowrap py-2.5 pr-4 font-medium text-slate-700"
                          >
                            {formatCell(row[col])}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </ChartCard>

          {data.threshold_tradeoff && data.threshold_tradeoff.length > 0 && (
            <ChartCard
              title="Threshold Tradeoff Curve"
              subtitle="Precision, Recall, and F1 Score across decision thresholds"
            >
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart
                    data={data.threshold_tradeoff}
                    margin={{ top: 10, right: 20, left: 0, bottom: 5 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis
                      dataKey="threshold"
                      tick={{ fontSize: 11, fill: "#475569" }}
                      tickFormatter={(v) => Number(v).toFixed(2)}
                    />
                    <YAxis domain={[0, 1]} tick={{ fontSize: 12, fill: "#475569" }} />
                    <Tooltip formatter={(v) => Number(v ?? 0).toFixed(4)} />
                    <Legend />
                    <Line
                      type="monotone"
                      dataKey="precision"
                      name="Precision"
                      stroke="#2563eb"
                      strokeWidth={2}
                      dot={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="recall"
                      name="Recall"
                      stroke="#ef4444"
                      strokeWidth={2}
                      dot={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="f1_score"
                      name="F1 Score"
                      stroke="#10b981"
                      strokeWidth={2.5}
                      dot={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </ChartCard>
          )}

          {data.confusion_matrices && data.confusion_matrices.length > 0 && (
            <ChartCard
              title="Confusion Matrix Breakdown"
              subtitle="True Negatives, False Positives, False Negatives, and True Positives per model"
            >
              <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
                {data.confusion_matrices.map((cm) => (
                  <div
                    key={cm.model}
                    className="rounded-lg border border-slate-200 bg-slate-50/70 p-4"
                  >
                    <p className="mb-3 text-xs font-semibold text-slate-800">{cm.model}</p>
                    <div className="grid grid-cols-2 gap-2 text-center text-xs">
                      <div className="rounded bg-emerald-50 p-2 text-emerald-800 ring-1 ring-emerald-200">
                        <div className="font-semibold">TN</div>
                        <div className="text-base font-bold">{cm.tn}</div>
                      </div>
                      <div className="rounded bg-amber-50 p-2 text-amber-800 ring-1 ring-amber-200">
                        <div className="font-semibold">FP</div>
                        <div className="text-base font-bold">{cm.fp}</div>
                      </div>
                      <div className="rounded bg-rose-50 p-2 text-rose-800 ring-1 ring-rose-200">
                        <div className="font-semibold">FN</div>
                        <div className="text-base font-bold">{cm.fn}</div>
                      </div>
                      <div className="rounded bg-brand-50 p-2 text-brand-800 ring-1 ring-brand-200">
                        <div className="font-semibold">TP</div>
                        <div className="text-base font-bold">{cm.tp}</div>
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            </ChartCard>
          )}
        </div>
      )}
    </PageContainer>
  );
}
