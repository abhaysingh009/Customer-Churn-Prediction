import { useCallback, useEffect, useState } from "react";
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
import { ShapContributionChart } from "../components/charts/ShapContributionChart";
import { ErrorState } from "../components/common/ErrorState";
import { LoadingState } from "../components/common/LoadingState";
import { PageContainer } from "../components/common/PageContainer";
import { PageHeader } from "../components/common/PageHeader";
import {
  fetchGlobalExplainability,
  fetchTestCustomerExplanation,
} from "../services/explainabilityService";
import type {
  GlobalExplainabilityResponse,
  TestCustomerExplanationResponse,
} from "../types/customer";

export function ExplainabilityPage() {
  const [globalData, setGlobalData] = useState<GlobalExplainabilityResponse | null>(null);
  const [globalLoading, setGlobalLoading] = useState(true);
  const [globalError, setGlobalError] = useState<string | null>(null);

  const [customerIndexInput, setCustomerIndexInput] = useState<string>("0");
  const [indexError, setIndexError] = useState<string | null>(null);
  const [indivData, setIndivData] = useState<TestCustomerExplanationResponse | null>(null);
  const [indivLoading, setIndivLoading] = useState(true);
  const [indivError, setIndivError] = useState<string | null>(null);

  const loadGlobal = useCallback(async () => {
    setGlobalLoading(true);
    setGlobalError(null);
    try {
      const res = await fetchGlobalExplainability();
      setGlobalData(res);
    } catch (err) {
      setGlobalError(
        err instanceof Error ? err.message : "Failed to load global SHAP explainability."
      );
    } finally {
      setGlobalLoading(false);
    }
  }, []);

  const loadIndividual = useCallback(async (idx: number) => {
    setIndivLoading(true);
    setIndivError(null);
    try {
      const res = await fetchTestCustomerExplanation(idx);
      setIndivData(res);
    } catch (err) {
      setIndivError(
        err instanceof Error ? err.message : "Failed to load test-customer SHAP explanation."
      );
    } finally {
      setIndivLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadGlobal();
    void loadIndividual(0);
  }, [loadGlobal, loadIndividual]);

  const maxIndex = globalData ? Math.max(0, globalData.test_set_size - 1) : 1408;

  const handleInspectCustomer = (nextRaw: string) => {
    setCustomerIndexInput(nextRaw);
    const parsed = Number(nextRaw);
    if (!Number.isInteger(parsed) || parsed < 0 || parsed > maxIndex) {
      setIndexError(`Enter an integer index between 0 and ${maxIndex}.`);
      return;
    }
    setIndexError(null);
    void loadIndividual(parsed);
  };

  return (
    <PageContainer>
      <PageHeader
        title="Model Explainability (SHAP)"
        description="Global feature importance across the training sample and individual SHAP probability-scale explanations for held-out test customers."
        badge="SHAP Attribution"
      />

      <div className="mb-6 rounded-xl border border-slate-200 bg-slate-50 px-5 py-3.5 text-xs text-slate-700">
        <strong className="text-slate-900">Global vs. Individual Explanations:</strong>{" "}
        Global SHAP measures average feature impact magnitude across a sample of customers,
        whereas individual SHAP values show how each feature pushes one specific customer&apos;s
        model score up or down from the base value. SHAP explains model outputs and does not
        prove causal behavior.
      </div>

      {/* Section 1: Global Explainability */}
      <section className="mb-8 space-y-6">
        <h2 className="text-base font-semibold text-slate-900">
          1. Global Model Explanation
        </h2>

        {globalLoading && <LoadingState message="Loading global SHAP feature importance..." />}

        {!globalLoading && globalError && (
          <ErrorState
            title="Unable to load global explainability"
            message={globalError}
            onRetry={() => void loadGlobal()}
          />
        )}

        {!globalLoading && !globalError && globalData && (
          <div className="space-y-6">
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
              <MetricCard
                label="Authoritative Model"
                value={globalData.model_name}
                sublabel={`Output scale: ${globalData.output_scale}`}
              />
              <MetricCard
                label="Decision Threshold"
                value={globalData.threshold_used.toFixed(2)}
                sublabel="Churn classification cutoff"
              />
              <MetricCard
                label="SHAP Base Value"
                value={`${(globalData.base_value * 100).toFixed(2)}%`}
                sublabel={`Computed on ${globalData.sample_size} sample rows`}
              />
              <MetricCard
                label="Held-Out Test Set"
                value={globalData.test_set_size.toLocaleString()}
                sublabel={`Valid indices: 0–${globalData.test_set_size - 1}`}
              />
            </div>

            <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
              <ChartCard
                title="Top 15 Global SHAP Features"
                subtitle={`Mean |SHAP| on ${globalData.sample_size}-row sample (random_state=${globalData.random_state})`}
              >
                <div className="h-96 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={globalData.top_features}
                      layout="vertical"
                      margin={{ top: 5, right: 20, left: 20, bottom: 5 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" horizontal={false} />
                      <XAxis type="number" tick={{ fontSize: 11, fill: "#475569" }} />
                      <YAxis
                        type="category"
                        dataKey="feature_label"
                        width={170}
                        tick={{ fontSize: 11, fill: "#334155" }}
                      />
                      <Tooltip
                        formatter={(val) => [Number(val ?? 0).toFixed(4), "Mean |SHAP|"]}
                      />
                      <Bar dataKey="mean_abs_shap" fill="#2563eb" radius={[0, 4, 4, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </ChartCard>

              <ChartCard
                title="Global Feature Importance Table"
                subtitle="Top 15 ranked features with observed direction summary"
              >
                <div className="max-h-96 overflow-y-auto">
                  <table className="min-w-full divide-y divide-slate-200 text-xs">
                    <thead>
                      <tr className="text-left font-semibold uppercase tracking-wider text-slate-500">
                        <th className="py-2 pr-3">#</th>
                        <th className="py-2 pr-3">Feature</th>
                        <th className="py-2 pr-3 text-right">Mean |SHAP|</th>
                        <th className="py-2">Direction</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {globalData.top_features.map((feat) => (
                        <tr key={feat.rank} className="hover:bg-slate-50">
                          <td className="py-2 pr-3 font-medium text-slate-500">{feat.rank}</td>
                          <td className="py-2 pr-3 font-medium text-slate-800">
                            {feat.feature_label}
                          </td>
                          <td className="py-2 pr-3 text-right font-mono text-slate-700">
                            {feat.mean_abs_shap.toFixed(4)}
                          </td>
                          <td className="py-2 text-slate-600">{feat.direction_summary}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </ChartCard>
            </div>

            <p className="text-xs text-slate-500">{globalData.disclaimer}</p>
          </div>
        )}
      </section>

      {/* Section 2: Individual Test-Customer Explanation */}
      <section className="space-y-6 border-t border-slate-200 pt-8">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              2. Individual Held-Out Test Customer Explanation
            </h2>
            <p className="mt-1 text-xs text-slate-600">
              Inspect any held-out test customer by index (0–{maxIndex}).
            </p>
          </div>

          <div className="flex items-center gap-2">
            <label
              htmlFor="test-customer-index"
              className="text-xs font-medium text-slate-700"
            >
              Test Index:
            </label>
            <input
              id="test-customer-index"
              type="number"
              min={0}
              max={maxIndex}
              step={1}
              value={customerIndexInput}
              onChange={(e) => handleInspectCustomer(e.target.value)}
              className="w-28 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-sm font-medium text-slate-900 focus:border-brand-500 focus:outline-none"
            />
            <button
              type="button"
              disabled={indivLoading || Number(customerIndexInput) <= 0}
              onClick={() =>
                handleInspectCustomer(String(Math.max(0, Number(customerIndexInput) - 1)))
              }
              className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40"
            >
              Prev
            </button>
            <button
              type="button"
              disabled={indivLoading || Number(customerIndexInput) >= maxIndex}
              onClick={() =>
                handleInspectCustomer(
                  String(Math.min(maxIndex, Number(customerIndexInput) + 1))
                )
              }
              className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40"
            >
              Next
            </button>
          </div>
        </div>

        {indexError && (
          <p className="text-xs font-medium text-rose-600">{indexError}</p>
        )}

        {indivLoading && (
          <LoadingState message={`Computing SHAP explanation for test customer #${customerIndexInput}...`} />
        )}

        {!indivLoading && indivError && (
          <ErrorState
            title="Unable to explain customer"
            message={indivError}
            onRetry={() => {
              const parsed = Number(customerIndexInput);
              if (Number.isInteger(parsed) && parsed >= 0 && parsed <= maxIndex) {
                void loadIndividual(parsed);
              }
            }}
          />
        )}

        {!indivLoading && !indivError && indivData && (
          <div className="space-y-6">
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
              <MetricCard
                label="Customer ID"
                value={indivData.customer_id}
                sublabel={`Test index #${indivData.customer_index}`}
              />
              <MetricCard
                label="Model Output (Churn = Yes)"
                value={`${indivData.churn_probability_pct.toFixed(1)}%`}
                sublabel={`Base value: ${(indivData.base_value * 100).toFixed(2)}%`}
                accent={indivData.predicted_churn ? "high" : "low"}
              />
              <MetricCard
                label={`Decision @ ${indivData.threshold_used.toFixed(2)}`}
                value={indivData.decision}
                sublabel={
                  indivData.predicted_churn
                    ? "At or above threshold"
                    : "Below decision threshold"
                }
                accent={indivData.predicted_churn ? "high" : "low"}
              />
              <MetricCard
                label="Feature Value Scale"
                value="Transformed"
                sublabel="One-hot / scaled model inputs"
              />
            </div>

            <ChartCard
              title={`Customer ${indivData.customer_id} — SHAP Contribution Breakdown`}
              subtitle={indivData.explanation_summary}
            >
              <ShapContributionChart
                features={indivData.features}
                baseValue={indivData.base_value}
                finalProbability={indivData.churn_probability}
                height={380}
              />
            </ChartCard>

            <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
              <ChartCard
                title="Top Factors Increasing Model Score"
                subtitle="Features pushing predicted probability higher"
              >
                {indivData.top_increasing_factors.length === 0 ? (
                  <p className="text-xs text-slate-500">No positive contributors returned.</p>
                ) : (
                  <ul className="space-y-2 text-xs">
                    {indivData.top_increasing_factors.map((f, idx) => (
                      <li
                        key={idx}
                        className="flex items-center justify-between rounded-lg border border-rose-100 bg-rose-50/60 px-3 py-2"
                      >
                        <span className="font-medium text-slate-800">
                          {f.feature_label}
                        </span>
                        <span className="font-mono font-semibold text-rose-700">
                          +{f.shap_value.toFixed(4)}
                        </span>
                      </li>
                    ))}
                  </ul>
                )}
              </ChartCard>

              <ChartCard
                title="Top Factors Decreasing Model Score"
                subtitle="Features pushing predicted probability lower"
              >
                {indivData.top_decreasing_factors.length === 0 ? (
                  <p className="text-xs text-slate-500">No negative contributors returned.</p>
                ) : (
                  <ul className="space-y-2 text-xs">
                    {indivData.top_decreasing_factors.map((f, idx) => (
                      <li
                        key={idx}
                        className="flex items-center justify-between rounded-lg border border-emerald-100 bg-emerald-50/60 px-3 py-2"
                      >
                        <span className="font-medium text-slate-800">
                          {f.feature_label}
                        </span>
                        <span className="font-mono font-semibold text-emerald-700">
                          {f.shap_value.toFixed(4)}
                        </span>
                      </li>
                    ))}
                  </ul>
                )}
              </ChartCard>
            </div>
          </div>
        )}
      </section>
    </PageContainer>
  );
}
