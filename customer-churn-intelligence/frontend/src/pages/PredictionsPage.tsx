import { type FormEvent, useState } from "react";
import { RotateCcw, Sparkles } from "lucide-react";
import { ChartCard } from "../components/cards/ChartCard";
import { MetricCard } from "../components/cards/MetricCard";
import { ShapContributionChart } from "../components/charts/ShapContributionChart";
import { ErrorState } from "../components/common/ErrorState";
import { LoadingState } from "../components/common/LoadingState";
import { PageContainer } from "../components/common/PageContainer";
import { PageHeader } from "../components/common/PageHeader";
import { PriorityBadge } from "../components/common/PriorityBadge";
import { RiskBadge } from "../components/common/RiskBadge";
import { predictFullCustomer } from "../services/predictionService";
import type {
  CustomerFullPredictionResponse,
  CustomerPredictionRequest,
} from "../types/customer";

const DEFAULT_FORM: CustomerPredictionRequest = {
  gender: "Female",
  SeniorCitizen: 0,
  Partner: "No",
  Dependents: "No",
  tenure: 6,
  PhoneService: "Yes",
  MultipleLines: "No",
  InternetService: "Fiber optic",
  OnlineSecurity: "No",
  OnlineBackup: "No",
  DeviceProtection: "No",
  TechSupport: "No",
  StreamingTV: "Yes",
  StreamingMovies: "Yes",
  Contract: "Month-to-month",
  PaperlessBilling: "Yes",
  PaymentMethod: "Electronic check",
  MonthlyCharges: 85,
  TotalCharges: 510,
};

interface ValidationErrors {
  tenure?: string;
  MonthlyCharges?: string;
  TotalCharges?: string;
}

function validateForm(values: CustomerPredictionRequest): ValidationErrors {
  const errors: ValidationErrors = {};
  if (!Number.isFinite(values.tenure) || values.tenure < 0 || values.tenure > 100) {
    errors.tenure = "Tenure must be between 0 and 100 months.";
  }
  if (
    !Number.isFinite(values.MonthlyCharges) ||
    values.MonthlyCharges < 0 ||
    values.MonthlyCharges > 250
  ) {
    errors.MonthlyCharges = "Monthly charges must be between $0 and $250.";
  }
  if (
    !Number.isFinite(values.TotalCharges) ||
    values.TotalCharges < 0 ||
    values.TotalCharges > 15000
  ) {
    errors.TotalCharges = "Total charges must be between $0 and $15,000.";
  }
  return errors;
}

const RISK_ACCENT: Record<string, "low" | "medium" | "high"> = {
  "Low Risk": "low",
  "Medium Risk": "medium",
  "High Risk": "high",
};

export function PredictionsPage() {
  const [form, setForm] = useState<CustomerPredictionRequest>(DEFAULT_FORM);
  const [validationErrors, setValidationErrors] = useState<ValidationErrors>({});
  const [result, setResult] = useState<CustomerFullPredictionResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const updateField = <K extends keyof CustomerPredictionRequest>(
    key: K,
    value: CustomerPredictionRequest[K]
  ) => {
    setForm((prev) => ({ ...prev, [key]: value }));
    if (key in validationErrors) {
      setValidationErrors((prev) => ({ ...prev, [key]: undefined }));
    }
  };

  const handleReset = () => {
    setForm(DEFAULT_FORM);
    setValidationErrors({});
    setError(null);
    setResult(null);
  };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    const errs = validateForm(form);
    if (Object.keys(errs).length > 0) {
      setValidationErrors(errs);
      return;
    }

    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const res = await predictFullCustomer(form);
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Prediction request failed.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <PageContainer>
      <PageHeader
        title="Customer Predictions"
        description="Score an individual customer profile with the authoritative model, inspect SHAP feature contributions, and view recommended retention plays."
        badge="Single-Customer Scoring"
      />

      <form
        onSubmit={(e) => void handleSubmit(e)}
        className="mb-6 space-y-6 rounded-xl border border-slate-200 bg-white p-6 shadow-sm"
      >
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <fieldset className="space-y-4">
            <legend className="text-xs font-semibold uppercase tracking-wider text-slate-500">
              Customer Demographics
            </legend>
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <label className="block text-xs font-medium text-slate-700">
                Gender
                <select
                  value={form.gender}
                  onChange={(e) =>
                    updateField("gender", e.target.value as CustomerPredictionRequest["gender"])
                  }
                  className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-brand-500 focus:outline-none"
                >
                  <option value="Female">Female</option>
                  <option value="Male">Male</option>
                </select>
              </label>

              <label className="block text-xs font-medium text-slate-700">
                Senior Citizen
                <select
                  value={form.SeniorCitizen}
                  onChange={(e) =>
                    updateField("SeniorCitizen", Number(e.target.value) as 0 | 1)
                  }
                  className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-brand-500 focus:outline-none"
                >
                  <option value={0}>No (0)</option>
                  <option value={1}>Yes (1)</option>
                </select>
              </label>

              <label className="block text-xs font-medium text-slate-700">
                Partner
                <select
                  value={form.Partner}
                  onChange={(e) =>
                    updateField("Partner", e.target.value as "Yes" | "No")
                  }
                  className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-brand-500 focus:outline-none"
                >
                  <option value="No">No</option>
                  <option value="Yes">Yes</option>
                </select>
              </label>

              <label className="block text-xs font-medium text-slate-700">
                Dependents
                <select
                  value={form.Dependents}
                  onChange={(e) =>
                    updateField("Dependents", e.target.value as "Yes" | "No")
                  }
                  className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-brand-500 focus:outline-none"
                >
                  <option value="No">No</option>
                  <option value="Yes">Yes</option>
                </select>
              </label>
            </div>
          </fieldset>

          <fieldset className="space-y-4">
            <legend className="text-xs font-semibold uppercase tracking-wider text-slate-500">
              Account &amp; Billing
            </legend>
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <label className="block text-xs font-medium text-slate-700">
                Tenure (Months, 0–100)
                <input
                  type="number"
                  min={0}
                  max={100}
                  step={1}
                  value={form.tenure}
                  onChange={(e) => updateField("tenure", Number(e.target.value))}
                  className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 focus:border-brand-500 focus:outline-none"
                />
                {validationErrors.tenure && (
                  <span className="mt-1 block text-xs text-rose-600">
                    {validationErrors.tenure}
                  </span>
                )}
              </label>

              <label className="block text-xs font-medium text-slate-700">
                Contract
                <select
                  value={form.Contract}
                  onChange={(e) =>
                    updateField(
                      "Contract",
                      e.target.value as CustomerPredictionRequest["Contract"]
                    )
                  }
                  className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-brand-500 focus:outline-none"
                >
                  <option value="Month-to-month">Month-to-month</option>
                  <option value="One year">One year</option>
                  <option value="Two year">Two year</option>
                </select>
              </label>

              <label className="block text-xs font-medium text-slate-700">
                Monthly Charges ($, 0–250)
                <input
                  type="number"
                  min={0}
                  max={250}
                  step="0.5"
                  value={form.MonthlyCharges}
                  onChange={(e) => updateField("MonthlyCharges", Number(e.target.value))}
                  className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 focus:border-brand-500 focus:outline-none"
                />
                {validationErrors.MonthlyCharges && (
                  <span className="mt-1 block text-xs text-rose-600">
                    {validationErrors.MonthlyCharges}
                  </span>
                )}
              </label>

              <label className="block text-xs font-medium text-slate-700">
                Total Charges ($, 0–15,000)
                <input
                  type="number"
                  min={0}
                  max={15000}
                  step="1"
                  value={form.TotalCharges}
                  onChange={(e) => updateField("TotalCharges", Number(e.target.value))}
                  className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 focus:border-brand-500 focus:outline-none"
                />
                {validationErrors.TotalCharges && (
                  <span className="mt-1 block text-xs text-rose-600">
                    {validationErrors.TotalCharges}
                  </span>
                )}
              </label>

              <label className="block text-xs font-medium text-slate-700">
                Paperless Billing
                <select
                  value={form.PaperlessBilling}
                  onChange={(e) =>
                    updateField("PaperlessBilling", e.target.value as "Yes" | "No")
                  }
                  className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-brand-500 focus:outline-none"
                >
                  <option value="Yes">Yes</option>
                  <option value="No">No</option>
                </select>
              </label>

              <label className="block text-xs font-medium text-slate-700">
                Payment Method
                <select
                  value={form.PaymentMethod}
                  onChange={(e) =>
                    updateField(
                      "PaymentMethod",
                      e.target.value as CustomerPredictionRequest["PaymentMethod"]
                    )
                  }
                  className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-brand-500 focus:outline-none"
                >
                  <option value="Electronic check">Electronic check</option>
                  <option value="Mailed check">Mailed check</option>
                  <option value="Bank transfer (automatic)">
                    Bank transfer (automatic)
                  </option>
                  <option value="Credit card (automatic)">Credit card (automatic)</option>
                </select>
              </label>
            </div>
          </fieldset>
        </div>

        <fieldset className="space-y-4 border-t border-slate-100 pt-5">
          <legend className="text-xs font-semibold uppercase tracking-wider text-slate-500">
            Subscribed Services
          </legend>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-3 lg:grid-cols-5">
            <label className="block text-xs font-medium text-slate-700">
              Phone Service
              <select
                value={form.PhoneService}
                onChange={(e) =>
                  updateField("PhoneService", e.target.value as "Yes" | "No")
                }
                className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-brand-500 focus:outline-none"
              >
                <option value="Yes">Yes</option>
                <option value="No">No</option>
              </select>
            </label>

            <label className="block text-xs font-medium text-slate-700">
              Multiple Lines
              <select
                value={form.MultipleLines}
                onChange={(e) =>
                  updateField(
                    "MultipleLines",
                    e.target.value as CustomerPredictionRequest["MultipleLines"]
                  )
                }
                className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-brand-500 focus:outline-none"
              >
                <option value="No">No</option>
                <option value="Yes">Yes</option>
                <option value="No phone service">No phone service</option>
              </select>
            </label>

            <label className="block text-xs font-medium text-slate-700">
              Internet Service
              <select
                value={form.InternetService}
                onChange={(e) =>
                  updateField(
                    "InternetService",
                    e.target.value as CustomerPredictionRequest["InternetService"]
                  )
                }
                className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-brand-500 focus:outline-none"
              >
                <option value="Fiber optic">Fiber optic</option>
                <option value="DSL">DSL</option>
                <option value="No">No</option>
              </select>
            </label>

            {(
              [
                ["OnlineSecurity", "Online Security"],
                ["OnlineBackup", "Online Backup"],
                ["DeviceProtection", "Device Protection"],
                ["TechSupport", "Tech Support"],
                ["StreamingTV", "Streaming TV"],
                ["StreamingMovies", "Streaming Movies"],
              ] as const
            ).map(([field, label]) => (
              <label key={field} className="block text-xs font-medium text-slate-700">
                {label}
                <select
                  value={form[field]}
                  onChange={(e) =>
                    updateField(
                      field,
                      e.target.value as CustomerPredictionRequest["OnlineSecurity"]
                    )
                  }
                  className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-brand-500 focus:outline-none"
                >
                  <option value="No">No</option>
                  <option value="Yes">Yes</option>
                  <option value="No internet service">No internet service</option>
                </select>
              </label>
            ))}
          </div>
        </fieldset>

        <div className="flex flex-wrap items-center justify-end gap-3 border-t border-slate-100 pt-4">
          <button
            type="button"
            onClick={handleReset}
            disabled={loading}
            className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
          >
            <RotateCcw className="h-4 w-4" />
            Reset Defaults
          </button>
          <button
            type="submit"
            disabled={loading}
            className="inline-flex items-center gap-2 rounded-lg bg-brand-600 px-5 py-2 text-sm font-semibold text-white shadow-sm hover:bg-brand-700 disabled:opacity-50"
          >
            <Sparkles className="h-4 w-4" />
            {loading ? "Predicting..." : "Predict Churn"}
          </button>
        </div>
      </form>

      {loading && (
        <LoadingState message="Running churn prediction, SHAP attribution, and retention plays..." />
      )}

      {!loading && error && (
        <ErrorState
          title="Prediction failed"
          message={error}
          onRetry={() => void handleSubmit({ preventDefault: () => {} } as FormEvent)}
        />
      )}

      {!loading && !error && result && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <MetricCard
              label="Model Churn Score"
              value={`${result.churn_probability_pct.toFixed(1)}%`}
              sublabel={`Raw score: ${result.churn_probability.toFixed(4)} (uncalibrated)`}
              accent={RISK_ACCENT[result.risk_tier] ?? "default"}
            />
            <MetricCard
              label={`Decision @ t=${result.threshold_used.toFixed(2)}`}
              value={result.decision}
              sublabel={result.predicted_churn ? "Above decision threshold" : "Below decision threshold"}
              accent={result.predicted_churn ? "high" : "low"}
            />
            <div className="rounded-lg border border-border bg-surface p-4 shadow-sm">
              <p className="text-xs font-medium uppercase tracking-wide text-muted">
                Risk &amp; Priority Tier
              </p>
              <div className="mt-2 flex flex-wrap items-center gap-2">
                <RiskBadge level={result.risk_tier} />
                <PriorityBadge tier={result.priority_tier} />
              </div>
              <p className="mt-2 text-xs text-muted">
                Primary play: {result.primary_action}
              </p>
            </div>
            <MetricCard
              label="Monthly Billing Exposure"
              value={`\$${result.monthly_revenue_at_risk.toFixed(2)}/mo`}
              sublabel="Current monthly billing, not guaranteed loss"
            />
          </div>

          <div className="rounded-xl border border-slate-200 bg-slate-50 px-5 py-4 text-xs text-slate-700">
            <p className="font-semibold text-slate-900">Interpretation &amp; Calibration Note</p>
            <p className="mt-1 leading-relaxed">{result.interpretation}</p>
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
            <div className="lg:col-span-2">
              <ChartCard
                title="SHAP Feature Contributions (Probability Scale)"
                subtitle={result.explanation_summary}
              >
                <ShapContributionChart
                  features={result.features}
                  baseValue={result.base_value}
                  finalProbability={result.churn_probability}
                />
              </ChartCard>
            </div>

            <ChartCard
              title="Recommended Retention Plays"
              subtitle="Heuristic actions mapped to risk tier and customer drivers (not guaranteed outcomes)"
            >
              <div className="space-y-3">
                <div className="rounded-lg border border-brand-200 bg-brand-50/70 p-3">
                  <p className="text-xs font-semibold uppercase tracking-wider text-brand-700">
                    Primary Action
                  </p>
                  <p className="mt-1 text-sm font-semibold text-slate-900">
                    {result.primary_action}
                  </p>
                </div>
                <ul className="space-y-2 text-sm text-slate-700">
                  {result.recommended_actions.map((action, idx) => (
                    <li
                      key={idx}
                      className="flex items-start gap-2 rounded-lg border border-slate-100 bg-slate-50/70 px-3 py-2 text-xs"
                    >
                      <span className="mt-0.5 inline-flex h-4 w-4 shrink-0 items-center justify-center rounded-full bg-slate-200 text-[10px] font-bold text-slate-700">
                        {idx + 1}
                      </span>
                      <span>{action}</span>
                    </li>
                  ))}
                </ul>
              </div>
            </ChartCard>
          </div>
        </div>
      )}
    </PageContainer>
  );
}
