import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { ShapFeatureContribution } from "../../types/customer";

interface ShapContributionChartProps {
  features: ShapFeatureContribution[];
  baseValue: number;
  finalProbability: number;
  height?: number;
}

export function ShapContributionChart({
  features,
  baseValue,
  finalProbability,
  height = 340,
}: ShapContributionChartProps) {
  const ordered = [...features].sort((a, b) => b.abs_shap - a.abs_shap);

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2 text-xs text-slate-700">
        <span>
          Base value (expected probability):{" "}
          <strong className="font-mono text-slate-900">
            {(baseValue * 100).toFixed(2)}%
          </strong>
        </span>
        <span>
          Final model output:{" "}
          <strong className="font-mono text-slate-900">
            {(finalProbability * 100).toFixed(2)}%
          </strong>
        </span>
        <span className="text-slate-500">
          Showing top {ordered.length} transformed-feature contributions (partial view)
        </span>
      </div>

      <div style={{ height }} className="w-full">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart
            data={ordered}
            layout="vertical"
            margin={{ top: 6, right: 24, left: 20, bottom: 6 }}
          >
            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" horizontal={false} />
            <XAxis
              type="number"
              tick={{ fontSize: 11, fill: "#475569" }}
              tickFormatter={(v) => Number(v).toFixed(2)}
            />
            <YAxis
              type="category"
              dataKey="feature_name"
              width={185}
              tick={{ fontSize: 11, fill: "#334155" }}
            />
            <ReferenceLine x={0} stroke="#64748b" strokeWidth={1.5} />
            <Tooltip
              formatter={(val, _name, item) => {
                const payload = item?.payload as ShapFeatureContribution | undefined;
                const num = Number(val ?? 0);
                const sign = num >= 0 ? "+" : "";
                return [
                  `${sign}${num.toFixed(4)} (transformed value: ${payload?.feature_value ?? "—"})`,
                  "SHAP Contribution",
                ];
              }}
            />
            <Bar dataKey="shap_value" radius={[4, 4, 4, 4]}>
              {ordered.map((entry) => (
                <Cell
                  key={entry.feature_name}
                  fill={
                    entry.shap_value > 0
                      ? "#ef4444"
                      : entry.shap_value < 0
                        ? "#0d9488"
                        : "#94a3b8"
                  }
                />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>

      <div className="flex flex-wrap items-center gap-4 text-xs text-slate-600">
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-sm bg-rose-500" />
          Positive SHAP (+): pushes model score toward churn
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-sm bg-teal-600" />
          Negative SHAP (−): pushes model score away from churn
        </span>
      </div>
    </div>
  );
}
