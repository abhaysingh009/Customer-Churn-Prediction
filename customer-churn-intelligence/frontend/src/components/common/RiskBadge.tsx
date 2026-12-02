import type { RiskLevel } from "../../types/customer";

interface RiskBadgeProps {
  level: RiskLevel | string;
}

const BADGE_CLASSES: Record<string, string> = {
  "Low Risk": "bg-emerald-50 text-emerald-700 ring-emerald-200",
  "Medium Risk": "bg-amber-50 text-amber-800 ring-amber-200",
  "High Risk": "bg-rose-50 text-rose-700 ring-rose-200",
};

export function RiskBadge({ level }: RiskBadgeProps) {
  const cls = BADGE_CLASSES[level] ?? "bg-slate-100 text-slate-700 ring-slate-200";
  return (
    <span
      className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-semibold ring-1 ring-inset ${cls}`}
    >
      {level}
    </span>
  );
}
