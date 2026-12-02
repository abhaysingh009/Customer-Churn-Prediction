interface PriorityBadgeProps {
  tier: string;
}

function getTierStyle(tier: string): string {
  const lower = tier.toLowerCase();
  if (lower.includes("p1") || lower.includes("immediate") || lower.includes("critical")) {
    return "bg-rose-50 text-rose-700 ring-rose-200";
  }
  if (lower.includes("p2") || lower.includes("high")) {
    return "bg-orange-50 text-orange-800 ring-orange-200";
  }
  if (lower.includes("p3") || lower.includes("medium") || lower.includes("watch")) {
    return "bg-amber-50 text-amber-800 ring-amber-200";
  }
  return "bg-emerald-50 text-emerald-700 ring-emerald-200";
}

export function PriorityBadge({ tier }: PriorityBadgeProps) {
  return (
    <span
      className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-semibold ring-1 ring-inset ${getTierStyle(tier)}`}
    >
      {tier}
    </span>
  );
}
