interface MetricCardProps {
  label: string;
  value: string | number;
  sublabel?: string;
  accent?: "default" | "low" | "medium" | "high";
}

const ACCENT_BORDER: Record<NonNullable<MetricCardProps["accent"]>, string> = {
  default: "border-border",
  low: "border-l-4 border-l-risk-low border-border",
  medium: "border-l-4 border-l-risk-medium border-border",
  high: "border-l-4 border-l-risk-high border-border",
};

export function MetricCard({
  label,
  value,
  sublabel,
  accent = "default",
}: MetricCardProps) {
  return (
    <div
      className={`rounded-lg border bg-surface p-4 shadow-sm ${ACCENT_BORDER[accent]}`}
    >
      <p className="text-xs font-medium uppercase tracking-wide text-muted">
        {label}
      </p>
      <p className="mt-1.5 text-2xl font-semibold tracking-tight text-ink">
        {value}
      </p>
      {sublabel && <p className="mt-1 text-xs text-muted">{sublabel}</p>}
    </div>
  );
}
