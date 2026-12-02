import type { BackendConnectionStatus } from "@/types/api";

interface StatusIndicatorProps {
  status: BackendConnectionStatus;
  labelPrefix?: string;
}

const STATUS_STYLES: Record<
  BackendConnectionStatus,
  { dot: string; badge: string; text: string }
> = {
  Connected: {
    dot: "bg-success",
    badge: "border-emerald-200 bg-emerald-50 text-emerald-800",
    text: "Connected",
  },
  Disconnected: {
    dot: "bg-danger",
    badge: "border-red-200 bg-red-50 text-red-800",
    text: "Disconnected",
  },
  Checking: {
    dot: "bg-warning animate-pulse",
    badge: "border-amber-200 bg-amber-50 text-amber-800",
    text: "Checking",
  },
};

export function StatusIndicator({
  status,
  labelPrefix = "API",
}: StatusIndicatorProps) {
  const style = STATUS_STYLES[status];
  return (
    <div
      className={`inline-flex items-center gap-2 rounded-full border px-3 py-1 text-xs font-medium ${style.badge}`}
      role="status"
      aria-live="polite"
    >
      <span className={`h-2 w-2 rounded-full ${style.dot}`} />
      <span>
        {labelPrefix}: {style.text}
      </span>
    </div>
  );
}
