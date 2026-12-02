import { Inbox } from "lucide-react";

interface EmptyStateProps {
  title?: string;
  description: string;
}

export function EmptyState({
  title = "No records available",
  description,
}: EmptyStateProps) {
  return (
    <div className="flex flex-col items-center justify-center rounded-lg border border-dashed border-border bg-surface p-10 text-center">
      <Inbox className="mb-3 h-7 w-7 text-muted" />
      <p className="text-sm font-semibold text-ink">{title}</p>
      <p className="mt-1 max-w-md text-xs text-muted">{description}</p>
    </div>
  );
}
