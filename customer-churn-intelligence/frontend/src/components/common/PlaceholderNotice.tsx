import { Layers } from "lucide-react";

interface PlaceholderNoticeProps {
  moduleName: string;
  description: string;
  endpointHint: string;
}

export function PlaceholderNotice({
  moduleName,
  description,
  endpointHint,
}: PlaceholderNoticeProps) {
  return (
    <div className="rounded-lg border border-border bg-surface p-6 shadow-sm">
      <div className="flex items-start gap-3.5">
        <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-md border border-border bg-bg text-accent">
          <Layers className="h-4 w-4" />
        </div>
        <div className="space-y-1.5">
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="text-sm font-semibold text-ink">{moduleName}</h2>
            <span className="rounded bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-muted">
              Shell Ready · Data Integration Pending
            </span>
          </div>
          <p className="text-sm text-muted">{description}</p>
          <p className="pt-1 text-xs text-muted">
            Planned backend source:{" "}
            <code className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[11px] text-ink">
              {endpointHint}
            </code>
          </p>
        </div>
      </div>
    </div>
  );
}
