import { AlertTriangle } from "lucide-react";

interface ErrorStateProps {
  title?: string;
  message: string;
  onRetry?: () => void;
}

export function ErrorState({
  title = "Unable to load content",
  message,
  onRetry,
}: ErrorStateProps) {
  return (
    <div className="rounded-lg border border-red-200 bg-red-50/70 p-6 text-sm text-red-900">
      <div className="flex items-start gap-3">
        <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-danger" />
        <div className="space-y-2">
          <p className="font-semibold">{title}</p>
          <p className="text-red-800">{message}</p>
          {onRetry && (
            <button
              type="button"
              onClick={onRetry}
              className="rounded-md border border-red-300 bg-surface px-3 py-1.5 text-xs font-medium text-red-900 hover:bg-red-100"
            >
              Retry
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
