interface LoadingStateProps {
  message?: string;
}

export function LoadingState({ message = "Loading data..." }: LoadingStateProps) {
  return (
    <div className="flex items-center justify-center rounded-lg border border-border bg-surface p-10 text-sm text-muted">
      <span className="mr-2.5 h-4 w-4 animate-spin rounded-full border-2 border-border border-t-accent" />
      <span>{message}</span>
    </div>
  );
}
