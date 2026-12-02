interface PageHeaderProps {
  title: string;
  description: string;
  badge?: string;
}

export function PageHeader({ title, description, badge }: PageHeaderProps) {
  return (
    <div className="mb-6 border-b border-border pb-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h1 className="text-xl font-semibold tracking-tight text-ink">{title}</h1>
        {badge && (
          <span className="rounded-md border border-border bg-surface px-2.5 py-0.5 text-xs font-medium text-muted">
            {badge}
          </span>
        )}
      </div>
      <p className="mt-1 text-sm text-muted">{description}</p>
    </div>
  );
}
