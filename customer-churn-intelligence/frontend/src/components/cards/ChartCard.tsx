import type { ReactNode } from "react";

interface ChartCardProps {
  title: string;
  subtitle?: string;
  children: ReactNode;
  footer?: string;
}

export function ChartCard({ title, subtitle, children, footer }: ChartCardProps) {
  return (
    <section className="rounded-lg border border-border bg-surface p-5 shadow-sm">
      <div className="mb-4">
        <h2 className="text-sm font-semibold text-ink">{title}</h2>
        {subtitle && <p className="mt-0.5 text-xs text-muted">{subtitle}</p>}
      </div>
      <div className="w-full">{children}</div>
      {footer && (
        <p className="mt-3 border-t border-border pt-2.5 text-xs text-muted">
          {footer}
        </p>
      )}
    </section>
  );
}
