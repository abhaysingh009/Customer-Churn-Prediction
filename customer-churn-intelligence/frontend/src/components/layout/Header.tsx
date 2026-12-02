import { Menu } from "lucide-react";
import { StatusIndicator } from "@/components/common/StatusIndicator";
import type { BackendConnectionStatus } from "@/types/api";

interface HeaderProps {
  pageTitle: string;
  healthStatus: BackendConnectionStatus;
  onOpenMobileMenu: () => void;
}

export function Header({
  pageTitle,
  healthStatus,
  onOpenMobileMenu,
}: HeaderProps) {
  return (
    <header className="sticky top-0 z-30 flex h-16 shrink-0 items-center justify-between gap-4 border-b border-border bg-surface px-4 sm:px-6">
      <div className="flex min-w-0 items-center gap-3">
        <button
          type="button"
          onClick={onOpenMobileMenu}
          aria-label="Open navigation menu"
          className="rounded-md border border-border p-2 text-muted hover:bg-slate-100 hover:text-ink lg:hidden"
        >
          <Menu className="h-4 w-4" />
        </button>

        <div className="flex min-w-0 items-center gap-2 text-sm">
          <span className="hidden text-muted sm:inline">Churn Intelligence</span>
          <span className="hidden text-muted sm:inline">/</span>
          <span className="truncate font-semibold text-ink">{pageTitle}</span>
        </div>
      </div>

      <div className="shrink-0">
        <StatusIndicator status={healthStatus} />
      </div>
    </header>
  );
}
