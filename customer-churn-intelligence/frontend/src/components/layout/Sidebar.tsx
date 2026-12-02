import {
  Activity,
  BarChart3,
  ChevronLeft,
  ChevronRight,
  Database,
  GitCompare,
  LayoutDashboard,
  Lightbulb,
  ShieldAlert,
  Sparkles,
  Target,
  UserCheck,
  X,
} from "lucide-react";
import { NavLink } from "react-router-dom";
import { NAV_GROUPS, NAV_ITEMS, type NavItem } from "@/app/navigation";

interface SidebarProps {
  collapsed: boolean;
  onToggleCollapse: () => void;
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

const ICON_MAP: Record<NavItem["iconName"], typeof LayoutDashboard> = {
  LayoutDashboard,
  Database,
  BarChart3,
  GitCompare,
  Lightbulb,
  Sparkles,
  UserCheck,
  ShieldAlert,
  Target,
};

export function Sidebar({
  collapsed,
  onToggleCollapse,
  mobileOpen,
  onCloseMobile,
}: SidebarProps) {
  const navContent = (isMobile: boolean) => (
    <div className="flex h-full flex-col bg-surface text-ink">
      {/* Branding */}
      <div className="flex h-16 items-center justify-between border-b border-border px-4">
        <div className="flex items-center gap-2.5 overflow-hidden">
          <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-md bg-accent text-white">
            <Activity className="h-4 w-4" />
          </div>
          {(!collapsed || isMobile) && (
            <div className="min-w-0">
              <p className="truncate text-sm font-semibold text-ink">
                Churn Intelligence
              </p>
              <p className="truncate text-[11px] text-muted">
                Customer Retention Analytics
              </p>
            </div>
          )}
        </div>

        {isMobile ? (
          <button
            type="button"
            onClick={onCloseMobile}
            aria-label="Close navigation menu"
            className="rounded-md p-1.5 text-muted hover:bg-slate-100 hover:text-ink"
          >
            <X className="h-4 w-4" />
          </button>
        ) : (
          <button
            type="button"
            onClick={onToggleCollapse}
            aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
            className="hidden rounded-md p-1.5 text-muted hover:bg-slate-100 hover:text-ink lg:inline-flex"
          >
            {collapsed ? (
              <ChevronRight className="h-4 w-4" />
            ) : (
              <ChevronLeft className="h-4 w-4" />
            )}
          </button>
        )}
      </div>

      {/* Navigation Groups */}
      <nav className="flex-1 space-y-5 overflow-y-auto px-3 py-4" aria-label="Primary">
        {NAV_GROUPS.map((group) => {
          const items = NAV_ITEMS.filter((item) => item.group === group);
          return (
            <div key={group}>
              {(!collapsed || isMobile) && (
                <p className="mb-1.5 px-2.5 text-[11px] font-semibold uppercase tracking-wider text-muted">
                  {group}
                </p>
              )}
              <ul className="space-y-1">
                {items.map((item) => {
                  const Icon = ICON_MAP[item.iconName];
                  return (
                    <li key={item.path}>
                      <NavLink
                        to={item.path}
                        end={item.path === "/"}
                        onClick={isMobile ? onCloseMobile : undefined}
                        title={collapsed && !isMobile ? item.label : undefined}
                        className={({ isActive }) =>
                          `flex items-center gap-3 rounded-md px-2.5 py-2 text-sm font-medium transition-colors ${
                            isActive
                              ? "bg-blue-50 text-accent"
                              : "text-slate-700 hover:bg-slate-100 hover:text-ink"
                          } ${collapsed && !isMobile ? "justify-center" : ""}`
                        }
                      >
                        <Icon className="h-4 w-4 shrink-0" />
                        {(!collapsed || isMobile) && (
                          <span className="truncate">{item.label}</span>
                        )}
                      </NavLink>
                    </li>
                  );
                })}
              </ul>
            </div>
          );
        })}
      </nav>
    </div>
  );

  return (
    <>
      {/* Desktop persistent sidebar */}
      <aside
        className={`hidden shrink-0 border-r border-border bg-surface transition-all duration-200 lg:block ${
          collapsed ? "w-16" : "w-64"
        }`}
      >
        {navContent(false)}
      </aside>

      {/* Mobile slide-over drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-40 flex lg:hidden">
          <div
            className="fixed inset-0 bg-slate-900/40"
            onClick={onCloseMobile}
            aria-hidden="true"
          />
          <aside className="relative z-50 w-72 max-w-[85vw] border-r border-border bg-surface shadow-lg">
            {navContent(true)}
          </aside>
        </div>
      )}
    </>
  );
}
