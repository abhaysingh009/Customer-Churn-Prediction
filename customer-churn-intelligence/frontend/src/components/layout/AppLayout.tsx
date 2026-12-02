import { useState } from "react";
import { Outlet, useLocation } from "react-router-dom";
import { NAV_ITEMS } from "@/app/navigation";
import { Header } from "./Header";
import { Sidebar } from "./Sidebar";
import { useBackendHealth } from "@/hooks/useBackendHealth";

export function AppLayout() {
  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const { status } = useBackendHealth();
  const location = useLocation();

  const currentItem = NAV_ITEMS.find((item) => item.path === location.pathname);
  const pageTitle = currentItem ? currentItem.label : "Page Not Found";

  return (
    <div className="flex min-h-screen w-full bg-bg text-ink">
      <Sidebar
        collapsed={collapsed}
        onToggleCollapse={() => setCollapsed((prev) => !prev)}
        mobileOpen={mobileOpen}
        onCloseMobile={() => setMobileOpen(false)}
      />

      <div className="flex min-w-0 flex-1 flex-col">
        <Header
          pageTitle={pageTitle}
          healthStatus={status}
          onOpenMobileMenu={() => setMobileOpen(true)}
        />

        <main className="flex-1 overflow-x-hidden">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
