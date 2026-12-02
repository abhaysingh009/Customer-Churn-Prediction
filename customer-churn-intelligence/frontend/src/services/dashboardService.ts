import { apiFetch } from "./api";
import type { DashboardOverviewResponse } from "@/types/analytics";

export function fetchDashboardOverview(): Promise<DashboardOverviewResponse> {
  return apiFetch<DashboardOverviewResponse>("/api/dashboard/overview");
}
