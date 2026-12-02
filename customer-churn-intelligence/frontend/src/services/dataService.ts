import { apiFetch } from "./api";
import type { DataOverviewResponse } from "@/types/analytics";

export function fetchDataOverview(): Promise<DataOverviewResponse> {
  return apiFetch<DataOverviewResponse>("/api/data/overview");
}
