import { apiFetch } from "./api";
import type { ChurnInsightsResponse } from "@/types/analytics";

export function fetchChurnInsights(): Promise<ChurnInsightsResponse> {
  return apiFetch<ChurnInsightsResponse>("/api/insights");
}
