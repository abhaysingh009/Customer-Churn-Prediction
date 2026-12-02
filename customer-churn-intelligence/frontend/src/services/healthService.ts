import { apiFetch } from "./api";
import type { HealthResponse } from "@/types/api";

export async function fetchBackendHealth(): Promise<HealthResponse> {
  return apiFetch<HealthResponse>("/api/health", { method: "GET" });
}
