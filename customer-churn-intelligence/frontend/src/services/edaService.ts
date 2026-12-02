import { apiFetch } from "./api";
import type {
  EdaCategoryResponse,
  EdaNumericResponse,
  EdaOverviewResponse,
  EdaSegmentsResponse,
} from "@/types/analytics";

export function fetchEdaOverview(): Promise<EdaOverviewResponse> {
  return apiFetch<EdaOverviewResponse>("/api/eda/overview");
}

export function fetchEdaCategory(column: string): Promise<EdaCategoryResponse> {
  return apiFetch<EdaCategoryResponse>(
    `/api/eda/category?column=${encodeURIComponent(column)}`
  );
}

export function fetchEdaNumeric(
  column: string,
  bins = 15
): Promise<EdaNumericResponse> {
  return apiFetch<EdaNumericResponse>(
    `/api/eda/numeric?column=${encodeURIComponent(column)}&bins=${bins}`
  );
}

export function fetchEdaSegments(): Promise<EdaSegmentsResponse> {
  return apiFetch<EdaSegmentsResponse>("/api/eda/segments");
}
