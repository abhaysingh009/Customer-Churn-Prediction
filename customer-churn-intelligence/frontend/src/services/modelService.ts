import { apiFetch } from "./api";
import type { ModelComparisonResponse, ModelPhase } from "@/types/analytics";

export function fetchModelComparison(
  phase: ModelPhase
): Promise<ModelComparisonResponse> {
  return apiFetch<ModelComparisonResponse>(
    `/api/models/comparison?phase=${encodeURIComponent(phase)}`
  );
}
