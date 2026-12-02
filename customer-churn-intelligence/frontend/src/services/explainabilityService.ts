import { apiFetch } from "./api";
import type {
  GlobalExplainabilityResponse,
  TestCustomerExplanationResponse,
} from "../types/customer";

export function fetchGlobalExplainability(): Promise<GlobalExplainabilityResponse> {
  return apiFetch<GlobalExplainabilityResponse>("/api/explainability/global");
}

export function fetchTestCustomerExplanation(
  customerIndex: number
): Promise<TestCustomerExplanationResponse> {
  return apiFetch<TestCustomerExplanationResponse>(
    `/api/explainability/test-customer/${customerIndex}`
  );
}
