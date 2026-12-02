import { apiFetch } from "./api";
import type {
  CustomerFullPredictionResponse,
  CustomerPredictionRequest,
} from "../types/customer";

export function predictFullCustomer(
  payload: CustomerPredictionRequest
): Promise<CustomerFullPredictionResponse> {
  return apiFetch<CustomerFullPredictionResponse>("/api/predict/full", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}
