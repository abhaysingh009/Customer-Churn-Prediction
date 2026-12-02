export type BackendConnectionStatus = "Connected" | "Disconnected" | "Checking";

export interface HealthResponse {
  status: string;
  service: string;
}

export interface ApiErrorPayload {
  detail?: string;
}
