import { API_BASE_URL, apiFetch } from "./api";
import type {
  DataScope,
  RiskCustomersResponse,
  RiskLevel,
  RiskOverviewResponse,
  RiskSortColumn,
} from "../types/customer";

export interface RiskCustomersQuery {
  scope: DataScope;
  riskLevels?: RiskLevel[];
  sortBy?: RiskSortColumn;
  ascending?: boolean;
  page?: number;
  pageSize?: number;
}

export function fetchRiskOverview(scope: DataScope): Promise<RiskOverviewResponse> {
  return apiFetch<RiskOverviewResponse>(`/api/risk/overview?scope=${scope}`);
}

export function fetchRiskCustomers(
  query: RiskCustomersQuery
): Promise<RiskCustomersResponse> {
  const params = new URLSearchParams();
  params.set("scope", query.scope);
  if (query.riskLevels && query.riskLevels.length > 0) {
    query.riskLevels.forEach((lvl) => params.append("risk_levels", lvl));
  }
  if (query.sortBy) params.set("sort_by", query.sortBy);
  if (query.ascending !== undefined) params.set("ascending", String(query.ascending));
  if (query.page !== undefined) params.set("page", String(query.page));
  if (query.pageSize !== undefined) params.set("page_size", String(query.pageSize));

  return apiFetch<RiskCustomersResponse>(`/api/risk/customers?${params.toString()}`);
}

export function getRiskExportUrl(scope: DataScope): string {
  return `${API_BASE_URL}/api/risk/export?scope=${scope}`;
}
