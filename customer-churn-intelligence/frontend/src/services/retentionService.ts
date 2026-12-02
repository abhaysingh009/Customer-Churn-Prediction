import { API_BASE_URL, apiFetch } from "./api";
import type {
  DataScope,
  RetentionCustomersResponse,
  RetentionOverviewResponse,
  RetentionSortColumn,
  RiskLevel,
} from "../types/customer";

export interface RetentionCustomersQuery {
  scope: DataScope;
  priorityTiers?: string[];
  riskLevels?: RiskLevel[];
  primaryActions?: string[];
  sortBy?: RetentionSortColumn;
  ascending?: boolean;
  page?: number;
  pageSize?: number;
}

export function fetchRetentionOverview(
  scope: DataScope
): Promise<RetentionOverviewResponse> {
  return apiFetch<RetentionOverviewResponse>(
    `/api/retention/overview?scope=${scope}`
  );
}

export function fetchRetentionCustomers(
  query: RetentionCustomersQuery
): Promise<RetentionCustomersResponse> {
  const params = new URLSearchParams();
  params.set("scope", query.scope);
  if (query.priorityTiers && query.priorityTiers.length > 0) {
    query.priorityTiers.forEach((tier) => params.append("priority_tiers", tier));
  }
  if (query.riskLevels && query.riskLevels.length > 0) {
    query.riskLevels.forEach((lvl) => params.append("risk_levels", lvl));
  }
  if (query.primaryActions && query.primaryActions.length > 0) {
    query.primaryActions.forEach((act) => params.append("primary_actions", act));
  }
  if (query.sortBy) params.set("sort_by", query.sortBy);
  if (query.ascending !== undefined) params.set("ascending", String(query.ascending));
  if (query.page !== undefined) params.set("page", String(query.page));
  if (query.pageSize !== undefined) params.set("page_size", String(query.pageSize));

  return apiFetch<RetentionCustomersResponse>(
    `/api/retention/customers?${params.toString()}`
  );
}

export function getRetentionExportUrl(paramsObj: {
  scope: DataScope;
  priorityTiers?: string[];
  riskLevels?: RiskLevel[];
  primaryActions?: string[];
}): string {
  const params = new URLSearchParams();
  params.set("scope", paramsObj.scope);
  paramsObj.priorityTiers?.forEach((tier) => params.append("priority_tiers", tier));
  paramsObj.riskLevels?.forEach((lvl) => params.append("risk_levels", lvl));
  paramsObj.primaryActions?.forEach((act) => params.append("primary_actions", act));
  return `${API_BASE_URL}/api/retention/export?${params.toString()}`;
}
