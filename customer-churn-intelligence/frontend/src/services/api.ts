const rawBaseUrl = import.meta.env.VITE_API_BASE_URL as string | undefined;

export const API_BASE_URL = (rawBaseUrl && rawBaseUrl.trim()) || "http://127.0.0.1:8000";

export class ApiClientError extends Error {
  readonly status: number | null;

  constructor(message: string, status: number | null = null) {
    super(message);
    this.name = "ApiClientError";
    this.status = status;
  }
}

export async function apiFetch<T>(
  path: string,
  options: RequestInit = {}
): Promise<T> {
  const url = `${API_BASE_URL.replace(/\/+$/, "")}${path}`;
  const headers = new Headers(options.headers);
  if (options.body && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  let response: Response;
  try {
    response = await fetch(url, {
      ...options,
      headers,
    });
  } catch {
    throw new ApiClientError("Unable to reach the backend API server.", null);
  }

  let parsedBody: unknown = null;
  const contentType = response.headers.get("content-type") ?? "";
  if (contentType.includes("application/json")) {
    try {
      parsedBody = await response.json();
    } catch {
      parsedBody = null;
    }
  }

  if (!response.ok) {
    const detail =
      parsedBody &&
      typeof parsedBody === "object" &&
      "detail" in parsedBody &&
      typeof (parsedBody as { detail: unknown }).detail === "string"
        ? (parsedBody as { detail: string }).detail
        : `Request failed with status ${response.status}.`;
    throw new ApiClientError(detail, response.status);
  }

  return parsedBody as T;
}
