import type { ApiErrorShape } from "./types";

const DEFAULT_BASE = "/api";

export class ApiError extends Error {
  readonly status: number;
  readonly requestId?: string;
  readonly detail: unknown;

  constructor(status: number, payload: ApiErrorShape) {
    super(typeof payload.detail === "string" ? payload.detail : `API request failed (${status})`);
    this.name = "ApiError";
    this.status = status;
    this.requestId = payload.request_id;
    this.detail = payload.detail;
  }
}

export class ApiClient {
  constructor(
    private readonly baseUrl = import.meta.env.VITE_API_BASE_URL || DEFAULT_BASE,
    private readonly timeoutMs = 8000,
  ) {}

  async get<T>(path: string): Promise<T> {
    try {
      return await this.request<T>(path, { method: "GET" });
    } catch (error) {
      if (error instanceof ApiError && error.status < 500) throw error;
      return this.request<T>(path, { method: "GET" });
    }
  }

  post<T>(path: string, body: unknown, headers: Record<string, string> = {}): Promise<T> {
    return this.request<T>(path, {
      method: "POST",
      headers: { "Content-Type": "application/json", ...headers },
      body: JSON.stringify(body),
    });
  }

  private async request<T>(path: string, options: RequestInit): Promise<T> {
    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), this.timeoutMs);
    try {
      const response = await fetch(`${this.baseUrl}${path}`, {
        ...options,
        signal: controller.signal,
        headers: { Accept: "application/json", ...options.headers },
      });
      const payload = (await response.json().catch(() => ({
        detail: response.statusText || "Invalid JSON response",
      }))) as T | ApiErrorShape;
      if (!response.ok) throw new ApiError(response.status, payload as ApiErrorShape);
      return payload as T;
    } catch (error) {
      if (error instanceof DOMException && error.name === "AbortError") {
        throw new Error("The service timed out. Active backend work was not retried.", {
          cause: error,
        });
      }
      throw error;
    } finally {
      window.clearTimeout(timeout);
    }
  }
}

export const api = new ApiClient();
