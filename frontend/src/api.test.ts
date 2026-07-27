import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiClient, ApiError } from "./api";

describe("ApiClient", () => {
  afterEach(() => vi.restoreAllMocks());

  it("returns typed JSON for a successful GET", async () => {
    vi.spyOn(window, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ status: "ready" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );
    const payload = await new ApiClient("/api", 100).get<{ status: string }>("/ready");
    expect(payload.status).toBe("ready");
  });

  it("does not retry an unsafe POST", async () => {
    const fetchMock = vi.spyOn(window, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ detail: "invalid transition", request_id: "request-1" }), {
        status: 409,
        headers: { "Content-Type": "application/json" },
      }),
    );
    await expect(new ApiClient("/api", 100).post("/alerts/a/resolve", {})).rejects.toMatchObject({
      status: 409,
      requestId: "request-1",
    } satisfies Partial<ApiError>);
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("retries one failed safe GET", async () => {
    const fetchMock = vi
      .spyOn(window, "fetch")
      .mockRejectedValueOnce(new TypeError("offline"))
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ status: "ok" }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      );
    await expect(new ApiClient("/api", 100).get("/health")).resolves.toEqual({ status: "ok" });
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });
});
