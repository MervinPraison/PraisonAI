// https://pixelrouter.ai/docs — text prompts only. Never retry a generation POST.
import { setTimeout as delay } from "node:timers/promises";
import { randomUUID } from "node:crypto";

// Older Node 18 versions do not have AbortSignal.any. Keep the deadline
// active while reading the response body and release the listener on exit.
async function withDeadline<T>(
  signal: AbortSignal | undefined,
  ms: number,
  run: (requestSignal: AbortSignal) => Promise<T>,
): Promise<T> {
  const controller = new AbortController();
  const abort = () => controller.abort();
  if (signal?.aborted) abort();
  else signal?.addEventListener("abort", abort, { once: true });
  const timer = setTimeout(abort, ms);
  try {
    return await run(controller.signal);
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener("abort", abort);
  }
}

type Kind = "image";
type Input = {
  type: Kind;
  model: string;
  prompt: string;
  aspect_ratio: string;
  duration?: number;
  resolution?: string;
};
type Row = Record<string, unknown>;
type Ticket = {
  requestId: string;
  id: string;
  type: Kind;
  model: string;
  limit: number;
  initial?: Row;
  retryAfterMs?: number;
};

function amount(value: unknown): number {
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0)
    throw new Error("Invalid Pixel Router price or spending cap");
  return value;
}

export function pixelRouter(
  key = process.env.PIXELROUTER_API_KEY?.trim() ?? "",
  signal?: AbortSignal,
) {
  if (!/^pr_(?:test_[a-f0-9]{48}|live_[a-f0-9]{64})$/.test(key))
    throw new Error("Set a Pixel Router API key");
  const sandbox = key.startsWith("pr_test_");
  const cap = amount(
    Number(process.env.PIXELROUTER_MAX_USD ?? (sandbox ? 0.25 : 0)),
  );
  if (!cap)
    throw new Error(
      "Set PIXELROUTER_MAX_USD to a positive per-output cap before live use",
    );
  async function api(
    path: string,
    data?: Row,
    token?: string,
    deadline = Infinity,
  ): Promise<Row> {
    const timeout = Math.min(30000, deadline - Date.now());
    if (timeout <= 0) throw new Error("Receipt deadline exceeded");
    return withDeadline(signal, timeout, async (requestSignal) => {
      const response = await fetch("https://pixelrouter.ai/v1/" + path, {
        method: data ? "POST" : "GET",
        redirect: "error",
        signal: requestSignal,
        headers: {
          Authorization: "Bearer " + key,
          "Content-Type": "application/json",
          ...(token && { "Idempotency-Key": token }),
        },
        body: data && JSON.stringify(data),
      });
      if (!response.ok) {
        await response.body?.cancel().catch(() => {});
        throw new Error("Pixel Router HTTP " + response.status);
      }
      const result = (await response.json()) as Row;
      if (result.sandbox !== sandbox)
        throw new Error("Unexpected Pixel Router account mode");
      const seconds = Number(response.headers.get("Retry-After"));
      if (Number.isFinite(seconds) && seconds > 0)
        result.retry_after_seconds = seconds;
      return result;
    });
  }

  function verify(data: Row, type: Kind, model: string, limit: number) {
    if (
      data.type !== type ||
      typeof data.model !== "string" ||
      !/^[\w.-]+\/[\w.-]+$/.test(data.model) ||
      (model !== "auto" && model !== data.model) ||
      amount(data.cost_usd) > limit
    )
      throw new Error("Unexpected or over-budget Pixel Router response");
    return {
      model: data.model,
      limit: amount(data.cost_usd) || Math.min(limit, 0.000001),
    };
  }

  function replay(requestId: string, model: string, limit: number) {
    return (
      "Reuse request ID " +
      requestId +
      " with pixelrouter/" +
      model +
      " and PIXELROUTER_MAX_USD=" +
      limit +
      "."
    );
  }

  async function submit(input: Input, callerId?: string): Promise<Ticket> {
    const requestId = callerId ?? randomUUID();
    if (!/^[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i.test(requestId))
      throw new Error("Use a UUID for the Pixel Router request ID");
    if (!input.prompt.trim()) throw new Error("A text prompt is required");
    const body = { ...input, max_cost: cap };

    // A caller-supplied UUID must replay byte-for-byte, even if Auto
    // selects a different model or the current price has changed.
    if (callerId === undefined) {
      for (let i = 0; i < (input.model === "auto" ? 2 : 1); i++) {
        const quote = verify(
          await api("quotes", body),
          input.type,
          body.model,
          body.max_cost,
        );
        body.model = quote.model;
        body.max_cost = quote.limit;
      }
    }
    try {
      const job = await api("generations", body, requestId);
      const id = job.id;
      if (
        typeof id !== "string" ||
        !/^(gen|live)_[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}$/.test(id) ||
        id.startsWith("gen_") !== sandbox
      )
        throw new Error();
      return {
        id,
        requestId,
        model: body.model,
        type: body.type,
        limit: body.max_cost,
        initial: job,
      };
    } catch {
      throw new Error(
        "Submission uncertain. Check Pixel Router activity before retrying. " +
          replay(requestId, body.model, body.max_cost),
      );
    }
  }

  async function check(ticket: Ticket, deadline = Infinity) {
    const job =
      ticket.initial ??
      (await api("generations/" + ticket.id, undefined, undefined, deadline));
    delete ticket.initial;
    if (job.id !== ticket.id) throw new Error("Receipt changed");
    if (job.status === "pending" || job.status === "unknown") {
      const seconds = job.retry_after_seconds;
      ticket.retryAfterMs =
        typeof seconds === "number" && Number.isFinite(seconds) && seconds > 0
          ? Math.ceil(seconds * 1000)
          : 5000;
      return null;
    }
    if (
      job.status !== "completed" ||
      typeof job.output !== "string" ||
      !job.output
    )
      throw new Error("Generation failed");
    const receipt = verify(job, ticket.type, ticket.model, ticket.limit);
    const url = new URL(
      job.output,
      sandbox ? "https://pixelrouter.ai" : undefined,
    );
    if (
      !allowedMedia(url) ||
      (sandbox &&
        (url.origin !== "https://pixelrouter.ai" ||
          !url.pathname.startsWith("/media/")))
    )
      throw new Error("Invalid output URL");
    return {
      url: url.href,
      model: receipt.model,
      id: ticket.id,
      requestId: ticket.requestId,
      recovery: recovery(ticket),
      costUsd: sandbox ? 0 : amount(job.cost_usd),
    };
  }

  function recovery(ticket: Ticket) {
    return (
      "Check Pixel Router job " +
      ticket.id +
      " before retrying. " +
      replay(ticket.requestId, ticket.model, ticket.limit)
    );
  }

  async function generate(input: Input, requestId?: string) {
    const ticket = await submit(input, requestId);
    const deadline = Date.now() + 300000;
    try {
      while (Date.now() < deadline) {
        signal?.throwIfAborted();
        const result = await check(ticket, deadline);
        if (result) return result;
        const remaining = deadline - Date.now();
        if (remaining <= 0) break;
        await delay(
          Math.min(ticket.retryAfterMs ?? 5000, remaining),
          undefined,
          { signal },
        );
      }
    } catch {
      /* Report only the receipt. Signed URLs and prompts must stay private. */
    }
    throw new Error(recovery(ticket));
  }
  return { submit, check, generate };
}

// Only fetch from known delivery origins. Keep this check at the final
// network boundary, including when called outside the generation helper.
const imageHosts = new Set([
  "ark-content-generation-v2-ap-southeast-1.tos-ap-southeast-1.volces.com",
  "ark-acg-ap-southeast-1.tos-ap-southeast-1.volces.com",
  "ark-acg-ap-southeast-1.tos-ap-southeast-1.bytepluses.com",
  "ark-content.tos-ap-southeast-1.bytepluses.com",
  "im.runware.ai",
  "api.pruna.ai",
  "cdn.wavespeed.ai",
  "cdn.miorouter.com",
  "files.miorouter.com",
  "cdn.mulerouter.ai",
  "mulerouter.muleusercontent.com",
]);
function allowedMedia(url: URL) {
  // Receipt validation and the final download must enforce the same origin policy.
  if (url.username || url.password) return false;
  if (url.protocol !== "https:" || url.port) return false;
  const { hostname, pathname } = url;
  return (
    imageHosts.has(hostname) ||
    (hostname === "pixelrouter.ai" && pathname.startsWith("/media/")) ||
    (hostname === "temp.pixeldojo.ai" &&
      pathname.startsWith("/pixeldojotemp/api-outputs/")) ||
    (hostname === "d2h7xmz5gqybh9.cloudfront.net" &&
      pathname.startsWith("/output/")) ||
    /^delivery(?:[.-][a-z0-9-]+)?\.bfl\.ai$/.test(hostname) ||
    /^dashscope(?:-[a-z0-9-]+)?\.oss-[a-z0-9-]+\.aliyuncs\.com$/.test(hostname)
  );
}

export async function downloadMedia(
  url: string,
  type: Kind,
  signal?: AbortSignal,
) {
  if (!allowedMedia(new URL(url)))
    throw new Error("Unapproved Pixel Router delivery origin");
  return withDeadline(signal, 60000, async (requestSignal) => {
    const response = await fetch(url, {
      redirect: "error",
      signal: requestSignal,
    });
    const limit = 24 * 1024 * 1024;
    if (
      !response.ok ||
      !response.body ||
      Number(response.headers.get("content-length")) > limit
    ) {
      await response.body?.cancel().catch(() => {});
      throw new Error("Media download failed or too large");
    }
    const reader = response.body.getReader();
    const chunks: Uint8Array[] = [];
    let size = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      size += value.length;
      if (size > limit) {
        await reader.cancel();
        throw new Error("Media download too large");
      }
      chunks.push(value);
    }
    const buffer = Buffer.concat(chunks);

    if (type === "image") {
      if (buffer.toString("hex", 0, 8) === "89504e470d0a1a0a")
        return { buffer, mimeType: "image/png", ext: "png" };
      if (buffer.toString("hex", 0, 3) === "ffd8ff")
        return { buffer, mimeType: "image/jpeg", ext: "jpg" };
      if (
        buffer.toString("ascii", 0, 4) === "RIFF" &&
        buffer.toString("ascii", 8, 12) === "WEBP"
      )
        return { buffer, mimeType: "image/webp", ext: "webp" };
    }
    throw new Error("Unexpected media format");
  });
}
