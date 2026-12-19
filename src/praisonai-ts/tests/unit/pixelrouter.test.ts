import assert from "node:assert/strict";
import { generateImage } from "../../src/ai/generate-image";
const key = "pr_test_" + "a".repeat(48);

async function exercise() {
  const result = await generateImage({
    model: "pixelrouter/fixture/image",
    prompt: "lake",
  });
  assert.equal(result.images[0].mimeType, "image/png");
  assert.equal(
    result.images[0].base64,
    Buffer.from(result.images[0].uint8Array).toString("base64"),
  );
}

test("Pixel Router verifies the receipt and never repeats an uncertain POST", async () => {
  const original = globalThis.fetch;
  const oldKey = process.env.PIXELROUTER_API_KEY;
  const oldMax = process.env.PIXELROUTER_MAX_USD;
  process.env.PIXELROUTER_API_KEY = key;
  process.env.PIXELROUTER_MAX_USD = "0.25";
  let count = 0;
  let price = 0.05;
  let lost = false;
  globalThis.fetch = async (input, init) => {
    const url = String(input);
    const headers = new Headers(init?.headers);
    assert.equal(init?.redirect, "error");
    if (url.startsWith("https://pixelrouter.ai/media/")) {
      assert.ok(!headers.has("Authorization"));
      return new Response(
        Uint8Array.from(
          url.endsWith(".png")
            ? [137, 80, 78, 71, 13, 10, 26, 10]
            : [0, 0, 0, 24, 102, 116, 121, 112],
        ),
      );
    }
    assert.equal(headers.get("authorization"), "Bearer " + key);
    const { model, type, max_cost } = JSON.parse(String(init?.body));
    const quote = {
      sandbox: true,
      type,
      model: "fixture/" + type,
      cost_usd: price,
    };
    if (url === "https://pixelrouter.ai/v1/quotes") return Response.json(quote);
    assert.equal(url, "https://pixelrouter.ai/v1/generations");
    assert.ok(headers.get("idempotency-key"));
    assert.equal(model, quote.model);
    assert.equal(max_cost, price);
    count++;
    if (lost) throw new Error("connection lost");
    return Response.json({
      ...quote,
      status: "completed",
      id: "gen_00000000-0000-0000-0000-000000000001",
      output: type === "image" ? "/media/art.png" : "/media/art.mp4",
    });
  };
  try {
    await exercise();
    assert.equal(count, 1);
    price = 1;
    await assert.rejects(exercise, /over-budget/);
    assert.equal(count, 1);
    price = 0.05;
    lost = true;
    await assert.rejects(exercise, /uncertain/);
    assert.equal(count, 1 + 1);
  } finally {
    globalThis.fetch = original;
    if (oldKey === undefined) delete process.env.PIXELROUTER_API_KEY;
    else process.env.PIXELROUTER_API_KEY = oldKey;
    if (oldMax === undefined) delete process.env.PIXELROUTER_MAX_USD;
    else process.env.PIXELROUTER_MAX_USD = oldMax;
  }
});

test("Auto checks the selected quote, polls the job and preserves the receipt on download failure", async () => {
  const original = globalThis.fetch;
  const oldKey = process.env.PIXELROUTER_API_KEY;
  const oldCap = process.env.PIXELROUTER_MAX_USD;
  process.env.PIXELROUTER_API_KEY = key;
  process.env.PIXELROUTER_MAX_USD = "0.25";
  const id = "gen_00000000-0000-0000-0000-000000000002";
  const quote = {
    sandbox: true,
    type: "image",
    model: "fixture/image",
    cost_usd: 0.04,
  };
  let uuid: string | null = null;
  const calls: string[] = [];
  globalThis.fetch = async (input, init) => {
    const url = new URL(String(input));
    assert.ok(init?.signal);
    calls.push(url.pathname);
    if (url.pathname === "/v1/quotes") {
      const data = JSON.parse(String(init?.body));
      assert.equal(data.model, calls.length === 1 ? "auto" : quote.model);
      assert.equal(data.max_cost, calls.length === 1 ? 0.25 : quote.cost_usd);
      return Response.json(quote);
    }
    if (url.pathname === "/v1/generations") {
      uuid = new Headers(init?.headers).get("Idempotency-Key");
      assert.ok(uuid);
      return Response.json({
        sandbox: true,
        id,
        status: "pending",
        retry_after_seconds: 0.01,
      });
    }
    if (url.pathname === "/v1/generations/" + id) {
      assert.equal(init?.method, "GET");
      return Response.json({
        ...quote,
        id,
        status: "completed",
        output: "/media/receipt.png?signature=private",
      });
    }
    throw new Error(url.href);
  };
  try {
    await assert.rejects(
      generateImage({
        model: "pixelrouter/auto",
        prompt: "lake",
        abortSignal: new AbortController().signal,
      }),
      (error: Error) => {
        assert.ok(uuid);
        assert.equal(
          error.message,
          "Download failed. Check Pixel Router job " +
            id +
            " before retrying. Reuse request ID " +
            uuid +
            " with pixelrouter/fixture/image and PIXELROUTER_MAX_USD=0.04.",
        );
        return true;
      },
    );
    assert.deepEqual(calls, [
      "/v1/quotes",
      "/v1/quotes",
      "/v1/generations",
      "/v1/generations/" + id,
      "/media/receipt.png",
    ]);
  } finally {
    globalThis.fetch = original;
    if (oldKey === undefined) delete process.env.PIXELROUTER_API_KEY;
    else process.env.PIXELROUTER_API_KEY = oldKey;
    if (oldCap === undefined) delete process.env.PIXELROUTER_MAX_USD;
    else process.env.PIXELROUTER_MAX_USD = oldCap;
  }
});

test("rejected HTTP and oversized media responses release the stream", async () => {
  const { downloadMedia, pixelRouter } =
    await import("../../src/ai/pixelrouter");
  const original = globalThis.fetch;
  let cancelled = 0;
  globalThis.fetch = async (url) =>
    new Response(
      new ReadableStream({
        cancel() {
          cancelled++;
        },
      }),
      String(url).endsWith("/quotes")
        ? { status: 503 }
        : { headers: { "content-length": "30000000" } },
    );
  try {
    await assert.rejects(
      pixelRouter(key).generate({
        type: "image",
        model: "auto",
        prompt: "lake",
        aspect_ratio: "1:1",
      }),
      /HTTP 503/,
    );
    await assert.rejects(
      downloadMedia("https://pixelrouter.ai/media/large.png", "image"),
      /too large/,
    );
    assert.equal(cancelled, 2);
  } finally {
    globalThis.fetch = original;
  }
});

test("reuses caller intent after a lost response and rejects unapproved delivery origins", async () => {
  const { downloadMedia } = await import("../../src/ai/pixelrouter");
  const original = globalThis.fetch;
  const oldKey = process.env.PIXELROUTER_API_KEY;
  process.env.PIXELROUTER_API_KEY = key;
  const id = "00000000-0000-4000-8000-000000000003";
  const request = {
    model: "pixelrouter/fixture/image",
    prompt: "lake",
    pixelRouterRequestId: id,
  };
  const tokens: (string | null)[] = [];
  let calls = 0;
  globalThis.fetch = async (url, init) => {
    calls++;
    if (String(url).endsWith("/quotes"))
      return Response.json({
        sandbox: true,
        model: "fixture/image",
        type: "image",
        cost_usd: 0,
      });
    tokens.push(new Headers(init?.headers).get("Idempotency-Key"));
    throw new Error("lost response");
  };
  try {
    await assert.rejects(
      downloadMedia("https://unapproved.example/image.png", "image"),
      /Unapproved/,
    );
    await assert.rejects(
      downloadMedia("https://cdn.wavespeed.ai.example/image.png", "image"),
      /Unapproved/,
    );
    assert.equal(calls, 0);
    for (let i = 0; i < 2; i++)
      await assert.rejects(generateImage(request), new RegExp(id));
    assert.deepEqual(tokens, [id, id]);
  } finally {
    globalThis.fetch = original;
    if (oldKey === undefined) delete process.env.PIXELROUTER_API_KEY;
    else process.env.PIXELROUTER_API_KEY = oldKey;
  }
});

test("approved origins still reject embedded user information and nonstandard ports", async () => {
  const { downloadMedia } = await import("../../src/ai/pixelrouter");
  for (const url of [
    "https://user@im.runware.ai/file",
    "https://im.runware.ai:8443/file",
    "http://im.runware.ai/file",
  ]) {
    await assert.rejects(downloadMedia(url, "image"), /Unapproved/);
  }
});

test("image CLI sends a stable Auto request and writes the verified bytes", async () => {
  const { parseArgs, executeCommand } = await import("../../src/cli/index");
  const { mkdtemp, readFile, rm } = await import("node:fs/promises");
  const { tmpdir } = await import("node:os");
  const { join } = await import("node:path");
  const id = "00000000-0000-4000-8000-000000000004";
  const args = parseArgs([
    "image",
    "generate",
    "lake",
    "--model",
    "pixelrouter/auto",
    "--aspect-ratio",
    "16:9",
    "--request-id",
    id,
    "--json",
  ]);
  const original = globalThis.fetch;
  const log = console.log;
  const oldKey = process.env.PIXELROUTER_API_KEY;
  const oldMax = process.env.PIXELROUTER_MAX_USD;
  const cwd = process.cwd();
  const dir = await mkdtemp(join(tmpdir(), "pixelrouter-"));
  const bytes = Uint8Array.from([137, 80, 78, 71, 13, 10, 26, 10]);
  let output = "";
  const bodies: string[] = [];
  try {
    process.chdir(dir);
    process.env.PIXELROUTER_API_KEY = key;
    process.env.PIXELROUTER_MAX_USD = "0.25";
    console.log = (line) => {
      output = String(line);
    };
    globalThis.fetch = async (url, init) => {
      if (String(url).endsWith("/media/sample.png")) return new Response(bytes);
      assert.equal(String(url), "https://pixelrouter.ai/v1/generations");
      assert.equal(new Headers(init?.headers).get("Idempotency-Key"), id);
      bodies.push(String(init?.body));
      return Response.json({
        id: "gen_" + id,
        type: "image",
        model: "fixture/image",
        sandbox: true,
        status: "completed",
        cost_usd: 0.1,
        output: "/media/sample.png",
      });
    };
    await executeCommand(args);
    const { data } = JSON.parse(output);
    assert.equal(data.jobId, "gen_" + id);
    assert.equal(data.requestId, id);
    assert.match(data.path, /^pixelrouter-[\da-f-]+\.png$/);
    assert.deepEqual(await readFile(data.path), Buffer.from(bytes));
    await executeCommand(args);
    assert.equal(bodies.length, 2);
    assert.equal(bodies[0], bodies[1]);
    assert.deepEqual(JSON.parse(bodies[0]), {
      model: "auto",
      prompt: "lake",
      type: "image",
      aspect_ratio: "16:9",
      max_cost: 0.25,
    });
  } finally {
    console.log = log;
    globalThis.fetch = original;
    process.chdir(cwd);
    if (oldKey === undefined) delete process.env.PIXELROUTER_API_KEY;
    else process.env.PIXELROUTER_API_KEY = oldKey;
    if (oldMax === undefined) delete process.env.PIXELROUTER_MAX_USD;
    else process.env.PIXELROUTER_MAX_USD = oldMax;
    await rm(dir, { recursive: true, force: true });
  }
});

test("pending receipt polls respect server delays and allow cancellation", async () => {
  const { pixelRouter } = await import("../../src/ai/pixelrouter");
  const original = globalThis.fetch;
  const controller = new AbortController();
  const client = pixelRouter(key, controller.signal);
  const id = "gen_00000000-0000-4000-8000-000000000006";
  const input = {
    type: "image" as const,
    prompt: "lake",
    model: "auto",
    aspect_ratio: "1:1",
  };
  const pending = { id, sandbox: true, status: "pending" };
  let calls = 0;
  globalThis.fetch = async () => {
    switch (++calls) {
      case 1:
        return Response.json({ ...pending, retry_after_seconds: 7 });
      case 2:
        return Response.json(pending, { headers: { "Retry-After": "8" } });
      case 3:
        return Response.json(pending);
      case 4:
        setTimeout(() => controller.abort(), 20);
        return Response.json({ ...pending, retry_after_seconds: 90 });
      default:
        throw new Error("unexpected poll");
    }
  };
  try {
    const uuid = "00000000-0000-4000-8000-000000000005";
    const ticket = await client.submit(input, uuid);
    for (const ms of [7000, 8000, 5000]) {
      assert.equal(await client.check(ticket), null);
      assert.equal(ticket.retryAfterMs, ms);
    }
    const start = Date.now();
    await assert.rejects(
      client.generate(input, "00000000-0000-4000-8000-000000000007"),
      new RegExp(id),
    );
    assert.ok(Date.now() - start < 1500);
    assert.equal(calls, 4);
  } finally {
    globalThis.fetch = original;
  }
});

test("a late receipt GET can only use the remaining time", async () => {
  const { pixelRouter } = await import("../../src/ai/pixelrouter");
  const original = globalThis.fetch;
  const id = "gen_00000000-0000-4000-8000-000000000008";
  const ticket = {
    id,
    requestId: id.slice(4),
    model: "auto",
    type: "image" as const,
    limit: 0.25,
  };
  let requests = 0;
  globalThis.fetch = async (_, init) => {
    requests++;
    return new Promise<Response>((_, reject) => {
      const timer = setTimeout(() => reject(new Error("missed deadline")), 500);
      init?.signal?.addEventListener("abort", () => {
        clearTimeout(timer);
        reject(new Error("receipt deadline"));
      });
    });
  };
  try {
    const client = pixelRouter(key);
    await assert.rejects(
      client.check(ticket, Date.now() + 30),
      /receipt deadline/,
    );
    await assert.rejects(client.check(ticket, Date.now() - 1), /deadline/);
    assert.equal(requests, 1);
  } finally {
    globalThis.fetch = original;
  }
});

test("a verified receipt arriving at the deadline still completes", async () => {
  const { pixelRouter } = await import("../../src/ai/pixelrouter");
  const original = globalThis.fetch;
  const now = Date.now;
  const start = now();
  const uuid = "00000000-0000-4000-8000-000000000009";
  const row = { id: "gen_" + uuid, sandbox: true };
  let calls = 0;
  Date.now = () => start;
  globalThis.fetch = async () => {
    if (++calls === 1)
      return Response.json({
        ...row,
        status: "pending",
        retry_after_seconds: 0.001,
      });
    Date.now = () => start + 300000;
    return Response.json({
      ...row,
      status: "completed",
      output: "/media/art.png",
      model: "fixture/image",
      type: "image",
      cost_usd: 0,
    });
  };
  try {
    const receipt = await pixelRouter(key).generate(
      { type: "image", model: "auto", prompt: "lake", aspect_ratio: "1:1" },
      uuid,
    );
    assert.equal(receipt.id, row.id);
    assert.equal(receipt.requestId, uuid);
    assert.equal(calls, 2);
  } finally {
    Date.now = now;
    globalThis.fetch = original;
  }
});
