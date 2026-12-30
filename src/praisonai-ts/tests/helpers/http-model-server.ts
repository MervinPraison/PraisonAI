/**
 * A scripted model provider on a real local socket (127.0.0.1, free port).
 *
 * It speaks OpenAI chat completions and responses, Anthropic messages and Gemini
 * generateContent, each as JSON or as SSE, so a test runs the SDK's real HTTP
 * client. It works in plain scripts as well as in jest.
 *
 * In jest, import this file BEFORE anything that loads the SDK: it turns off
 * the automatic fake in tests/__mocks__/openai.ts, which otherwise replaces the
 * client and no request is ever sent.
 *
 *   const server = await startModelServer([
 *     { tools: [{ name: 'weather', args: { city: 'Paris' } }] },
 *     { text: 'It is sunny.' },
 *   ]);
 *   const agent = new Agent({ apiKey: 'test', baseURL: server.url, ... });
 *   ...
 *   server.requests[1].toolMessages;   // what the model was told
 *   await server.close();
 *
 * A script is a list (one reply per request, in order) or a function
 * `(request, index) => reply`. A request past the end of a list gets a 400 that
 * says so, and is still recorded.
 */
import http from 'node:http';
import type { AddressInfo } from 'node:net';

if (typeof jest !== 'undefined') jest.unmock('openai');

export type ModelProtocol = 'openai' | 'responses' | 'anthropic' | 'gemini' | 'unknown';

export interface ScriptedToolCall {
  name: string;
  /** An object is sent as JSON; a string is sent exactly as written (bad JSON, ''). */
  args?: unknown;
  id?: string;
}

export interface ScriptedReply {
  /** Assistant text. When streaming it is sent word by word unless `chunks` is set. */
  text?: string;
  /** Exact streamed pieces. An async iterable lets the test release them one by one. */
  chunks?: Iterable<string> | AsyncIterable<string>;
  tools?: ScriptedToolCall[];
  /** OpenAI finish reason; translated for the other protocols. */
  finish?: 'stop' | 'length' | 'tool_calls' | 'content_filter' | (string & {});
  usage?: { prompt: number; completion: number };

  /** Answer with this HTTP status and an error body (or `body`). */
  status?: number;
  error?: { message?: string; type?: string; code?: string | null };
  /** Replaces the whole JSON response body. */
  body?: unknown;
  headers?: Record<string, string>;

  /** Responses API: open the answer with status 200, then report this error in it. */
  failed?: { code: string; message: string };

  /** Wait this long, or for this promise, before answering. */
  delayMs?: number;
  waitFor?: Promise<unknown>;
  /** Wait between streamed text pieces. */
  gapMs?: number;

  /** Never answer; ends when the client gives up or the server closes. */
  hang?: boolean;
  /** Reset the connection without answering. */
  reset?: boolean;
  /** Streaming: stop after this many text pieces, before any finish reason. */
  cutAfter?: number;
  /** Streaming: stop halfway through the first tool call's arguments. */
  cutInToolArgs?: boolean;
  /** How a cut ends: 'reset' breaks the connection (default), 'end' closes it normally. */
  cutWith?: 'reset' | 'end';
}

export interface RecordedRequest {
  index: number;
  /** Date.now() when the request had fully arrived. */
  at: number;
  method: string;
  path: string;
  protocol: ModelProtocol;
  headers: http.IncomingHttpHeaders;
  rawBody: string;
  /** Parsed JSON body ({} when it is not JSON). */
  body: any;
  /** True when the request asked for a stream. */
  stream: boolean;
  /** Request messages (`contents` for Gemini, `input` for the Responses API). */
  messages: any[];
  /** OpenAI `role: 'tool'` messages; `function_call_output` items for the Responses API. */
  toolMessages: any[];
  /** Names of the tools offered to the model, in any protocol. */
  toolNames: string[];
  /** True once the client dropped the connection before the reply was complete. */
  aborted: boolean;
}

export type ModelScript =
  | ScriptedReply[]
  | ((request: RecordedRequest, index: number) => ScriptedReply | Promise<ScriptedReply>);

export interface ModelServer {
  /** Base URL for OpenAI and Anthropic clients: http://127.0.0.1:<port>/v1 */
  readonly url: string;
  /** Base URL for Gemini clients: http://127.0.0.1:<port>/v1beta */
  readonly geminiUrl: string;
  readonly origin: string;
  readonly port: number;
  readonly requests: RecordedRequest[];
  /** Requests being answered now, and the most at any one time. */
  readonly inFlight: number;
  readonly peakInFlight: number;
  /** Requests the client dropped before the reply was complete. */
  readonly aborted: number;
  /** Replace the script. A new list starts again from its first reply. */
  setScript(script: ModelScript): void;
  /** Resolves once `count` requests have arrived; rejects after `timeoutMs` (default 20 s). */
  waitForRequests(count: number, timeoutMs?: number): Promise<RecordedRequest[]>;
  /** Resolves once `count` requests were dropped by the client; rejects after `timeoutMs`. */
  waitForAborts(count: number, timeoutMs?: number): Promise<void>;
  /** Close the server and every open connection. */
  close(): Promise<void>;
}

const sleep = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

export async function startModelServer(script: ModelScript = []): Promise<ModelServer> {
  const requests: RecordedRequest[] = [];
  const watchers = new Set<() => void>();
  let current = script;
  let used = 0;
  let inFlight = 0;
  let peakInFlight = 0;
  let aborted = 0;

  const changed = () => watchers.forEach((check) => check());

  const waitUntil = (done: () => boolean, what: () => string, timeoutMs: number) =>
    new Promise<void>((resolve, reject) => {
      const finish = (error?: Error) => {
        clearTimeout(timer);
        watchers.delete(check);
        if (error) reject(error);
        else resolve();
      };
      const check = () => {
        if (done()) finish();
      };
      const timer = setTimeout(() => finish(new Error(`Model server: ${what()} after ${timeoutMs} ms`)), timeoutMs);
      watchers.add(check);
      check();
    });

  const nextReply = async (request: RecordedRequest): Promise<ScriptedReply> => {
    if (typeof current === 'function') return (await current(request, request.index)) ?? {};
    const reply = current[used++];
    return reply ?? { status: 400, error: { message: `Model server: no scripted reply for request ${used}` } };
  };

  const server = http.createServer((req, res) => {
    const parts: Buffer[] = [];
    req.on('data', (part: Buffer) => parts.push(part));
    req.on('end', () => {
      const request = record(req, Buffer.concat(parts).toString('utf8'), requests.length);
      requests.push(request);
      inFlight++;
      peakInFlight = Math.max(peakInFlight, inFlight);
      res.on('error', () => undefined);
      res.on('close', () => {
        inFlight--;
        // A reset or cut that the script asked for is not the client's doing.
        if (!res.writableEnded && !scriptedBreaks.has(res)) {
          request.aborted = true;
          aborted++;
        }
        changed();
      });
      changed();
      nextReply(request)
        .then((reply) => answer(request, reply, res))
        .catch((error: Error) => {
          // A script that throws must be visible to the test, never a silent hang.
          if (res.headersSent) breakConnection(res);
          else sendJson(res, 400, errorBody(request.protocol, 400, { message: `Model server script failed: ${error?.message}` }));
        });
    });
  });

  await new Promise<void>((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', resolve);
  });
  const port = (server.address() as AddressInfo).port;
  const origin = `http://127.0.0.1:${port}`;

  return {
    url: `${origin}/v1`,
    geminiUrl: `${origin}/v1beta`,
    origin,
    port,
    requests,
    get inFlight() {
      return inFlight;
    },
    get peakInFlight() {
      return peakInFlight;
    },
    get aborted() {
      return aborted;
    },
    setScript(next) {
      current = next;
      used = 0;
    },
    async waitForRequests(count, timeoutMs = 20_000) {
      await waitUntil(() => requests.length >= count, () => `got ${requests.length} of ${count} requests`, timeoutMs);
      return requests;
    },
    waitForAborts(count, timeoutMs = 20_000) {
      return waitUntil(() => aborted >= count, () => `saw ${aborted} of ${count} dropped requests`, timeoutMs);
    },
    close() {
      return new Promise<void>((resolve) => {
        server.close(() => resolve());
        server.closeAllConnections();
      });
    },
  };
}

// ---------------------------------------------------------------- requests

function record(req: http.IncomingMessage, rawBody: string, index: number): RecordedRequest {
  let body: any = {};
  try {
    body = JSON.parse(rawBody) ?? {};
  } catch {
    // Kept in rawBody.
  }
  const path = req.url ?? '';
  const protocol = protocolOf(path);
  const sent = (protocol === 'gemini' ? body.contents : protocol === 'responses' ? body.input : body.messages) ?? [];
  // OpenAI's `input` may be plain text.
  const messages: any[] = typeof sent === 'string' ? [{ role: 'user', content: sent }] : sent;
  const toolNames: string[] =
    protocol === 'gemini'
      ? (body.tools ?? []).flatMap((t: any) => (t.functionDeclarations ?? []).map((f: any) => f.name))
      : (body.tools ?? []).map((t: any) => t.function?.name ?? t.name);
  return {
    index,
    at: Date.now(),
    method: req.method ?? '',
    path,
    protocol,
    headers: req.headers,
    rawBody,
    body,
    stream: protocol === 'gemini' ? path.includes(':streamGenerateContent') : body.stream === true,
    messages,
    toolMessages: messages.filter((m) => m?.role === 'tool' || m?.type === 'function_call_output'),
    toolNames,
    aborted: false,
  };
}

function protocolOf(path: string): ModelProtocol {
  const route = path.split('?')[0];
  if (route.endsWith('/chat/completions')) return 'openai';
  if (route.endsWith('/responses')) return 'responses';
  if (route.endsWith('/messages')) return 'anthropic';
  if (/:(stream)?generateContent$/i.test(route)) return 'gemini';
  return 'unknown';
}

// ----------------------------------------------------------------- replies

const scriptedBreaks = new WeakSet<http.ServerResponse>();

function breakConnection(res: http.ServerResponse) {
  scriptedBreaks.add(res);
  res.destroy();
}

function sendJson(res: http.ServerResponse, status: number, body: unknown, headers: Record<string, string> = {}) {
  if (res.destroyed) return;
  res.writeHead(status, { 'content-type': 'application/json', ...headers });
  res.end(JSON.stringify(body));
}

function errorBody(protocol: ModelProtocol, status: number, error: ScriptedReply['error'] = {}) {
  const message = error.message ?? `Scripted error ${status}`;
  if (protocol === 'anthropic') return { type: 'error', error: { type: error.type ?? 'api_error', message } };
  if (protocol === 'gemini') return { error: { code: status, message, status: error.type ?? 'INTERNAL' } };
  return { error: { message, type: error.type ?? 'scripted_error', param: null, code: error.code ?? null } };
}

async function answer(request: RecordedRequest, reply: ScriptedReply, res: http.ServerResponse) {
  if (reply.hang) return;
  if (reply.waitFor) await reply.waitFor;
  if (reply.delayMs) await sleep(reply.delayMs);
  if (res.destroyed) return;
  if (reply.reset) return breakConnection(res);

  const isError = reply.status !== undefined && reply.status >= 400;
  if (isError || reply.body !== undefined) {
    const status = reply.status ?? 200;
    return sendJson(res, status, reply.body ?? errorBody(request.protocol, status, reply.error), reply.headers);
  }
  if (request.protocol === 'unknown') {
    return sendJson(res, 404, errorBody('openai', 404, { message: `Model server: no route for ${request.path}` }));
  }

  const wire = WIRES[request.protocol];
  const tools = (reply.tools ?? []).map((tool, i) => ({
    id: tool.id ?? `call_${request.index}_${i}`,
    name: tool.name,
    args: typeof tool.args === 'string' ? tool.args : JSON.stringify(tool.args ?? {}),
  }));
  const context: WireContext = {
    model: request.body.model ?? 'scripted-model',
    finish: reply.finish ?? (tools.length ? 'tool_calls' : 'stop'),
    usage: reply.usage ?? { prompt: 100, completion: 20 },
    wantsUsage: request.body.stream_options?.include_usage === true,
    round: request.index,
    failed: reply.failed,
  };

  if (!request.stream) {
    let text = reply.text;
    if (text === undefined && reply.chunks) {
      text = '';
      for await (const piece of reply.chunks) text += piece;
    }
    return sendJson(res, reply.status ?? 200, wire.json(context, text, tools), reply.headers);
  }

  res.writeHead(reply.status ?? 200, { 'content-type': 'text/event-stream', ...reply.headers });
  const send = (frames: string[]) => {
    if (frames.length && !res.destroyed) res.write(frames.join(''));
  };
  const cut = () => {
    if (reply.cutWith === 'end') return void res.end();
    // Let the bytes already written reach the client before the reset.
    res.write('', () => setImmediate(() => breakConnection(res)));
  };

  send(wire.start(context));
  if (reply.failed) {
    send(wire.end(context, 0));
    return void res.end();
  }
  let sent = 0;
  if (reply.cutAfter === 0) return cut();
  for await (const piece of reply.chunks ?? reply.text?.match(/\s*\S+\s*|\s+/g) ?? []) {
    if (res.destroyed) return;
    send(wire.text(context, piece));
    if (++sent === reply.cutAfter) return cut();
    if (reply.gapMs) await sleep(reply.gapMs);
  }
  for (const [i, tool] of tools.entries()) {
    const frames = wire.tool(context, tool, i);
    if (reply.cutInToolArgs) {
      send(frames.slice(0, frames.length > 1 ? 2 : 0));
      return cut();
    }
    send(frames);
  }
  if (res.destroyed) return;
  send(wire.end(context, tools.length));
  res.end();
}

// ------------------------------------------------------------ wire formats

interface WireContext {
  model: string;
  finish: string;
  usage: { prompt: number; completion: number };
  wantsUsage: boolean;
  /** Set by the Anthropic writer when it has opened a text block. */
  textOpen?: boolean;
  /** Number of the request, for ids that differ between answers. */
  round: number;
  failed?: { code: string; message: string };
  /** What the Responses writer has sent so far. */
  output?: any[];
}
interface WireTool {
  id: string;
  name: string;
  args: string;
}
interface Wire {
  json(c: WireContext, text: string | undefined, tools: WireTool[]): unknown;
  start(c: WireContext): string[];
  text(c: WireContext, piece: string): string[];
  tool(c: WireContext, tool: WireTool, index: number): string[];
  end(c: WireContext, toolCount: number): string[];
}

const data = (value: unknown) => `data: ${JSON.stringify(value)}\n\n`;
const event = (value: { type: string; [key: string]: unknown }) => `event: ${value.type}\n${data(value)}`;
const half = (text: string) => Math.ceil(text.length / 2);
const parseArgs = (args: string) => {
  try {
    return JSON.parse(args);
  } catch {
    return {};
  }
};

const openaiChunk = (c: WireContext, delta: object, finish: string | null = null) =>
  data({
    id: 'chatcmpl-scripted',
    object: 'chat.completion.chunk',
    created: 1,
    model: c.model,
    choices: [{ index: 0, delta, finish_reason: finish }],
  });
const openaiUsage = (c: WireContext) => ({
  prompt_tokens: c.usage.prompt,
  completion_tokens: c.usage.completion,
  total_tokens: c.usage.prompt + c.usage.completion,
});

const openai: Wire = {
  json: (c, text, tools) => ({
    id: 'chatcmpl-scripted',
    object: 'chat.completion',
    created: 1,
    model: c.model,
    choices: [
      {
        index: 0,
        message: {
          role: 'assistant',
          content: text ?? null,
          ...(tools.length
            ? { tool_calls: tools.map((t) => ({ id: t.id, type: 'function', function: { name: t.name, arguments: t.args } })) }
            : {}),
        },
        finish_reason: c.finish,
      },
    ],
    usage: openaiUsage(c),
  }),
  start: (c) => [openaiChunk(c, { role: 'assistant', content: '' })],
  text: (c, piece) => [openaiChunk(c, { content: piece })],
  tool: (c, t, index) => [
    openaiChunk(c, { tool_calls: [{ index, id: t.id, type: 'function', function: { name: t.name, arguments: '' } }] }),
    openaiChunk(c, { tool_calls: [{ index, function: { arguments: t.args.slice(0, half(t.args)) } }] }),
    openaiChunk(c, { tool_calls: [{ index, function: { arguments: t.args.slice(half(t.args)) } }] }),
  ],
  end: (c) => [
    openaiChunk(c, {}, c.finish),
    ...(c.wantsUsage
      ? [data({ id: 'chatcmpl-scripted', object: 'chat.completion.chunk', created: 1, model: c.model, choices: [], usage: openaiUsage(c) })]
      : []),
    'data: [DONE]\n\n',
  ],
};

/** The Responses API as documented: a reasoning item first, encrypted because nothing is stored, then text and calls. */
const reasoningItem = (c: WireContext) => ({
  id: `rs_${c.round}`, type: 'reasoning', summary: [], encrypted_content: `thought-${c.round}`,
});
const messageItem = (c: WireContext, text: string) => ({
  id: `msg_${c.round}`, type: 'message', role: 'assistant', status: 'completed',
  content: [{ type: 'output_text', text, annotations: [], logprobs: [] }],
});
const callItem = (t: WireTool) => ({
  id: `fc_${t.id}`, type: 'function_call', status: 'completed', call_id: t.id, name: t.name, arguments: t.args,
});
const responseObject = (c: WireContext, status: string, output: unknown[]) => ({
  id: `resp_${c.round}`,
  object: 'response',
  created_at: 1,
  status,
  error: status === 'failed' ? c.failed : null,
  incomplete_details: status === 'incomplete' ? { reason: c.finish === 'length' ? 'max_output_tokens' : c.finish } : null,
  model: c.model,
  output,
  usage: status === 'in_progress' || status === 'failed' ? null : {
    input_tokens: c.usage.prompt,
    input_tokens_details: { cached_tokens: 0, cache_write_tokens: 0 },
    output_tokens: c.usage.completion,
    output_tokens_details: { reasoning_tokens: 7 },
    total_tokens: c.usage.prompt + c.usage.completion,
  },
});
const responseStatus = (c: WireContext) =>
  (c.failed ? 'failed' : c.finish === 'length' || c.finish === 'content_filter' ? 'incomplete' : 'completed');

const responses: Wire = {
  json: (c, text, tools) => responseObject(c, responseStatus(c), c.failed ? [] : [
    reasoningItem(c), ...(text === undefined ? [] : [messageItem(c, text)]), ...tools.map(callItem),
  ]),
  start: (c) => {
    const opening = [
      event({ type: 'response.created', response: responseObject(c, 'in_progress', []) }),
      event({ type: 'response.in_progress', response: responseObject(c, 'in_progress', []) }),
    ];
    if (c.failed) return opening;
    c.output = [reasoningItem(c)];
    return [
      ...opening,
      event({ type: 'response.output_item.added', output_index: 0, item: { ...c.output[0], encrypted_content: '' } }),
      event({ type: 'response.output_item.done', output_index: 0, item: c.output[0] }),
    ];
  },
  text: (c, piece) => {
    const opened = c.output!.length === 1
      ? [event({ type: 'response.output_item.added', output_index: 1, item: { ...messageItem(c, ''), status: 'in_progress', content: [] } })]
      : [];
    c.output![1] = messageItem(c, (c.output![1]?.content[0].text ?? '') + piece);
    return [...opened, event({ type: 'response.output_text.delta', output_index: 1, item_id: `msg_${c.round}`, content_index: 0, delta: piece })];
  },
  tool: (c, t) => {
    const place = c.output!.push(callItem(t)) - 1;
    const delta = (part: string) =>
      event({ type: 'response.function_call_arguments.delta', output_index: place, item_id: `fc_${t.id}`, delta: part });
    return [
      event({ type: 'response.output_item.added', output_index: place, item: { ...callItem(t), arguments: '', status: 'in_progress' } }),
      delta(t.args.slice(0, half(t.args))),
      delta(t.args.slice(half(t.args))),
      event({ type: 'response.function_call_arguments.done', output_index: place, item_id: `fc_${t.id}`, arguments: t.args }),
      event({ type: 'response.output_item.done', output_index: place, item: callItem(t) }),
    ];
  },
  end: (c) => {
    const message = c.output?.[1]?.type === 'message' ? c.output[1] : undefined;
    const status = responseStatus(c);
    return [
      ...(message ? [event({ type: 'response.output_item.done', output_index: 1, item: message })] : []),
      event({ type: `response.${status}`, response: responseObject(c, status, c.output ?? []) }),
    ];
  },
};

const ANTHROPIC_FINISH: Record<string, string> = {
  stop: 'end_turn',
  length: 'max_tokens',
  tool_calls: 'tool_use',
  content_filter: 'refusal',
};
const anthropicFinish = (c: WireContext) => ANTHROPIC_FINISH[c.finish] ?? c.finish;
const anthropicMessage = (c: WireContext, content: unknown[], stop: string | null) => ({
  id: 'msg_scripted',
  type: 'message',
  role: 'assistant',
  model: c.model,
  content,
  stop_reason: stop,
  stop_sequence: null,
  usage: { input_tokens: c.usage.prompt, output_tokens: stop ? c.usage.completion : 1 },
});

const anthropic: Wire = {
  json: (c, text, tools) =>
    anthropicMessage(
      c,
      [
        ...(text ? [{ type: 'text', text }] : []),
        ...tools.map((t) => ({ type: 'tool_use', id: t.id, name: t.name, input: parseArgs(t.args) })),
      ],
      anthropicFinish(c),
    ),
  start: (c) => [event({ type: 'message_start', message: anthropicMessage(c, [], null) })],
  text: (c, piece) => {
    const open = c.textOpen
      ? []
      : [event({ type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } })];
    c.textOpen = true;
    return [...open, event({ type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: piece } })];
  },
  tool: (c, t, i) => {
    const index = i + (c.textOpen ? 1 : 0);
    const delta = (partial_json: string) =>
      event({ type: 'content_block_delta', index, delta: { type: 'input_json_delta', partial_json } });
    const start = event({
      type: 'content_block_start',
      index,
      content_block: { type: 'tool_use', id: t.id, name: t.name, input: {} },
    });
    return [
      // The text block ends where the first tool block begins.
      (c.textOpen && i === 0 ? event({ type: 'content_block_stop', index: 0 }) : '') + start,
      delta(t.args.slice(0, half(t.args))),
      delta(t.args.slice(half(t.args))),
      event({ type: 'content_block_stop', index }),
    ];
  },
  end: (c, toolCount) => [
    ...(c.textOpen && toolCount === 0 ? [event({ type: 'content_block_stop', index: 0 })] : []),
    event({
      type: 'message_delta',
      delta: { stop_reason: anthropicFinish(c), stop_sequence: null },
      usage: { output_tokens: c.usage.completion },
    }),
    event({ type: 'message_stop' }),
  ],
};

const GEMINI_FINISH: Record<string, string> = {
  stop: 'STOP',
  length: 'MAX_TOKENS',
  tool_calls: 'STOP',
  content_filter: 'SAFETY',
};
const geminiBody = (c: WireContext, parts: unknown[], finished: boolean) => ({
  candidates: [
    {
      index: 0,
      content: { role: 'model', parts },
      ...(finished ? { finishReason: GEMINI_FINISH[c.finish] ?? c.finish } : {}),
    },
  ],
  usageMetadata: {
    promptTokenCount: c.usage.prompt,
    candidatesTokenCount: c.usage.completion,
    totalTokenCount: c.usage.prompt + c.usage.completion,
  },
  modelVersion: c.model,
});
const geminiCall = (t: WireTool) => ({ functionCall: { name: t.name, args: parseArgs(t.args) } });

const gemini: Wire = {
  json: (c, text, tools) => geminiBody(c, [...(text ? [{ text }] : []), ...tools.map(geminiCall)], true),
  start: () => [],
  text: (c, piece) => [data(geminiBody(c, [{ text: piece }], false))],
  tool: (c, t) => [data(geminiBody(c, [geminiCall(t)], false))],
  end: (c) => [data(geminiBody(c, [], true))],
};

const WIRES: Record<Exclude<ModelProtocol, 'unknown'>, Wire> = { openai, responses, anthropic, gemini };
