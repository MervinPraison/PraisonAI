/**
 * Translation between the shapes `praisonai/ai` documents (`parameters`,
 * `maxSteps`, `args`, `result`, `promptTokens`) and the ones the installed
 * `ai` package uses. ai 5 renamed them all and ignores the old names silently.
 */

import type { AbortLink } from '../utils/abort-link';

const isRecord = (value: unknown): value is Record<string, any> =>
  typeof value === 'object' && value !== null && !Array.isArray(value);

// ---------------------------------------------------------------------------
// Input: tools, step limit, messages
// ---------------------------------------------------------------------------

/** A bare JSON schema, as opposed to a zod / standard / AI SDK schema object. */
function isPlainJsonSchema(schema: unknown): schema is Record<string, any> {
  if (!isRecord(schema)) return false;
  const proto = Object.getPrototypeOf(schema);
  return (proto === Object.prototype || proto === null)
    && !['~standard', '_def', '_zod', 'jsonSchema', 'validate'].some(key => key in schema);
}

/** Give every tool the `inputSchema` ai 5+ reads, built from `parameters`. */
export function toSDKTools(
  tools: Record<string, any> | undefined,
  sdk: { jsonSchema?: (schema: any) => unknown }
): Record<string, any> | undefined {
  if (!tools) return undefined;
  const converted: Record<string, any> = {};
  for (const [name, tool] of Object.entries(tools)) {
    // Provider-defined tools and tools already in the current shape.
    if (!isRecord(tool) || tool.inputSchema !== undefined || String(tool.type).startsWith('provider')) {
      converted[name] = tool;
      continue;
    }
    let schema = tool.parameters ?? {};
    if (isPlainJsonSchema(schema) && sdk.jsonSchema) {
      schema = sdk.jsonSchema({ type: 'object', properties: {}, ...schema });
    }
    converted[name] = {
      ...tool,
      description: tool.description,
      parameters: schema, // ai 4
      inputSchema: schema,
      // Called on the tool, so an instance of a tool class keeps its `this`.
      ...(typeof tool.execute === 'function'
        ? { execute: (input: unknown, options?: unknown) => tool.execute(input, options) }
        : {}),
    };
  }
  return converted;
}

/** `maxSteps`, as the stop condition ai 5+ takes. */
export function toSDKStepLimit(maxSteps: number | undefined, sdk: any): Record<string, unknown> {
  if (maxSteps === undefined) return {};
  const stepLimit = sdk.isStepCount ?? sdk.stepCountIs;
  return stepLimit ? { stopWhen: stepLimit(maxSteps) } : { maxSteps };
}

function toToolOutput(part: Record<string, any>): unknown {
  const { result } = part;
  if (part.isError) return { type: 'error-text', value: typeof result === 'string' ? result : JSON.stringify(result) ?? '' };
  if (typeof result === 'string') return { type: 'text', value: result };
  try {
    return { type: 'json', value: JSON.parse(JSON.stringify(result) ?? 'null') };
  } catch {
    return { type: 'text', value: String(result) }; // e.g. a BigInt or a circular object
  }
}

function toSDKPart(part: any): any {
  if (!isRecord(part)) return part;
  switch (part.type) {
    case 'tool-call':
      return 'input' in part ? part : { ...part, input: part.args ?? {} };
    case 'tool-result':
      return 'output' in part ? part : { ...part, output: toToolOutput(part) };
    case 'image_url': // OpenAI's own format
      return { type: 'image', image: isRecord(part.image_url) ? part.image_url.url : part.image_url };
    case 'image':
    case 'file': {
      const { name, ...rest } = part; // `mimeType` stays: ai 4 requires it on a file
      return {
        ...rest,
        ...(rest.mimeType !== undefined && rest.mediaType === undefined ? { mediaType: rest.mimeType } : {}),
        ...(name !== undefined && rest.filename === undefined ? { filename: name } : {}),
      };
    }
    default:
      return part;
  }
}

/** One entry of `message.toolCalls`: our own part, or OpenAI's `{ id, function }`. */
function toToolCallPart(call: any): any {
  if (!call?.function) return toSDKPart({ type: 'tool-call', ...call });
  let args: unknown = call.function.arguments;
  if (typeof args === 'string') {
    try { args = JSON.parse(args || '{}'); } catch { /* keep the text the model wrote */ }
  }
  return { type: 'tool-call', toolCallId: call.id, toolName: call.function.name, args, input: args };
}

/**
 * Messages in the documented shape as ai 5+ model messages. System messages
 * move to `system`: ai 7 refuses them inside `messages`.
 */
export function toSDKPrompt(
  system: string | undefined,
  messages: readonly any[] | undefined,
  sdk: object
): { system?: unknown; messages?: any[]; allowSystemInMessages?: true } {
  if (!messages) return { system };
  const systemMessages: any[] = system ? [{ role: 'system', content: system }] : [];
  const toolNames = new Map<string, string>();
  const converted: any[] = [];

  for (const message of messages) {
    if (message.role === 'system') {
      if (message.content) systemMessages.push(message);
      continue;
    }
    const { toolCalls, toolCallId, name, ...rest } = message;
    let content = Array.isArray(message.content) ? message.content.map(toSDKPart) : message.content;

    if (message.role === 'assistant' && toolCalls?.length) {
      const said = Array.isArray(content) ? content : content ? [{ type: 'text', text: content }] : [];
      content = [...said, ...toolCalls.map(toToolCallPart)];
    }
    if (message.role === 'tool' && !Array.isArray(content)) {
      const result = { toolCallId, toolName: name ?? toolNames.get(toolCallId) ?? 'tool', result: content };
      content = [{ type: 'tool-result', ...result, output: toToolOutput(result) }];
    }
    if (message.role === 'assistant' && Array.isArray(content)) {
      for (const part of content) if (part?.type === 'tool-call') toolNames.set(part.toolCallId, part.toolName);
    }
    converted.push({ ...rest, content });
  }

  if (systemMessages.length === 0) return { system, messages: converted };
  // Provider options (cache marks, for example) only survive on message objects.
  if (systemMessages.some(message => message.providerOptions)) {
    // ai 4 and 5, the versions with `convertToCoreMessages`, take only text as `system`.
    return 'convertToCoreMessages' in sdk
      ? { messages: [...systemMessages, ...converted], allowSystemInMessages: true }
      : { system: systemMessages, messages: converted };
  }
  return { system: systemMessages.map(message => message.content).join('\n\n'), messages: converted };
}

// ---------------------------------------------------------------------------
// Output: usage, tool calls, steps
// ---------------------------------------------------------------------------

/** Token counts under the documented names; the SDK's own names stay available. */
export function fromSDKUsage(usage: any): { promptTokens: number; completionTokens: number; totalTokens: number } {
  const promptTokens = usage?.promptTokens ?? usage?.inputTokens ?? 0;
  const completionTokens = usage?.completionTokens ?? usage?.outputTokens ?? 0;
  return {
    ...usage,
    promptTokens,
    completionTokens,
    totalTokens: usage?.totalTokens ?? promptTokens + completionTokens,
  };
}

export const fromSDKToolCall = (call: any): any => ({ ...call, args: call.args ?? call.input });
/** ai 4 has `result`, later versions `output`. Chosen by presence: a tool may return null. */
export const fromSDKToolResult = (result: any): any =>
  ({ ...result, result: 'result' in result ? result.result : result.output });

/** A step with the documented fields. Everything else the SDK puts on it still works. */
export function fromSDKStep(step: any): any {
  const copy = Object.create(Object.getPrototypeOf(step), Object.getOwnPropertyDescriptors(step));
  const fields = {
    text: step.text ?? '',
    toolCalls: (step.toolCalls ?? []).map(fromSDKToolCall),
    toolResults: (step.toolResults ?? []).map(fromSDKToolResult),
    usage: fromSDKUsage(step.usage),
    finishReason: step.finishReason,
  };
  for (const [key, value] of Object.entries(fields)) {
    Object.defineProperty(copy, key, { value, enumerable: true, configurable: true, writable: true });
  }
  return copy;
}

/** A finished run (or the event given to `onFinish`), in the documented shape. */
export function fromSDKResult(result: any): any {
  const steps = (result.steps ?? []).map(fromSDKStep);
  // ai 7 lists the calls of every step here, ai 5 and 6 only the last step's.
  const collect = (key: 'toolCalls' | 'toolResults', convert: (item: any) => any) =>
    steps.length > 0 ? steps.flatMap((step: any) => step[key]) : (result[key] ?? []).map(convert);
  return {
    text: result.text ?? '',
    toolCalls: collect('toolCalls', fromSDKToolCall),
    toolResults: collect('toolResults', fromSDKToolResult),
    usage: fromSDKUsage(result.totalUsage ?? result.usage),
    finishReason: result.finishReason ?? 'stop',
    steps,
    responseMessages: result.responseMessages ?? result.response?.messages ?? [],
    warnings: result.warnings,
  };
}

// ---------------------------------------------------------------------------
// Output: streams
// ---------------------------------------------------------------------------

/** A stream part with the documented fields added to the SDK's own. */
export function fromSDKStreamPart(part: any): any {
  switch (part?.type) {
    case 'text-delta':
      return { ...part, textDelta: part.textDelta ?? part.text };
    case 'tool-call': {
      const { toolCallId, toolName, args } = fromSDKToolCall(part);
      return { ...part, args, toolCall: { toolCallId, toolName, args } };
    }
    case 'tool-result': {
      const { toolCallId, toolName, result } = fromSDKToolResult(part);
      return { ...part, result, toolResult: { toolCallId, toolName, result } };
    }
    case 'finish':
      return { ...part, usage: fromSDKUsage(part.totalUsage ?? part.usage) };
    default:
      return part;
  }
}

/**
 * Follows who still uses a stream result, and aborts `run` once nobody does.
 * `ai` keeps the model going when a loop over the answer is left.
 */
class StreamAudience {
  private readers = 0;
  private kept = false;
  constructor(private readonly run?: AbortLink) {}

  /** Something else needs the whole answer: `text`, `usage`, `consumeStream()`, ... */
  keep(): void { this.kept = true; }
  join(): void { this.readers++; }
  /** Asked again a moment later: `break` may be followed by `await result.text`. */
  leave(): void {
    this.readers--;
    setTimeout(() => {
      if (this.readers > 0 || this.kept) return;
      this.run?.abort();
      this.run?.unlink();
    }, 0);
  }

  /** The same stream (each piece through `map`), which also notices when its reader leaves. */
  watch(source: any, map: (piece: any) => any = piece => piece): any {
    if (typeof source?.getReader !== 'function') return source && this.watchIterable(source, map);
    let reader: ReadableStreamDefaultReader<any> | undefined;
    const open = () => {
      if (!reader) { reader = source.getReader(); this.join(); }
      return reader!;
    };
    const stream = new ReadableStream<any>({
      pull: async (controller) => {
        try {
          const { done, value } = await open().read();
          if (!done) return controller.enqueue(map(value));
          controller.close();
        } catch (error) {
          controller.error(error);
        }
        this.readers--;
        this.run?.unlink(); // over for every reader
      },
      cancel: (reason) => {
        // Not awaited: a branch of a shared stream only settles once the other branches do.
        open().cancel(reason).catch(() => {});
        this.leave();
      },
    }, { highWaterMark: 0 });
    // The built-in iterator waits for the next piece before it lets go; browsers may have none.
    const iterate = (): AsyncIterableIterator<any> => {
      const own = stream.getReader();
      return {
        next: () => own.read() as Promise<IteratorResult<any>>,
        return: async (value?: any) => { await own.cancel(); return { done: true, value }; },
        [Symbol.asyncIterator]() { return this; },
      };
    };
    return Object.assign(stream, { [Symbol.asyncIterator]: iterate });
  }

  private async *watchIterable(source: AsyncIterable<any>, map: (piece: any) => any): AsyncGenerator<any> {
    this.join();
    try {
      for await (const piece of source) yield map(piece);
    } finally {
      this.leave();
    }
  }

  /** A `Response` made from the stream; `ai` may also hand a copy to `consumeSseStream`. */
  respond(make: (...args: any[]) => Response): (...args: any[]) => Response {
    return (...args) => {
      if (args[0]?.consumeSseStream) this.keep();
      const response = make(...args);
      return response.body ? new Response(this.watch(response.body), response) : response;
    };
  }

  /** The Node.js counterpart of {@link respond}. */
  pipe(write: (...args: any[]) => unknown): (...args: any[]) => unknown {
    return (response, ...rest) => {
      if (typeof response?.on === 'function') {
        this.join();
        response.on('close', () => this.leave());
      } else this.keep();
      return write(response, ...rest);
    };
  }
}

/**
 * A live stream result with the documented members on top of the SDK's own.
 * Members are read on first use: in ai 5+ reading one starts the stream.
 * `run` is aborted when the reader leaves before the end and nothing else uses the result.
 */
export function fromSDKStream(raw: any, run?: AbortLink): any {
  const audience = new StreamAudience(run);
  const steps = () => Promise.resolve(raw.steps).then(list => (list ?? []).map(fromSDKStep));
  const list = async (key: 'toolCalls' | 'toolResults', convert: (item: any) => any) =>
    raw.steps ? (await steps()).flatMap((step: any) => step[key]) : ((await raw[key]) ?? []).map(convert);
  const respond = (method: any) => method && audience.respond(method.bind(raw));
  const pipe = (method: any) => method && audience.pipe(method.bind(raw));
  // `toDataStreamResponse` was replaced by the UI message stream in ai 5.
  const members: Record<string, () => unknown> = {
    textStream: () => audience.watch(raw.textStream),
    fullStream: () => audience.watch(raw.fullStream, fromSDKStreamPart),
    toolCalls: () => list('toolCalls', fromSDKToolCall),
    toolResults: () => list('toolResults', fromSDKToolResult),
    usage: () => Promise.resolve(raw.totalUsage ?? raw.usage).then(fromSDKUsage),
    steps,
    responseMessages: () => raw.responseMessages
      ?? Promise.resolve(raw.response).then(response => response?.messages ?? []),
    toDataStreamResponse: () => respond(raw.toDataStreamResponse ?? raw.toUIMessageStreamResponse),
    toUIMessageStreamResponse: () => respond(raw.toUIMessageStreamResponse),
    toTextStreamResponse: () => respond(raw.toTextStreamResponse),
    pipeDataStreamToResponse: () => pipe(raw.pipeDataStreamToResponse ?? raw.pipeUIMessageStreamToResponse),
    pipeUIMessageStreamToResponse: () => pipe(raw.pipeUIMessageStreamToResponse),
    pipeTextStreamToResponse: () => pipe(raw.pipeTextStreamToResponse),
  };
  return new Proxy(raw, {
    get(target, key) {
      const own = typeof key === 'string' && Object.prototype.hasOwnProperty.call(members, key);
      const value = own ? members[key as string]() : Reflect.get(target, key, target);
      if (typeof value === 'function') {
        return own ? value : (...args: unknown[]) => { audience.keep(); return value.apply(target, args); };
      }
      if (typeof value?.then === 'function') audience.keep();
      return !own && typeof value?.getReader === 'function' ? audience.watch(value) : value;
    },
  });
}
