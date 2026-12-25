/**
 * A scriptable model double, so an agent can be tested offline.
 *
 * Python parity: `praisonaiagents.model_harness.scripted`
 * (`ScriptedModel`, `ScriptExhausted`).
 *
 * ```ts
 * const model = new ScriptedModel(['Refunded order A1.']);
 * const agent = new Agent({ instructions: 'Support bot.', llm: model });
 *
 * expect(await agent.chat('refund order A1')).toBe('Refunded order A1.');
 * expect(model.requestCount).toBe(1);
 * expect(model.requests[0].prompt).toBe('refund order A1');
 * model.assertComplete();
 * ```
 *
 * A tool call, then the answer:
 *
 * ```ts
 * new ScriptedModel([ScriptedModel.toolCall('refund', { orderId: 'A1' }), 'Refunded.']);
 * ```
 *
 * Like the Python version, this subclasses the real {@link BaseLLM} and
 * replaces only the provider-facing methods, so prompt assembly, options
 * handling and the response shape all run production code. The double cannot
 * drift from the real client, because it *is* the real client with its network
 * boundary swapped out.
 */
import { readObject } from '../llm/answer-outcome';
import { BaseLLM, type LLMConfig, type LLMResponse, type LLMGenerateOptions } from '../llm';
import type {
  LLMProvider,
  Message,
  ToolCall,
  TokenUsage,
  GenerateTextOptions,
  GenerateTextResult,
  StreamTextOptions,
  StreamChunk,
  GenerateObjectOptions,
  GenerateObjectResult,
} from '../llm/providers/types';

/** Thrown when the script runs out of replies. */
export class ScriptExhausted extends Error {
  constructor(consumed: number, prompt: string) {
    super(
      `ScriptedModel ran out of replies after ${consumed}: the agent asked for another ` +
        `completion (prompt: ${JSON.stringify(prompt.slice(0, 120))}). Add a reply to the ` +
        `script, or assert that the agent stops earlier.`
    );
    this.name = 'ScriptExhausted';
  }
}

/** One request the agent actually sent, recorded for assertions. */
export interface RecordedRequest {
  /** The last user message. */
  prompt: string;
  systemPrompt?: string;
  /** The options of a direct `generate()` or `generateStream()` call. */
  options?: LLMGenerateOptions;
  /** The whole conversation as sent, system message first. */
  messages: Message[];
  /** Names of the tools offered to the model. */
  toolNames: string[];
  /** The tool results (`role: 'tool'`) in the conversation. */
  toolResults: Message[];
  /** Everything else that was sent: `temperature`, `toolChoice`, `schema`, ... */
  params: Record<string, unknown>;
  /** What the script answered; tool calls carry the ids they were sent with. */
  reply?: ScriptedReply;
}

/** One tool call the model should ask for. */
export interface ScriptedToolCall {
  name: string;
  /** An object is sent as JSON; a string is sent as it is, for example to script bad JSON. */
  arguments?: Record<string, unknown> | string;
  /** Generated when omitted. */
  id?: string;
}

/** One full reply, for more than a text or a tool call. */
export interface ScriptedReply {
  text?: string;
  toolCalls?: ScriptedToolCall[];
  /** Default: `tool_calls` when there are any, otherwise `stop`. */
  finishReason?: GenerateTextResult['finishReason'];
  usage?: Partial<TokenUsage>;
}

/** What a script entry may hold: a text, a tool call, several at once, a full reply, or an error to throw. */
export type ScriptedAnswer = string | ScriptedToolCall | ScriptedToolCall[] | ScriptedReply | Error;

/** A scripted reply, or a function of the request that returns one. */
export type ScriptEntry = ScriptedAnswer | ((request: RecordedRequest) => ScriptedAnswer | Promise<ScriptedAnswer>);

const isToolCall = (value: unknown): value is ScriptedToolCall =>
  typeof (value as ScriptedToolCall | null)?.name === 'string';

const REPLY_KEYS = ['text', 'toolCalls', 'finishReason', 'usage'];

function toReply(answer: ScriptedAnswer, position: number): ScriptedReply {
  if (answer instanceof Error) throw answer;
  if (typeof answer === 'string') return { text: answer };
  if (isToolCall(answer)) return { toolCalls: [answer] };
  if (Array.isArray(answer) && answer.length > 0 && answer.every(isToolCall)) return { toolCalls: answer };
  if (answer && !Array.isArray(answer) && REPLY_KEYS.some((key) => key in answer)) return answer;
  throw new TypeError(
    `ScriptedModel: entry ${position} is not a reply. Use a text, ScriptedModel.toolCall(name, args), ` +
      `a list of tool calls, { text, toolCalls, finishReason, usage }, an Error, or a function that returns one of them.`
  );
}

const textOf = (message: Message | undefined): string | undefined => {
  if (!message) return undefined;
  return typeof message.content === 'string' ? message.content : JSON.stringify(message.content);
};

export class ScriptedModel extends BaseLLM implements LLMProvider {
  private readonly script: ScriptEntry[];
  private cursor = 0;
  private calls = 0;
  /** Requests that came after the last scripted reply. */
  private unanswered = 0;
  /** Every request the agent sent, in order. */
  readonly requests: RecordedRequest[] = [];

  constructor(script: ScriptEntry[], config: Partial<LLMConfig> = {}) {
    super({ model: config.model ?? 'scripted/test-model', ...config } as LLMConfig);
    this.script = [];
    this.extend(...script);
  }

  /** Script a turn in which the model calls a tool. For several at once, put them in a list. */
  static toolCall(name: string, args: ScriptedToolCall['arguments'] = {}, options: { id?: string } = {}): ScriptedToolCall {
    return { name, arguments: args, ...options };
  }

  /** How many completions the agent asked for. */
  get requestCount(): number {
    return this.requests.length;
  }

  /** Replies left unconsumed. */
  get remaining(): number {
    return Math.max(0, this.script.length - this.cursor);
  }

  /**
   * Throw unless the agent used the script exactly: no reply is left, and no
   * request came after the last one (code that handles model errors can hide
   * the {@link ScriptExhausted} of such a request).
   */
  assertComplete(): void {
    if (this.unanswered > 0) {
      throw new Error(
        `ScriptedModel: the agent sent ${this.requestCount} requests but the script holds only ${this.script.length} replies.`
      );
    }
    if (this.remaining > 0) {
      throw new Error(
        `ScriptedModel: ${this.remaining} of ${this.script.length} scripted replies were not used; ` +
          `the agent stopped after ${this.requestCount} request${this.requestCount === 1 ? '' : 's'}.`
      );
    }
  }

  /** Rewind so the same instance can drive another run. */
  reset(): void {
    this.cursor = 0;
    this.calls = 0;
    this.unanswered = 0;
    this.requests.length = 0;
  }

  /** Append more replies to the script. */
  extend(...entries: ScriptEntry[]): void {
    entries.forEach((entry, i) => {
      // A typo should fail here, not several turns later.
      if (typeof entry !== 'function' && !(entry instanceof Error)) toReply(entry, this.script.length + i + 1);
    });
    this.script.push(...entries);
  }

  /** Record the request and answer it from the script. */
  private async next(
    { messages, ...params }: { messages: readonly unknown[] } & Record<string, unknown>,
    options?: LLMGenerateOptions
  ): Promise<Pick<ScriptedReply, 'finishReason' | 'usage'> & { text: string; toolCalls?: ToolCall[] }> {
    // Copied: the agent keeps adding to the list it sent.
    const sent = [...messages] as Message[];
    const request: RecordedRequest = {
      prompt: textOf([...sent].reverse().find((m) => m?.role === 'user')) ?? '',
      systemPrompt: textOf(sent.find((m) => m?.role === 'system')),
      ...(options ? { options } : {}),
      messages: sent,
      toolNames: ((params.tools ?? []) as any[]).map((tool) => tool?.function?.name ?? tool?.name),
      toolResults: sent.filter((m) => m?.role === 'tool'),
      params,
    };
    this.requests.push(request);
    if (this.cursor >= this.script.length) {
      // Fail loudly rather than inventing a reply or hanging: a short script is
      // a test bug, and a silent default would make the assertion meaningless.
      this.unanswered++;
      throw new ScriptExhausted(this.cursor, request.prompt);
    }
    const position = ++this.cursor;
    const entry = this.script[position - 1];
    const reply = toReply(typeof entry === 'function' ? await entry(request) : entry, position);
    const toolCalls = reply.toolCalls?.map((call) => ({ ...call, id: call.id ?? `scripted_tool_${++this.calls}` }));
    request.reply = { ...reply, ...(toolCalls ? { toolCalls } : {}) };
    return {
      finishReason: reply.finishReason,
      usage: reply.usage,
      text: reply.text ?? '',
      toolCalls: toolCalls?.length ? toolCalls.map(({ id, name, arguments: args = {} }) => ({
        id,
        type: 'function' as const,
        function: { name, arguments: typeof args === 'string' ? args : JSON.stringify(args) },
      })) : undefined,
    };
  }

  /** The conversation of a direct call, which has no history. */
  private static direct(prompt: string, options?: LLMGenerateOptions): { messages: Message[] } {
    const system: Message[] = options?.systemPrompt ? [{ role: 'system', content: options.systemPrompt }] : [];
    return { messages: [...system, { role: 'user', content: prompt }] };
  }

  async generate(prompt: string, options?: LLMGenerateOptions): Promise<LLMResponse> {
    // The real tool loop, which asks completion() below.
    if (options?.tools?.length) return super.generate(prompt, options);
    const { text } = await this.next(ScriptedModel.direct(prompt, options), options);
    return { text, metadata: { scripted: true, model: this.config.model } };
  }

  async *generateStream(
    prompt: string,
    options?: LLMGenerateOptions
  ): AsyncGenerator<string, void, unknown> {
    yield (await this.next(ScriptedModel.direct(prompt, options), options)).text;
  }

  /** What `generateWithTools()` asks for each step: a chat completion, here from the script. */
  protected async completion(body: Record<string, unknown>): Promise<any> {
    const { text, toolCalls, finishReason, usage } = await this.next(body as { messages: unknown[] });
    const { promptTokens, completionTokens, totalTokens } = fullUsage(usage);
    return {
      model: this.config.model,
      choices: [{
        message: { role: 'assistant', content: text, ...(toolCalls ? { tool_calls: toolCalls } : {}) },
        finish_reason: finishReason ?? (toolCalls ? 'tool_calls' : 'stop'),
      }],
      usage: { prompt_tokens: promptTokens, completion_tokens: completionTokens, total_tokens: totalTokens },
    };
  }

  // -------------------------------------------------------------------------
  // LLMProvider: what Agent actually drives (via getBackend()). Implementing
  // both surfaces means the same double works for a direct model call and for
  // a full agent run.
  // -------------------------------------------------------------------------

  readonly providerId = 'scripted';

  get modelId(): string {
    return this.config.model ?? 'scripted/test-model';
  }

  async generateText(options: GenerateTextOptions): Promise<GenerateTextResult> {
    const { text, toolCalls, finishReason, usage } = await this.next({ ...options });
    return {
      text,
      ...(toolCalls ? { toolCalls } : {}),
      usage: fullUsage(usage),
      finishReason: finishReason ?? (toolCalls ? 'tool_calls' : 'stop'),
    };
  }

  async streamText(options: StreamTextOptions): Promise<AsyncIterable<StreamChunk>> {
    const { text, toolCalls, usage, finishReason } = await this.generateText(options);
    if (text) options.onToken?.(text);
    toolCalls?.forEach((call) => options.onToolCall?.(call));
    async function* chunks(): AsyncGenerator<StreamChunk> {
      if (text) yield { text };
      yield { ...(toolCalls ? { toolCalls } : {}), usage, finishReason };
    }
    return chunks();
  }

  async generateObject<T = any>(options: GenerateObjectOptions<T>): Promise<GenerateObjectResult<T>> {
    const { text, usage, finishReason } = await this.next({ ...options });
    return { object: readObject<T>(text, finishReason === 'length'), usage: fullUsage(usage) };
  }
}

function fullUsage({ promptTokens = 0, completionTokens = 0, totalTokens }: Partial<TokenUsage> = {}): TokenUsage {
  return { promptTokens, completionTokens, totalTokens: totalTokens ?? promptTokens + completionTokens };
}
