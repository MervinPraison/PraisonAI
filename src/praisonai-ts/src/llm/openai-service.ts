import { buildOpenAIClientOptions, getEnv, resolveOpenAIApiKey, isOpenAIHost } from './openaiClientOptions';
import { nestedDefinition } from '../tools/tool-definition';
import { Logger } from '../utils/logger';
import { logErrorOnce } from '../utils/log-once';
import { setHidden } from '../utils/hidden';
import { checkModelRequest } from '../model-harness/guard';
import { cancelledOr, ModelAnswerError, readUntilFinished, refusedError, spokenText, tokenLimitError } from './answer-outcome';
import { worthRetrying } from './retry';
import { askedOf, OpenAIFetchClient, type ChatClient, type OpenAIApi } from './openai-fetch';
import { nameModel } from './model-error';
import { LLMError } from '../errors-base';
import { createChat } from './chat-request';
import { unwrappedText, withObjectRoot } from '../schema/object-root';
import { activeTracer } from '../trace/active';
import { ToolCallCollector } from './tool-call-collector';
import { openAIToolCalls } from './tool-arguments';
import { toOpenAIContent } from './providers/image-parts';
import type { ChatCompletionTool, ChatCompletionToolChoiceOption, ChatCompletionMessageParam, ChatCompletionReasoningEffort } from 'openai/resources/chat/completions';

// The API-key check lives in getOpenAIClient(), where the client is actually
// created — importing the package must not throw for users of non-OpenAI
// providers (anthropic/..., google/...) who never touch the OpenAI path.

export interface LLMResponse {
    content: string;
    role: string;
    tool_calls?: Array<{
        id: string;
        type: string;
        function: {
            name: string;
            arguments: string;
        };
    }>;
    /** The provider's finish reason. `length` means `content` was cut at the token limit. */
    finishReason?: string;
    /** The tokens of this call, when the server reports them. */
    usage?: unknown;
}

// Using OpenAI's types for compatibility
type ChatRole = 'system' | 'user' | 'assistant' | 'tool';

// Our internal message format, compatible with OpenAI's API
interface ChatMessage {
    role: ChatRole;
    content: string | null;
    tool_call_id?: string;
    tool_calls?: Array<{
        id: string;
        type: string;
        function: {
            name: string;
            arguments: string;
        };
    }>;
}

// Convert our ChatMessage to OpenAI's ChatCompletionMessageParam
function convertToOpenAIMessage(message: ChatMessage): ChatCompletionMessageParam {
    // Basic conversion for common message types
    if (message.role === 'system' || message.role === 'user' || message.role === 'assistant') {
        const converted: ChatMessage = { role: message.role, content: toOpenAIContent(message.content) || '' };
        if (message.tool_calls) converted.tool_calls = openAIToolCalls(message.tool_calls);
        return converted as ChatCompletionMessageParam;
    }
    
    // Handle tool messages
    if (message.role === 'tool') {
        return {
            role: 'tool',
            content: message.content || '',
            tool_call_id: message.tool_call_id || ''
        } as ChatCompletionMessageParam;
    }
    
    // Default fallback
    return {
        role: 'user',
        content: message.content || ''
    };
}

function promptMessages(prompt: string, systemPrompt: string): ChatMessage[] {
    return [
        ...(systemPrompt ? [{ role: 'system' as const, content: systemPrompt }] : []),
        { role: 'user', content: prompt }
    ];
}

// Convert custom tool format to OpenAI's ChatCompletionTool format
function convertToOpenAITool(given: any): ChatCompletionTool {
    const tool: any = nestedDefinition(given);
    // If it's already in the correct format, return it
    if (tool.type === 'function' && typeof tool.type === 'string') {
        // Ensure the function name is valid
        if (!tool.function) throw new TypeError('A tool has no name: write { type: "function", function: { name, description, parameters } }.');
        if (!tool.function.name || tool.function.name.trim() === '') {
            tool.function.name = `function_${Math.random().toString(36).substring(2, 9)}`;
        }
        return tool as ChatCompletionTool;
    }
    
    // Generate a valid function name if none is provided
    const functionName = tool.function?.name && tool.function.name.trim() !== '' 
        ? tool.function.name 
        : `function_${Math.random().toString(36).substring(2, 9)}`;
    
    // Otherwise, try to convert it
    return {
        type: 'function',
        function: {
            name: functionName,
            description: tool.function?.description || `Function ${functionName}`,
            parameters: tool.function?.parameters || {}
        }
    };
}

/** response_format payload for Chat Completions (json_schema / json_object). */
export type ResponseFormat =
    | { type: 'json_object' }
    | { type: 'json_schema'; json_schema: { name: string; schema: Record<string, any>; strict?: boolean } };

/**
 * Per-service credential/transport options. Mirrors Python's per-agent
 * `api_key` / `base_url` so callers can pass credentials without relying on
 * process env, and can inject a custom `fetch` for browser-like runtimes.
 */
export interface OpenAIServiceOptions {
    apiKey?: string;
    baseURL?: string;
    /** The API to use: see `LLMConfig.api`. */
    api?: OpenAIApi;
    fetch?: typeof fetch;
    dangerouslyAllowBrowser?: boolean;
    /** Tries after a failed one (default 2); 0 when the caller retries. */
    maxRetries?: number;
    /**
     * Receives each call's provider `usage`. When set, streamed requests also
     * ask for usage (`stream_options.include_usage`).
     */
    onUsage?: (usage: unknown) => void;
    /** Called before each request is made. What it throws refuses the request. */
    beforeRequest?: () => void;
    /** Called after an answer for which the server did not report its tokens, also one that broke off. */
    onUncounted?: (model: string) => void;
    /** Warn when a server cannot count its streamed answers, as a spending cap then misses them. */
    warnUncounted?: boolean;
    /**
     * Receives each call's finish reason (`stop`, `length`, `tool_calls`,
     * `content_filter`, ...), for the calls that return only text.
     */
    onFinish?: (finishReason: string) => void;
}

export const DEFAULT_OPENAI_SERVICE_MODEL = 'gpt-6-luna';

const LUNA_MODEL_RE = /^gpt-6-luna(?:$|-)/i;
const REASONING_FAMILY_RE = /^(gpt-5|gpt-6|o1|o3|o4)(?:$|[.-])/i;

function bareOpenAIModel(model: string): string {
    return model.split('/').pop() ?? model;
}

/**
 * OpenAI models that take tools on Chat Completions only with
 * `reasoning_effort: "none"`. The later ones do not take them there at all: see
 * `toolsNeedResponses`.
 *
 * Checked 24 December 2026 against:
 * - https://developers.openai.com/api/docs/models/<id>
 * - https://developers.openai.com/api/docs/guides/migrate-to-responses
 *   ("Starting with GPT-5.4, Chat Completions does not support tool calling
 *   with `reasoning_effort` values other than `none`.")
 * - https://learn.microsoft.com/azure/foundry/openai/how-to/reasoning
 *   ("Tool calling with reasoning models": what each model does when the effort
 *   is not sent).
 *
 * GPT-5.4 to 5.6 are left out: with no effort sent, GPT-5.4 defaults to `none`,
 * and GPT-5.6 takes the tools and still reasons, which `none` would switch off.
 * Should a server refuse them, `createChat` sends the request again with `none`.
 */
const TOOLS_WITHOUT_REASONING_RE = /^gpt-6-(?:sol|luna)(?:-\d{4}-\d{2}-\d{2})?$/i;

export function openaiSamplingParams(
    model: string,
    temperature: number | undefined,
    hasTools = false,
    hasCustomSampling = false,
    baseURL?: string
): {
    temperature?: number;
    reasoning_effort?: ChatCompletionReasoningEffort;
} {
    const bare = bareOpenAIModel(model);
    const customTemperature = temperature !== undefined;
    // Chat Completions only supports tools and custom sampling on Luna
    // at reasoning effort "none". The installed SDK predates that value.
    if (LUNA_MODEL_RE.test(bare)) {
        if (hasTools || customTemperature || hasCustomSampling) {
            return {
                reasoning_effort: 'none' as ChatCompletionReasoningEffort,
                ...(customTemperature ? { temperature } : {}),
            };
        }
        return {};
    }
    if (REASONING_FAMILY_RE.test(bare)) {
        // A gateway may serve the model through the Responses API, where it can
        // reason and use tools. One that cannot gets "none" from createChat.
        return hasTools && TOOLS_WITHOUT_REASONING_RE.test(bare) && (!baseURL || isOpenAIHost(baseURL))
            ? { reasoning_effort: 'none' as ChatCompletionReasoningEffort }
            : {};
    }
    return customTemperature ? { temperature } : {};
}

export function openaiTokenLimitParam(
    model: string,
    maxTokens?: number
): { max_tokens?: number; max_completion_tokens?: number } {
    if (maxTokens === undefined) return {};
    return REASONING_FAMILY_RE.test(bareOpenAIModel(model))
        ? { max_completion_tokens: maxTokens }
        : { max_tokens: maxTokens };
}

export function isUnverifiedStreamError(err: unknown): boolean {
    const seen = new Set<unknown>();
    let cur: unknown = err;
    while (cur != null && !seen.has(cur)) {
        seen.add(cur);
        const rec = typeof cur === 'object' ? (cur as Record<string, unknown>) : null;
        const nested = rec && typeof rec.error === 'object' && rec.error !== null
            ? (rec.error as Record<string, unknown>).message
            : undefined;
        const msg = `${cur instanceof Error ? cur.message : rec && 'message' in rec ? String(rec.message) : String(cur)} ${nested ? String(nested) : ''}`.toLowerCase();
        if (
            msg.includes('must be verified to stream') ||
            (msg.includes('organization') && msg.includes('verified') && msg.includes('stream'))
        ) {
            return true;
        }
        cur = rec && 'cause' in rec ? rec.cause : undefined;
    }
    return false;
}

/** Whether a server cannot stream, as some cannot for an answer with a schema: it says so, or did not send a stream. Not a server that is down. */
const refusesToStream = (err: any): boolean =>
    !(err instanceof ModelAnswerError) && [undefined, 400, 404, 405, 415, 422, 501].includes(err?.status) && /\bstream(ing|ed|s)?\b/i.test(`${JSON.stringify(err?.error ?? '')} ${err?.message}`);

/** Whether a stream that had begun failed in a way that a request without one is repeated for. */
const brokeOff = (err: any): boolean => (err instanceof ModelAnswerError ? err.code === 'INCOMPLETE' : worthRetrying(err));

export async function warnUnverifiedStreamFallback(model: string, warned: Set<string>): Promise<void> {
    if (warned.has(model)) return;
    warned.add(model);
    await Logger.warn(
        `OpenAI organization is not verified for streaming on ${model}; falling back to non-streaming response. ` +
        `To enable streaming, verify at https://platform.openai.com/settings/organization/general`
    );
}

/**
 * What rejected `stream_options`, so that later streams skip it: a server by its
 * base URL. OpenAI itself accepts it, so there it was the caller's own `fetch`,
 * and only that client is remembered.
 */
const REFUSES_STREAM_USAGE = new Set<unknown>();
const CLIENTS_REFUSING_STREAM_USAGE = new WeakSet<ChatClient>();

/**
 * Whether a server may have refused a request because of `stream_options`: it
 * says so, or answers without the usual `error` field, as vLLM before 0.4.3 and
 * FastAPI servers do.
 */
function mayRefuseStreamUsage(err: any): boolean {
    if (err?.status !== 400 && err?.status !== 422) return false;
    return !err.error || /stream_options|include_usage/i.test(`${JSON.stringify(err.error)} ${err.message}`);
}

/**
 * Open a chat stream that reports its token usage. Some OpenAI-compatible
 * servers reject `stream_options`; then stream without it (`counted: false`).
 */
export async function openCountedStream(
    client: ChatClient, params: Record<string, any>, options: { signal?: AbortSignal; maxRetries?: number }
): Promise<{ stream: AsyncIterable<any>; counted: boolean }> {
    const [refused, key]: [Pick<Set<unknown>, 'has' | 'add'>, unknown] = isOpenAIHost(client.baseURL)
        ? [CLIENTS_REFUSING_STREAM_USAGE as any, client] : [REFUSES_STREAM_USAGE, client.baseURL];
    if (!refused.has(key)) {
        try {
            const stream = await createChat(client, { ...params, stream_options: { include_usage: true }, stream: true }, options);
            return { stream, counted: true };
        } catch (err) {
            if (!mayRefuseStreamUsage(err)) throw err;
        }
    }
    const stream = await createChat(client, { ...params, stream: true }, options);
    refused.add(key);
    return { stream, counted: false };
}

/** What a public method of {@link OpenAIService} asks for. */
interface ChatCall {
    messages: ChatMessage[];
    temperature?: number;
    tools?: ChatCompletionTool[];
    tool_choice?: ChatCompletionToolChoiceOption;
    responseFormat?: ResponseFormat;
    signal?: AbortSignal;
    /** Set: the answer is streamed, and its text goes here. */
    onToken?: (token: string) => void;
    /** Called for each piece of a streamed tool call, with the call as it is so far. */
    onToolCall?: (toolCall: any) => void;
    onFinish?: (finishReason: string) => void;
    onUsage?: (usage: unknown) => void;
    /** From `generateText`: only for the words on the screen. */
    onePrompt?: boolean;
}

export class OpenAIService {
    private model: string;
    private client: ChatClient | null = null;
    private options!: OpenAIServiceOptions;
    private unverifiedStreamWarned = new Set<string>();

    constructor(model: string = DEFAULT_OPENAI_SERVICE_MODEL, options: OpenAIServiceOptions = {}) {
        this.model = model;
        setHidden(this, { options });
        Logger.debug(`OpenAIService initialized with model: ${model}`);
    }

    /** Whether the requests go to OpenAI itself, not to a server that speaks its protocol. */
    get isOpenAI(): boolean {
        const address = this.options.baseURL || getEnv('OPENAI_BASE_URL')?.trim();
        return !address || isOpenAIHost(address);
    }

    // Lazy initialization of client
    private async getClient(): Promise<ChatClient> {
        if (!this.client) {
            const { baseURL, api, fetch, dangerouslyAllowBrowser } = this.options;
            const apiKey = resolveOpenAIApiKey(this.options.apiKey, baseURL || undefined);
            if (apiKey === undefined) throw new Error('OPENAI_API_KEY not found in environment variables. Set it, or pass `apiKey`.');
            this.client = new OpenAIFetchClient(buildOpenAIClientOptions(
                { apiKey, baseURL: baseURL || undefined, api },
                { fetch, dangerouslyAllowBrowser }
            ));
        }
        return this.client;
    }

    private reportUsage(usage: unknown, onUsage?: (usage: unknown) => void): void {
        if (!usage) return this.options.onUncounted?.(this.model);
        onUsage?.(usage);
        this.options.onUsage?.(usage);
    }

    private reportFinish(finishReason: string | null | undefined, onFinish = this.options.onFinish): void {
        if (!finishReason) return;
        if (onFinish) onFinish(finishReason);
        else if (finishReason === 'length') void Logger.warn(`${this.model}: the answer was cut at the token limit`);
    }

    private uncountedWarned = false;
    /** The server has refused to stream an answer that has a schema. */
    private structuredOnlyWhole = false;

    /** Open a chat stream, asking for its usage only when a budget or a trace needs it. */
    private async createChatStream(client: ChatClient, params: any, signal?: AbortSignal): Promise<any> {
        const options = { signal, maxRetries: this.options.maxRetries };
        if (!this.options.onUsage && !activeTracer()) return createChat(client, { ...params, stream: true }, options);
        const { stream, counted } = await openCountedStream(client, params, options);
        if (!counted && this.options.warnUncounted && !this.uncountedWarned) {
            this.uncountedWarned = true;
            void Logger.warn(`${this.model}: the server does not accept stream_options, so its streamed answers are not counted toward maxBudget. Set stream: false to count them`);
        }
        return stream;
    }

    private samplingParams(temperature: number | undefined, hasTools = false): {
        temperature?: number;
        reasoning_effort?: ChatCompletionReasoningEffort;
    } {
        return openaiSamplingParams(this.model, temperature, hasTools && this.options.api !== 'responses', false, this.client?.baseURL);
    }

    /**
     * Every request of this class. `failed` names the call in the log, and `read`
     * makes the result of the public method; what it throws is logged as well.
     */
    private async request<T>(call: ChatCall, failed: string, read: (answer: LLMResponse) => T): Promise<T> {
        const streaming = Boolean(call.onToken);
        this.options.beforeRequest?.();
        try {
            // Before the first await: after it, the stack no longer leads to the code that asked, which a blocked request names.
            checkModelRequest(this.model);
            if (streaming) {
                if (Logger.debugging) await Logger.debug('Starting chat stream...', { model: this.model, messageCount: call.messages.length });
            } else if (!Logger.silent) await Logger.startSpinner(call.onePrompt ? 'Generating text with OpenAI...' : 'Generating chat response...');
            const answer = await this.ask(call);
            const result = read(answer);
            if (!streaming && Logger.mayHaveSpinner) await Logger.stopSpinner(true);
            if (answer.tool_calls && Logger.debugging) await Logger.debug('Tool calls detected', { tool_calls: answer.tool_calls });
            if (streaming) {
                if (Logger.debugging) await Logger.debug('Chat stream completed');
            } else if (!Logger.silent) await Logger.section(call.onePrompt ? 'Generated Response' : 'Chat Response', answer.content);
            return result;
        } catch (error) {
            if (!streaming) await Logger.stopSpinner(false);
            const failure = nameModel(cancelledOr(error, call.signal), askedOf(this.client?.baseURL ?? '', this.model));
            await logErrorOnce(failed, failure, call.signal);
            throw failure;
        }
    }

    private async ask(call: ChatCall): Promise<LLMResponse> {
        const { signal, onToken, onToolCall, onFinish } = call;
        const messages = call.messages.map(convertToOpenAIMessage);
        const tools = call.tools?.map(convertToOpenAITool);
        const client = this.client ?? await this.getClient();
        let format = call.responseFormat;
        let wrapped = false;
        // The pieces of a streamed answer still have the wrapper around them; the answer that is returned has not.
        if (format?.type === 'json_schema') {
            const root = withObjectRoot(format.json_schema.schema);
            ({ wrapped } = root);
            if (wrapped) format = { ...format, json_schema: { ...format.json_schema, schema: root.schema } };
        }
        const params = {
            model: this.model,
            ...this.samplingParams(call.temperature, Boolean(tools?.length)),
            messages,
            tools,
            tool_choice: call.tool_choice,
            ...(format ? { response_format: format } : {})
        };

        let stream: AsyncIterable<any> | undefined;
        if (onToken && !(format && this.structuredOnlyWhole)) {
            try {
                stream = await this.createChatStream(client, params, signal);
                const answer = await this.readStream(stream!, call);
                return wrapped ? { ...answer, content: unwrappedText(answer.content) } : answer;
            } catch (error) {
                if (!stream && isUnverifiedStreamError(error)) await warnUnverifiedStreamFallback(this.model, this.unverifiedStreamWarned);
                else if (!format || signal?.aborted) throw error;
                else if (refusesToStream(error)) this.structuredOnlyWhole = true;
                // Half of such an answer is of no use to anybody, so it is asked for again, as it would be without a stream.
                else if (!stream || this.options.maxRetries === 0 || !brokeOff(error)) throw error;

                // The stream may have reported enough usage to block this separate request.
                this.options.beforeRequest?.();
            }
        }

        const completion = await createChat(client, onToken ? { ...params, stream: false } : params, { signal, maxRetries: this.options.maxRetries });
        const { usage } = completion;
        this.reportUsage(usage, call.onUsage);
        const { message, finish_reason } = completion.choices?.[0] ?? {};
        // Words of refusal are an answer, but not one that a schema can check.
        const finishReason = message?.refusal && call.responseFormat ? 'content_filter' : finish_reason;
        this.reportFinish(finishReason, onFinish);
        if (!message && !onToken) throw new LLMError('No response from OpenAI');
        const content = wrapped ? unwrappedText(spokenText(message)) : spokenText(message);
        // After a stream that broke off, its pieces and this one do not fit together.
        if (content && !stream) onToken?.(content);
        if (onToolCall) for (const toolCall of message?.tool_calls ?? []) onToolCall(toolCall);
        return {
            content,
            role: message?.role || 'assistant',
            ...(finishReason ? { finishReason } : {}),
            ...(usage ? { usage } : {}),
            ...(message?.tool_calls?.length ? { tool_calls: message.tool_calls } : {})
        };
    }

    /** The answer of a stream, once it is finished; rejects if the stream stops before that. */
    private async readStream(stream: AsyncIterable<any>, { signal, onToken, onToolCall, onFinish, onUsage, responseFormat }: ChatCall): Promise<LLMResponse> {
        let content = '';
        let refused = false;
        let finishReason: string | undefined;
        // A server may repeat the usage as it grows: the last one is the call's.
        let usage: unknown;
        let answered = false;
        const toolCalls = new ToolCallCollector();
        await readUntilFinished(stream, (chunk) => {
            answered = true;
            usage = chunk.usage ?? usage;
            const choice = chunk.choices?.[0];
            refused ||= Boolean(choice?.delta?.refusal);
            // As in `ask()`: words of refusal are no answer that a schema can check.
            const finished = choice?.finish_reason && (refused && responseFormat ? 'content_filter' : choice.finish_reason);
            if (finished) {
                finishReason = finished;
                this.reportFinish(finished, onFinish);
            }
            const text = spokenText(choice?.delta);
            if (text) {
                content += text;
                onToken!(text);
            }
            for (const piece of choice?.delta?.tool_calls ?? []) {
                const toolCall = toolCalls.add(piece);
                onToolCall?.(toolCall);
            }
            return { text, finished };
        }, signal, () => answered && this.reportUsage(usage, onUsage));
        const collected = toolCalls.list();
        return {
            content,
            role: 'assistant',
            ...(finishReason ? { finishReason } : {}),
            ...(usage ? { usage } : {}),
            ...(collected.length > 0 ? { tool_calls: collected } : {})
        };
    }

    async generateText(
        prompt: string,
        systemPrompt: string = '',
        temperature?: number,
        tools?: ChatCompletionTool[],
        tool_choice?: ChatCompletionToolChoiceOption,
        responseFormat?: ResponseFormat,
        signal?: AbortSignal,
        onFinish?: (finishReason: string) => void
    ): Promise<string> {
        const messages = promptMessages(prompt, systemPrompt);
        return this.request({ messages, temperature, tools, tool_choice, responseFormat, signal, onFinish, onePrompt: true }, 'Error generating text',
            ({ content, tool_calls, finishReason }) => {
                // For backward compatibility, we return a message about tool calls.
                if (tool_calls && tools?.length) return 'The model wants to use tools. Please use generateChat or chatCompletion instead.';
                // A tool that nobody offered is not run, so the answer is the text beside its call, if any.
                if (content || tool_calls) return content;
                if (finishReason === 'length') throw tokenLimitError();
                if (finishReason === 'content_filter') throw refusedError();
                return '';
            });
    }

    async generateChat(
        messages: ChatMessage[],
        temperature?: number,
        tools?: ChatCompletionTool[],
        tool_choice?: ChatCompletionToolChoiceOption,
        responseFormat?: ResponseFormat,
        signal?: AbortSignal
    ): Promise<LLMResponse> {
        return this.request({ messages, temperature, tools, tool_choice, responseFormat, signal },
            'Error generating chat response', (answer) => answer);
    }

    async streamText(
        prompt: string,
        systemPrompt: string = '',
        temperature: number | undefined,
        onToken: (token: string) => void,
        tools?: ChatCompletionTool[],
        tool_choice?: ChatCompletionToolChoiceOption,
        onToolCall?: (toolCall: any) => void,
        signal?: AbortSignal
    ): Promise<void> {
        const messages = promptMessages(prompt, systemPrompt);
        return this.request({ messages, temperature, tools, tool_choice, signal, onToken, onToolCall },
            'Error in text stream', () => undefined);
    }

    async streamChat(
        messages: ChatMessage[],
        temperature: number | undefined,
        onToken: (token: string) => void,
        signal?: AbortSignal,
        onFinish?: (finishReason: string) => void,
        onUsage?: (usage: unknown) => void
    ): Promise<string> {
        return this.request({ messages, temperature, signal, onToken, onFinish, onUsage }, 'Error in chat stream',
            ({ content, finishReason }) => {
                if (!content && finishReason === 'length') throw tokenLimitError();
                return content;
            });
    }

    /**
     * Streaming chat that also surfaces tool calls. Text deltas are emitted
     * through `onToken` as they arrive; tool-call fragments are accumulated
     * across chunks and returned once the stream ends. This is the building
     * block that lets a streaming agent interleave reasoning text with tool
     * use in a single request (instead of streaming XOR tools).
     *
     * @returns The full streamed text plus any accumulated tool calls.
     */
    async streamChatWithTools(
        messages: ChatMessage[],
        temperature?: number,
        tools?: ChatCompletionTool[],
        onToken: (token: string) => void = () => {},
        tool_choice?: ChatCompletionToolChoiceOption,
        responseFormat?: ResponseFormat,
        signal?: AbortSignal
    ): Promise<LLMResponse> {
        return this.request({ messages, temperature, tools, tool_choice, responseFormat, signal, onToken },
            'Error in chat stream with tools', (answer) => answer);
    }

    async chatCompletion(
        messages: ChatMessage[],
        temperature?: number,
        tools?: ChatCompletionTool[],
        tool_choice?: ChatCompletionToolChoiceOption
    ): Promise<LLMResponse> {
        return this.request({ messages, temperature, tools, tool_choice }, 'Error in chat completion', (answer) => answer);
    }
}
