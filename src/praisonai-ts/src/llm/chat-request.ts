/** Sending Chat Completions requests to OpenAI and to servers that speak its protocol. */

import type { ChatCompletion } from 'openai/resources/chat/completions';
import { askedBy, ChatStream, notAnAnswer, type ChatClient } from './openai-fetch';
import { watchForDone } from './sse';
import { withRetries } from './retry';
import { activeTracer } from '../trace/active';
import { isOpenAIHost } from './openaiClientOptions';
import { toolsNeedResponses } from './openai-settings';
import { KeptReasoning } from './kept-reasoning';

interface ChatRequestOptions {
  signal?: AbortSignal;
  /** Tries after the first one (default 2). */
  maxRetries?: number;
  /** Milliseconds. */
  timeout?: number;
  headers?: Record<string, string>;
}

type Choice = ChatCompletion['choices'][number];

/** An answer. We offer function tools only, so a model calls no other kind; openai 6 has types for more. */
type ChatAnswer = Omit<ChatCompletion, 'choices'> & {
  choices: Array<Omit<Choice, 'message'> & {
    message: Omit<Choice['message'], 'tool_calls'> & {
      tool_calls?: Array<{ id: string; type: 'function'; function: { name: string; arguments: string } }>;
    };
  }>;
};

const reasoningOf = new WeakMap<ChatClient, KeptReasoning>();

/** `<base URL> <model>` pairs that take tools only without reasoning. */
const toolsNeedNoReasoning = new Set<string>();

/**
 * `client.chat.completions.create(params, options)`, except that
 *
 * - a failed request is sent again as {@link withRetries} describes, not by the client;
 * - a stream always says how it finished (see {@link withFinishReason});
 * - a model that takes tools only through the Responses API is asked there;
 * - `reasoning_content` that came with an answer goes back with it in later requests;
 * - when the server refuses tools together with the model's default reasoning,
 *   the request is sent again with `reasoning_effort: "none"`, and later ones
 *   start with it. The refusal is a 400 with "Function tools with
 *   reasoning_effort are not supported ...".
 */
export function createChat(client: ChatClient, params: Record<string, any> & { stream: true }, options?: ChatRequestOptions): Promise<AsyncIterable<any>>;
export function createChat(client: ChatClient, params: Record<string, any> & { stream?: false }, options?: ChatRequestOptions): Promise<ChatAnswer>;
export function createChat(client: ChatClient, params: any, options?: ChatRequestOptions): Promise<any> {
  const tracer = activeTracer();
  if (!tracer) return request(client, params, options);
  const provider = isOpenAIHost(client.baseURL) ? 'openai' : 'openai-compatible';
  return tracer.chat(provider, params, options?.signal, () => request(client, params, options));
}

function request(client: ChatClient, params: any, options?: ChatRequestOptions): Promise<any> {
  return !(params.tools?.length > 0) || params.reasoning_effort !== undefined ? send(client, params, options) : requestWithTools(client, params, options);
}

async function requestWithTools(client: ChatClient, params: any, options?: ChatRequestOptions): Promise<any> {
  const key = `${client.baseURL} ${params.model}`;
  const sendWithoutReasoning = () => send(client, { ...params, reasoning_effort: 'none' }, options);
  if (toolsNeedNoReasoning.has(key)) return sendWithoutReasoning();
  try {
    return await send(client, params, options);
  } catch (error: any) {
    if (error?.status !== 400 || !/function tools with reasoning_effort/i.test(String(error.message))) {
      throw error;
    }
    const answer = await sendWithoutReasoning().catch((second: any) => {
      // A model without the "none" effort refuses this too; the first message is the useful one.
      throw /reasoning.effort/i.test(`${second?.param} ${second?.message}`) ? error : second;
    });
    toolsNeedNoReasoning.add(key);
    return answer;
  }
}

function send(client: ChatClient, params: any, options?: ChatRequestOptions): Promise<any> {
  return withRetries(() => sendOnce(client, params, options), options);
}

/** Whether to use `/responses`: as the client says, else for OpenAI's own server when the model takes tools only there. */
function usesResponses({ api, baseURL, responses }: ChatClient, { model, tools, messages }: any): boolean {
  if (!responses || api) return Boolean(responses) && api === 'responses';
  return toolsNeedResponses(model) && isOpenAIHost(baseURL)
    && (tools?.length > 0 || messages.some((message: any) => message.tool_calls?.length > 0));
}

async function sendOnce(client: ChatClient, params: any, options?: ChatRequestOptions): Promise<any> {
  if (usesResponses(client, params)) {
    const { createResponse } = await import('./openai-responses');
    return createResponse(client, params, { ...options, maxRetries: 0 });
  }
  let kept = reasoningOf.get(client);
  if (!kept) reasoningOf.set(client, kept = new KeptReasoning());
  // DeepSeek checks every earlier message, those of a restored chat too.
  if (params.tools?.length) params = { ...params, messages: kept.addTo(params.messages, /^https?:\/\/[^/]*\bdeepseek\.com\b/i.test(client.baseURL)) };
  const request: any = client.chat.completions.create(params, { ...options, maxRetries: 0 });
  if (!params.stream) {
    const answer = await request;
    if (!answer?.choices) throw notAnAnswer(answer, askedBy(request, client, params.model));
    const message = answer.choices[0]?.message;
    if (message?.reasoning_content) kept.keep(message, message.reasoning_content);
    return answer;
  }
  if (typeof request?.withResponse !== 'function') {
    const stream = await request;
    // A stand-in client has no response to watch; trust that its stream is whole.
    const endedWithDone = () => !(stream instanceof ChatStream) || stream.endedWithDone;
    return withFinishReason(stream, endedWithDone, kept, options?.signal);
  }
  const { data, response } = await request.withResponse();
  return withFinishReason(data, watchForDone(response), kept, options?.signal);
}

/**
 * The chunks of `stream`, plus a final one with a finish reason when the server
 * closed its answer properly but gave none. Groq has done so with some models,
 * and small OpenAI-compatible servers do. A stream that just stops gets none.
 */
async function* withFinishReason(
  stream: AsyncIterable<any>,
  endedWithDone: () => boolean,
  kept: KeptReasoning,
  signal?: AbortSignal
): AsyncGenerator<any, void, undefined> {
  let finished = false;
  let calledTools = false;
  let endedWithUsage = false;
  let reasoning = '';
  let content = '';
  let firstCall: { id?: string } | undefined;
  for await (const chunk of stream) {
    const choice = chunk?.choices?.[0];
    const delta = choice?.delta;
    if (delta?.reasoning_content) reasoning += delta.reasoning_content;
    if (reasoning) {
      if (delta?.content) content += delta.content;
      firstCall ??= delta?.tool_calls?.[0];
      if (choice?.finish_reason) kept.keep({ content, tool_calls: firstCall && [firstCall] }, reasoning);
    }
    if (choice?.finish_reason) finished = true;
    if (choice?.delta?.tool_calls?.length) calledTools = true;
    // The usage-only chunk is sent after the answer, so it marks the end too.
    endedWithUsage = !choice && Boolean(chunk?.usage);
    yield chunk;
  }
  if (finished || signal?.aborted || !(endedWithUsage || endedWithDone())) return;
  yield { choices: [{ index: 0, delta: {}, finish_reason: calledTools ? 'tool_calls' : 'stop' }] };
}
