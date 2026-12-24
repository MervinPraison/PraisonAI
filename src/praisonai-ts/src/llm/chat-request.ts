/** Sending Chat Completions requests to OpenAI and to servers that speak its protocol. */

import type OpenAI from 'openai';
import type { ChatCompletion } from 'openai/resources/chat/completions';
import { watchForDone } from './sse';

/** `<base URL> <model>` pairs that take tools only without reasoning. */
const toolsNeedNoReasoning = new Set<string>();

/**
 * `client.chat.completions.create(params, options)`, except that
 *
 * - a stream always says how it finished (see {@link withFinishReason});
 * - when the server refuses tools together with the model's default reasoning,
 *   the request is sent again with `reasoning_effort: "none"`, and later ones
 *   start with it. The refusal is a 400 with "Function tools with
 *   reasoning_effort are not supported ...".
 */
export function createChat(client: OpenAI, params: Record<string, any> & { stream: true }, options?: { signal?: AbortSignal }): Promise<AsyncIterable<any>>;
export function createChat(client: OpenAI, params: Record<string, any> & { stream?: false }, options?: { signal?: AbortSignal }): Promise<ChatCompletion>;
export async function createChat(client: OpenAI, params: any, options?: { signal?: AbortSignal }): Promise<any> {
  if (!(params.tools?.length > 0) || params.reasoning_effort !== undefined) return send(client, params, options);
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

async function send(client: OpenAI, params: any, options?: { signal?: AbortSignal }): Promise<any> {
  const request: any = client.chat.completions.create(params, options);
  if (!params.stream) return request;
  // A stand-in client has no response to watch; trust that its stream is whole.
  if (typeof request?.withResponse !== 'function') return withFinishReason(await request, () => true, options?.signal);
  const { data, response } = await request.withResponse();
  return withFinishReason(data, watchForDone(response), options?.signal);
}

/**
 * The chunks of `stream`, plus a final one with a finish reason when the server
 * closed its answer properly but gave none. Groq has done so with some models,
 * and small OpenAI-compatible servers do. A stream that just stops gets none.
 */
async function* withFinishReason(
  stream: AsyncIterable<any>,
  endedWithDone: () => boolean,
  signal?: AbortSignal
): AsyncGenerator<any, void, undefined> {
  let finished = false;
  let calledTools = false;
  let endedWithUsage = false;
  for await (const chunk of stream) {
    const choice = chunk?.choices?.[0];
    if (choice?.finish_reason) finished = true;
    if (choice?.delta?.tool_calls?.length) calledTools = true;
    // The usage-only chunk is sent after the answer, so it marks the end too.
    endedWithUsage = !choice && Boolean(chunk?.usage);
    yield chunk;
  }
  if (finished || signal?.aborted || !(endedWithUsage || endedWithDone())) return;
  yield { choices: [{ index: 0, delta: {}, finish_reason: calledTools ? 'tool_calls' : 'stop' }] };
}
