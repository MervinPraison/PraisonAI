/**
 * Next.js Integration - AI SDK Wrapper
 * 
 * Provides route handlers and React hooks for Next.js applications.
 */

import type { RouteAgentSource } from './request-agent';
import { redactError } from '../observability/redact';
import {
  corsHeaders, errorText, hasText, HttpError, sendResponse, sseEvent, streamResponse, textEvents, textPieces, wholeAnswer,
} from '../utils/web-server';
import { markServesOthers } from '../utils/serves-others';

export interface RouteHandlerConfig {
  /**
   * Agent that answers `{ message }` or `{ messages }`. Each request is its own
   * conversation; send `messages` to continue one. An `Agent` or a `Router` is
   * copied for each request; the copies share a memory file or custom memory store. Any other object with `chat()` serves every request
   * itself and gets the earlier messages as part of the prompt; if it remembers
   * what was said, pass a function that makes one: `agent: () => new MyAgent()`.
   */
  agent?: RouteAgentSource;
  /**
   * Handler function, when not using `agent`. `signal` aborts when the visitor leaves: give it to
   * the model call, as in `handler: (input, { signal } = {}) => agent.chat(input.message, { signal })`.
   */
  handler?: (input: any, context?: { signal: AbortSignal }) => Promise<any>;
  /**
   * Enable streaming (default: true for a handler that returns a stream, false for an agent).
   * `'ui-message'` streams in the format that `useChat` of the AI SDK (ai 5 and later) reads,
   * with the agent's tool calls.
   */
  streaming?: boolean | 'ui-message';
  /**
   * With `streaming: 'ui-message'`: tell the page which agent and task of a team, or step of a
   * flow, is at work. Every visitor can then read their names. Default: false.
   */
  showTasks?: boolean;
  /**
   * Ends an answer that takes longer than this many seconds: with status 504, or
   * with an error at the end of a stream that has begun. An `Agent` stops
   * working then; a `handler` is no longer waited for, and a stream that the AI
   * SDK sends in its own format only has to begin in time. Your host has a limit
   * of its own, which it reads from the route file: `export const maxDuration = 60`.
   */
  maxDuration?: number;
  /** CORS headers: `true` for every site, or the site or sites that may call */
  cors?: boolean | string | string[] | {
    origin?: string | string[];
    methods?: string[];
  };
}

/**
 * Create a Next.js App Router route handler. An agent stops working when the visitor leaves.
 * 
 * @example app/api/chat/route.ts
 * ```typescript
 * import { createRouteHandler } from 'praisonai/ai';
 * import { streamText } from 'praisonai/ai';
 * 
 * export const POST = createRouteHandler({
 *   handler: async (input) => {
 *     return await streamText({
 *       model: 'gpt-6-luna',
 *       messages: input.messages
 *     });
 *   }
 * });
 * ```
 * 
 * @example With Agent
 * ```typescript
 * import { createRouteHandler } from 'praisonai/ai';
 * import { Agent } from 'praisonai';
 * 
 * const agent = new Agent({ instructions: 'You are helpful' });
 * 
 * // POST { "message": "Hi" } answers { "text": "...", "response": "..." }.
 * // With `streaming: true` it sends events: data: { "type": "text", "content": "..." }
 * export const POST = createRouteHandler({ agent });
 * ```
 *
 * @example With the `useChat` hook of the AI SDK
 * ```typescript
 * export const POST = createRouteHandler({ agent, streaming: 'ui-message' });
 * // In the page: const { messages, sendMessage } = useChat(); // from '@ai-sdk/react'
 * ```
 */
export function createRouteHandler(config: RouteHandlerConfig) {
  const run = resolveRun(config);
  return async (request: Request): Promise<Response> => {
    const visitor = new AbortController();
    // Some hosts report a visitor who left here only, others only through the stream's `cancel()`.
    if (request.signal?.aborted) visitor.abort();
    else request.signal?.addEventListener('abort', () => visitor.abort(), { once: true });
    const cors = getCorsHeaders(config.cors, request.headers?.get('origin'));
    // The browser's question before a request from another site: `export const OPTIONS = POST`.
    if (request.method === 'OPTIONS') return new Response(null, { status: 204, headers: cors });
    try {
      // Parse request body
      const body = await request.json().catch((error: Error) => {
        throw Object.assign(error, { name: 'BadRequestError' });
      });

      const limit = timeLimit(config.maxDuration);
      if (config.streaming === 'ui-message') return await uiMessageResponse(config, body, visitor, cors, limit);

      // Execute handler
      const result = await limit.race(run(body, visitor.signal, limit.signal));

      // Handle streaming response
      const pieces = textPieces(result);
      if (config.streaming !== false && pieces) {
        return streamResponse((gone) => {
          // The visitor left: stop the model too.
          gone.addEventListener('abort', () => visitor.abort(), { once: true });
          return sseEvents(limit.stream(pieces), Boolean(config.agent), visitor.signal);
        }, cors);
      }

      // Handle toDataStreamResponse if available (AI SDK)
      if (result.toDataStreamResponse && !pieces) {
        return result.toDataStreamResponse();
      }

      // Handle regular response
      const responseData = await limit.race(toResponseData(result, Boolean(config.agent)));

      return new Response(JSON.stringify(responseData), {
        headers: {
          'Content-Type': 'application/json',
          ...cors,
        },
      });
    } catch (error: any) {
      const badRequest = error.name === 'BadRequestError';
      if (!badRequest && !visitor.signal.aborted) console.error('Route handler error:', redactError(error));
      return new Response(
        JSON.stringify({ error: errorText(error) }),
        {
          status: badRequest ? 400 : error instanceof HttpError ? error.status : 500,
          headers: {
            'Content-Type': 'application/json',
            ...cors,
          },
        }
      );
    }
  };
}

/**
 * Create a Next.js Pages Router API handler. An agent stops working when the visitor leaves.
 * 
 * @example pages/api/chat.ts
 * ```typescript
 * import { createPagesHandler } from 'praisonai/ai';
 * import { streamText } from 'praisonai/ai';
 * 
 * export default createPagesHandler({
 *   handler: async (input) => {
 *     return await streamText({
 *       model: 'gpt-6-luna',
 *       messages: input.messages
 *     });
 *   }
 * });
 * ```
 */
export function createPagesHandler(config: RouteHandlerConfig) {
  const run = resolveRun(config);
  return async (req: any, res: any): Promise<void> => {
    const visitor = new AbortController();
    try {
      // Set CORS headers
      const cors = getCorsHeaders(config.cors, req.headers?.origin);
      for (const [key, value] of Object.entries(cors)) res.setHeader(key, value);

      // Handle preflight
      if (req.method === 'OPTIONS') {
        res.status(204).end();
        return;
      }

      // Sent when the visitor leaves, and harmlessly after a finished answer.
      res.on?.('close', () => visitor.abort());

      const limit = timeLimit(config.maxDuration);
      if (config.streaming === 'ui-message') {
        const response = await uiMessageResponse(config, req.body, visitor, cors, limit);
        // It stops the answer when `res` closes. `visitor` does not tell that apart: a failed answer aborts it too.
        return await sendResponse(response, res);
      }

      // Execute handler
      const result = await limit.race(run(req.body, visitor.signal, limit.signal));

      // Handle streaming response
      const pieces = textPieces(result);
      if (config.streaming !== false && pieces) {
        res.setHeader('Content-Type', 'text/event-stream');
        // `no-transform`: the gzip of `next start` would hold the stream back until its end.
        res.setHeader('Cache-Control', 'no-cache, no-transform');
        res.setHeader('Connection', 'keep-alive');

        for await (const event of sseEvents(limit.stream(pieces), Boolean(config.agent), visitor.signal)) {
          if (visitor.signal.aborted) return;
          res.write(event);
        }
        res.end();
        return;
      }

      // Handle regular response
      const responseData = await limit.race(toResponseData(result, Boolean(config.agent)));

      res.status(200).json(responseData);
    } catch (error: any) {
      if (visitor.signal.aborted) return;
      const badRequest = error.name === 'BadRequestError';
      if (!badRequest) console.error('Pages handler error:', redactError(error));
      res.status(badRequest ? 400 : error instanceof HttpError ? error.status : 500).json({ error: errorText(error) });
    }
  };
}

interface TimeLimit {
  /** Aborts when the time is over. */
  signal?: AbortSignal;
  race<T>(work: Promise<T>): Promise<T>;
  stream<T>(source: AsyncIterable<T>): AsyncIterable<T>;
}

/** The `maxDuration` of one request, from now on. */
function timeLimit(seconds?: number): TimeLimit {
  if (!seconds) return { race: (work) => work, stream: (source) => source };
  const signal = AbortSignal.timeout(seconds * 1000);
  const over = new Promise<never>((_, reject) => signal.addEventListener('abort', () => reject(signal.reason), { once: true }));
  over.catch(() => {});
  const race = <T>(work: Promise<T>): Promise<T> => Promise.race([work, over]).catch((error) => {
    // An agent that was stopped may say so first.
    throw signal.aborted ? new HttpError(504, `No answer within ${seconds} seconds`) : error;
  });
  return {
    signal,
    race,
    stream: (source) => ({
      [Symbol.asyncIterator]() {
        const pieces = source[Symbol.asyncIterator]();
        const leave = async () => { await pieces.return?.(); };
        signal.addEventListener('abort', () => { leave().catch(() => {}); }, { once: true });
        return {
          next: () => race(pieces.next()),
          return: async () => { await leave(); return { done: true, value: undefined }; },
        };
      },
    }),
  };
}

/** The function that answers a request body: the handler, or the agent. */
function resolveRun(config: RouteHandlerConfig): (body: any, signal: AbortSignal, deadline?: AbortSignal) => Promise<any> {
  const { agent, handler } = config;
  if (typeof handler !== 'function' && typeof agent !== 'function' && typeof agent?.chat !== 'function') {
    throw new Error('A route handler needs an `agent` or a `handler` function.');
  }
  markServesOthers();
  if (typeof handler === 'function') return (body, signal) => handler(body, { signal });
  return async (body, signal, deadline) => {
    const { runAgentRequest } = await import('./request-agent');
    return runAgentRequest(agent!, body, config.streaming === true, signal, deadline);
  };
}

/** The answer to a request body in the format `useChat` reads. */
async function uiMessageResponse(
  config: RouteHandlerConfig, body: any, visitor: AbortController, headers: Record<string, string>, limit: TimeLimit,
): Promise<Response> {
  const { toUIMessageStreamResponse } = await import('./ui-message');
  if (typeof config.handler !== 'function') {
    const { streamAgentRequest } = await import('./request-agent');
    const events = await limit.race(streamAgentRequest(config.agent!, body, visitor, limit.signal));
    return toUIMessageStreamResponse(limit.stream(events), { headers, showTasks: config.showTasks });
  }
  const result = await limit.race(config.handler(body, { signal: visitor.signal }));
  if (result instanceof Response) return result;
  // An AI SDK result sends itself.
  if (result?.toUIMessageStreamResponse ?? result?.toDataStreamResponse) return toUIMessageStreamResponse(result, { headers });
  const pieces = result?.[Symbol.asyncIterator] ? result : result?.textStream;
  if (pieces) return toUIMessageStreamResponse(limit.stream(pieces), { headers, showTasks: config.showTasks });
  const text = typeof result === 'string' ? result : String(await result?.text ?? '');
  return toUIMessageStreamResponse((async function* () { yield text; })(), { headers });
}

/** Server-sent events for a text stream. `signal` aborts when nobody reads them any more. */
async function* sseEvents(
  textStream: AsyncIterable<string>,
  fromAgent: boolean,
  signal: AbortSignal
): AsyncGenerator<string, void> {
  if (!fromAgent) return yield* textEvents(textStream, signal);
  // Every event is JSON with a `type`; the headers are gone, so a failure is an event too.
  try {
    for await (const chunk of textStream) yield sseEvent({ type: 'text', content: chunk });
    yield sseEvent({ type: 'done' });
  } catch (error: any) {
    if (signal.aborted) return;
    if (error?.code !== 'CANCELLED') console.error('Route handler error:', redactError(error));
    yield sseEvent({ type: 'error', error: errorText(error) });
  }
}

/** JSON body for a finished answer. A stream result's `text` and `usage` are promises. */
async function toResponseData(result: any, fromAgent: boolean): Promise<unknown> {
  if (fromAgent) return { text: result.text, response: result.text };
  if (typeof result === 'string') return { text: result };
  const pieces = textPieces(result);
  if (pieces && !hasText(result)) return wholeAnswer(result, pieces);
  return result.text ? { text: await result.text, usage: await result.usage } : result;
}

/**
 * Get CORS headers based on configuration.
 */
function getCorsHeaders(cors: RouteHandlerConfig['cors'], origin?: string | null): Record<string, string> {
  return corsHeaders(cors, origin, ['Content-Type', 'Authorization']);
}

/**
 * Configuration for useChat hook wrapper.
 */
export interface UseChatConfig {
  /** API endpoint */
  api?: string;
  /** Initial messages */
  initialMessages?: Array<{ role: string; content: string }>;
  /** On error callback */
  onError?: (error: Error) => void;
  /** On finish callback */
  onFinish?: (message: any) => void;
  /** Custom headers */
  headers?: Record<string, string>;
  /** Custom body */
  body?: Record<string, any>;
}

/**
 * Note: For React hooks (useChat, useCompletion, useObject), 
 * use the AI SDK React package directly:
 * 
 * ```typescript
 * import { useChat } from 'ai/react';
 * 
 * function ChatComponent() {
 *   const { messages, input, handleInputChange, handleSubmit } = useChat({
 *     api: '/api/chat'
 *   });
 *   
 *   return (
 *     <form onSubmit={handleSubmit}>
 *       {messages.map(m => <div key={m.id}>{m.content}</div>)}
 *       <input value={input} onChange={handleInputChange} />
 *     </form>
 *   );
 * }
 * ```
 * 
 * The praisonai package focuses on server-side functionality.
 * For client-side React hooks, install and use 'ai/react' directly.
 */

/**
 * Export runtime configuration for Next.js edge runtime.
 */
export const runtime = 'edge';

/**
 * Export max duration configuration.
 */
export const maxDuration = 30;
