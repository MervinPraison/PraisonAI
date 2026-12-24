/**
 * Next.js Integration - AI SDK Wrapper
 * 
 * Provides route handlers and React hooks for Next.js applications.
 */

import type { RouteAgentSource } from './request-agent';

export interface RouteHandlerConfig {
  /**
   * Agent that answers `{ message }` or `{ messages }`. Each request is its own
   * conversation; send `messages` to continue one. An `Agent` or a `Router` is
   * copied for each request; the copies share a memory file or custom memory store. Any other object with `chat()` serves every request
   * itself and gets the earlier messages as part of the prompt; if it remembers
   * what was said, pass a function that makes one: `agent: () => new MyAgent()`.
   */
  agent?: RouteAgentSource;
  /** Handler function, when not using `agent` */
  handler?: (input: any) => Promise<any>;
  /**
   * Enable streaming (default: true for a handler that returns a stream, false for an agent).
   * `'ui-message'` streams in the format that `useChat` of the AI SDK (ai 5 and later) reads,
   * with the agent's tool calls.
   */
  streaming?: boolean | 'ui-message';
  /** Maximum duration in seconds */
  maxDuration?: number;
  /** CORS configuration */
  cors?: boolean | {
    origin?: string | string[];
    methods?: string[];
  };
}

/**
 * Create a Next.js App Router route handler.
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
    try {
      // Parse request body
      const body = await request.json();

      if (config.streaming === 'ui-message') return await uiMessageResponse(config, body, visitor);

      // Execute handler
      const result = await run(body, visitor.signal);

      // Handle streaming response
      if (config.streaming !== false && result.textStream) {
        const encoder = new TextEncoder();
        const events = sseEvents(result.textStream, Boolean(config.agent), visitor.signal);
        const stream = new ReadableStream({
          async pull(controller) {
            try {
              const { done, value } = await events.next();
              if (done) controller.close();
              else controller.enqueue(encoder.encode(value));
            } catch (error) {
              controller.error(error);
            }
          },
          // The visitor left: stop the model too. Without the signal, `return()`
          // would wait for the next piece of the answer.
          async cancel() {
            visitor.abort();
            await events.return(undefined);
          },
        });

        return new Response(stream, {
          headers: {
            'Content-Type': 'text/event-stream',
            'Cache-Control': 'no-cache',
            'Connection': 'keep-alive',
            ...getCorsHeaders(config.cors),
          },
        });
      }

      // Handle toDataStreamResponse if available (AI SDK)
      if (result.toDataStreamResponse && !result.textStream) {
        return result.toDataStreamResponse();
      }

      // Handle regular response
      const responseData = await toResponseData(result, Boolean(config.agent));

      return new Response(JSON.stringify(responseData), {
        headers: {
          'Content-Type': 'application/json',
          ...getCorsHeaders(config.cors),
        },
      });
    } catch (error: any) {
      const badRequest = error.name === 'BadRequestError';
      if (!badRequest && !visitor.signal.aborted) console.error('Route handler error:', error);
      return new Response(
        JSON.stringify({ error: error.message || 'Internal server error' }),
        {
          status: badRequest ? 400 : 500,
          headers: {
            'Content-Type': 'application/json',
            ...getCorsHeaders(config.cors),
          },
        }
      );
    }
  };
}

/**
 * Create a Next.js Pages Router API handler.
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
      if (config.cors) {
        const headers = getCorsHeaders(config.cors);
        for (const [key, value] of Object.entries(headers)) {
          res.setHeader(key, value);
        }
      }

      // Handle preflight
      if (req.method === 'OPTIONS') {
        res.status(204).end();
        return;
      }

      // Sent when the visitor leaves, and harmlessly after a finished answer.
      res.on?.('close', () => visitor.abort());

      if (config.streaming === 'ui-message') {
        const response = await uiMessageResponse(config, req.body, visitor);
        res.status(response.status);
        response.headers.forEach((value, name) => res.setHeader(name, value));
        if (!response.body) return res.end();
        const reader = response.body.getReader();
        const leave = () => { reader.cancel().catch(() => {}); };
        if (visitor.signal.aborted) return leave();
        visitor.signal.addEventListener('abort', leave, { once: true });
        for (let piece = await reader.read(); !piece.done; piece = await reader.read()) res.write(piece.value);
        res.end();
        return;
      }

      // Execute handler
      const result = await run(req.body, visitor.signal);

      // Handle streaming response
      if (config.streaming !== false && result.textStream) {
        res.setHeader('Content-Type', 'text/event-stream');
        // `no-transform`: the gzip of `next start` would hold the stream back until its end.
        res.setHeader('Cache-Control', 'no-cache, no-transform');
        res.setHeader('Connection', 'keep-alive');

        for await (const event of sseEvents(result.textStream, Boolean(config.agent), visitor.signal)) {
          if (visitor.signal.aborted) return;
          res.write(event);
        }
        res.end();
        return;
      }

      // Handle regular response
      const responseData = await toResponseData(result, Boolean(config.agent));

      res.status(200).json(responseData);
    } catch (error: any) {
      if (visitor.signal.aborted) return;
      const badRequest = error.name === 'BadRequestError';
      if (!badRequest) console.error('Pages handler error:', error);
      res.status(badRequest ? 400 : 500).json({ error: error.message || 'Internal server error' });
    }
  };
}

/** The function that answers a request body: the handler, or the agent. */
function resolveRun(config: RouteHandlerConfig): (body: any, signal: AbortSignal) => Promise<any> {
  const { agent, handler } = config;
  if (typeof handler === 'function') return body => handler(body);
  if (typeof agent === 'function' || typeof agent?.chat === 'function') {
    return async (body, signal) => {
      const { runAgentRequest } = await import('./request-agent');
      return runAgentRequest(agent, body, config.streaming === true, signal);
    };
  }
  throw new Error('A route handler needs an `agent` or a `handler` function.');
}

/** The answer to a request body in the format `useChat` reads. */
async function uiMessageResponse(config: RouteHandlerConfig, body: any, visitor: AbortController): Promise<Response> {
  const { toUIMessageStreamResponse } = await import('./ui-message');
  const headers = getCorsHeaders(config.cors);
  if (typeof config.handler !== 'function') {
    const { streamAgentRequest } = await import('./request-agent');
    return toUIMessageStreamResponse(await streamAgentRequest(config.agent!, body, visitor), { headers });
  }
  const result = await config.handler(body);
  if (result instanceof Response) return result;
  if (result?.textStream || result?.[Symbol.asyncIterator]) return toUIMessageStreamResponse(result, { headers });
  const text = typeof result === 'string' ? result : String(await result?.text ?? '');
  return toUIMessageStreamResponse((async function* () { yield text; })(), { headers });
}

/** Server-sent events for a text stream. `signal` aborts when nobody reads them any more. */
async function* sseEvents(
  textStream: AsyncIterable<string>,
  fromAgent: boolean,
  signal: AbortSignal
): AsyncGenerator<string, void> {
  const event = (data: unknown) => `data: ${JSON.stringify(data)}\n\n`;
  if (!fromAgent) {
    const pieces = textStream[Symbol.asyncIterator]();
    // The answer of `streamText()` lets go of its model at once, not at the next piece.
    signal.addEventListener('abort', () => { pieces.return?.().catch(() => {}); }, { once: true });
    for await (const chunk of { [Symbol.asyncIterator]: () => pieces }) yield event({ text: chunk });
    yield 'data: [DONE]\n\n';
    return;
  }
  // Every event is JSON with a `type`; the headers are gone, so a failure is an event too.
  try {
    for await (const chunk of textStream) yield event({ type: 'text', content: chunk });
    yield event({ type: 'done' });
  } catch (error: any) {
    if (signal.aborted) return;
    if (error?.code !== 'CANCELLED') console.error('Route handler error:', error);
    yield event({ type: 'error', error: error?.message || 'Internal server error' });
  }
}

/** JSON body for a finished answer. A stream result's `text` and `usage` are promises. */
async function toResponseData(result: any, fromAgent: boolean): Promise<unknown> {
  if (fromAgent) return { text: result.text, response: result.text };
  if (typeof result === 'string') return { text: result };
  return result.text ? { text: await result.text, usage: await result.usage } : result;
}

/**
 * Get CORS headers based on configuration.
 */
function getCorsHeaders(cors?: boolean | { origin?: string | string[]; methods?: string[] }): Record<string, string> {
  if (!cors) return {};

  const config = typeof cors === 'boolean' 
    ? { origin: '*', methods: ['GET', 'POST', 'OPTIONS'] }
    : cors;

  const origin = Array.isArray(config.origin) 
    ? config.origin.join(', ') 
    : (config.origin || '*');

  return {
    'Access-Control-Allow-Origin': origin,
    'Access-Control-Allow-Methods': (config.methods || ['GET', 'POST', 'OPTIONS']).join(', '),
    'Access-Control-Allow-Headers': 'Content-Type, Authorization',
  };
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
