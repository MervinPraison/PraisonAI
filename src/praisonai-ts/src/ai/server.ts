/**
 * Server Adapters - AI SDK Wrapper
 * 
 * Provides server adapters for HTTP, Express, Hono, Fastify, and Nest.js.
 */

import type { IncomingMessage, ServerResponse } from 'http';
import {
  corsHeaders, HttpError, MAX_BODY_BYTES, sendResponse, streamResponse, textEvents, type CorsRules,
} from '../utils/web-server';

export interface ServerHandler {
  /** Handle a request */
  handle(req: any, res: any): Promise<void>;
}

export interface ServerHandlerConfig {
  /** Answers one request body. `signal` aborts when the client leaves: `agent.stream(prompt, { signal })`. */
  handler: (input: any, request: { signal: AbortSignal }) => Promise<any>;
  /**
   * Send a result's `textStream` as server-sent events, as it comes (default: true).
   * With `false` the finished text is sent as one JSON object.
   */
  streaming?: boolean;
  /** CORS headers: `true` for every site, or the site or sites that may call. A browser asks with an OPTIONS request first: give that route to this handler too. */
  cors?: boolean | string | string[] | CorsConfig;
  /** Reads the request body yourself. HTTP adapter only: the other servers have their own parsers. */
  bodyParser?: (req: any) => Promise<any>;
  /** Changes the JSON answer */
  responseFormatter?: (result: any) => any;
  /**
   * Sends your own error answer (with Hono: returns it). Once a stream has begun
   * its status is out, so a later error goes to the client as `data: {"error": "..."}`.
   */
  onError?: (error: Error, req: any, res: any) => unknown;
}

export type CorsConfig = CorsRules;

/** What to send for one request: a stream of events, or something to send as JSON. */
async function answer(
  config: ServerHandlerConfig,
  input: unknown,
  signal: AbortSignal,
  headers?: Record<string, string>,
): Promise<{ stream: Response } | { json: unknown }> {
  const result = await config.handler(input, { signal });
  // A finished `text` beside the stream has always been sent as JSON, unless asked otherwise.
  if (result?.textStream && (config.streaming ?? typeof result.text !== 'string')) {
    return { stream: streamResponse((gone) => textEvents(result.textStream, gone), headers) };
  }
  if (config.responseFormatter) return { json: config.responseFormatter(result) };
  if (!result?.textStream || typeof result.text === 'string') return { json: result ?? null };
  let text = await result.text;
  if (text === undefined) {
    text = '';
    for await (const piece of result.textStream) text += piece;
  }
  return { json: { text, usage: await result.usage } };
}

const statusOf = (error: unknown): number => (error instanceof HttpError ? error.status : 500);

/** Aborts when the connection of `res` closes. */
function departure(res: any): AbortSignal {
  const gone = new AbortController();
  res.on?.('close', () => gone.abort());
  return gone.signal;
}

function setHeaders(res: any, headers: Record<string, string>): void {
  const set = res.setHeader ?? res.set;
  for (const [name, value] of Object.entries(headers)) set?.call(res, name, value);
}

/**
 * Create an HTTP server handler.
 * 
 * @example
 * ```typescript
 * import { createServer } from 'http';
 * import { createHttpHandler } from 'praisonai/ai';
 * 
 * const handler = createHttpHandler({
 *   handler: async (input) => {
 *     return await generateText({ model: 'gpt-6-luna', prompt: input.prompt });
 *   }
 * });
 * 
 * createServer(handler.handle).listen(3000);
 * ```
 */
export function createHttpHandler(config: ServerHandlerConfig): ServerHandler {
  return {
    handle: async (req: IncomingMessage, res: ServerResponse) => {
      const json = (body: unknown, status = 200) => {
        res.writeHead(status, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify(body));
      };
      try {
        setHeaders(res, corsHeaders(config.cors, req.headers?.origin));
        if (req.method === 'OPTIONS') {
          res.writeHead(204);
          res.end();
          return;
        }
        const body = config.bodyParser ? await config.bodyParser(req) : await parseJsonBody(req);
        const reply = await answer(config, body, departure(res));
        if ('stream' in reply) await sendResponse(reply.stream, res);
        else json(reply.json ?? null);
      } catch (error: any) {
        if (config.onError) await config.onError(error, req, res);
        else json({ error: error.message }, statusOf(error));
      }
    },
  };
}

/**
 * Create an Express handler.
 * 
 * @example
 * ```typescript
 * import express from 'express';
 * import { createExpressHandler } from 'praisonai/ai';
 * 
 * const app = express();
 * app.use(express.json());
 * 
 * app.post('/api/chat', createExpressHandler({
 *   handler: async (input) => {
 *     return await streamText({ model: 'gpt-6-luna', messages: input.messages });
 *   }
 * }));
 * ```
 */
export function createExpressHandler(config: ServerHandlerConfig): (req: any, res: any) => Promise<void> {
  return async (req: any, res: any) => {
    // Without express.json() the body is still to be read.
    const read = async () => (req.body === undefined && req.readable ? parseJsonBody(req) : req.body);
    await sendThrough(config, read, req, res);
  };
}

/** Answer with an Express `res`: `res.json()`, or the raw stream. `req` is what `onError` gets. */
async function sendThrough(config: ServerHandlerConfig, read: () => Promise<unknown>, req: any, res: any): Promise<void> {
  const { headers, method } = res.req ?? req ?? {};
  setHeaders(res, corsHeaders(config.cors, headers?.origin));
  if (config.cors && method === 'OPTIONS') return res.status(204).end();
  try {
    const reply = await answer(config, await read(), departure(res));
    if ('stream' in reply) await sendResponse(reply.stream, res);
    else res.json(reply.json);
  } catch (error: any) {
    if (config.onError) await config.onError(error, req, res);
    else res.status(statusOf(error)).json({ error: error.message });
  }
}

/**
 * Create a Hono handler.
 * 
 * @example
 * ```typescript
 * import { Hono } from 'hono';
 * import { createHonoHandler } from 'praisonai/ai';
 * 
 * const app = new Hono();
 * 
 * app.post('/api/chat', createHonoHandler({
 *   handler: async (input) => {
 *     return await streamText({ model: 'gpt-6-luna', messages: input.messages });
 *   }
 * }));
 * ```
 */
export function createHonoHandler(config: ServerHandlerConfig): (c: any) => Promise<Response> {
  return async (c: any) => {
    const headers = corsHeaders(config.cors, c.req.header?.('origin'));
    if (config.cors && c.req.method === 'OPTIONS') return new Response(null, { status: 204, headers });
    try {
      const body = await c.req.json().catch((error: unknown) => {
        throw error instanceof SyntaxError ? new HttpError(400, 'Invalid JSON body') : error;
      });
      const reply = await answer(config, body, c.req.raw?.signal ?? new AbortController().signal, headers);
      return 'stream' in reply ? reply.stream : c.json(reply.json, 200, headers);
    } catch (error: any) {
      const own = await config.onError?.(error, c.req, c);
      return own instanceof Response ? own : c.json({ error: error.message }, statusOf(error), headers);
    }
  };
}

/**
 * Create a Fastify handler.
 * 
 * @example
 * ```typescript
 * import Fastify from 'fastify';
 * import { createFastifyHandler } from 'praisonai/ai';
 * 
 * const fastify = Fastify();
 * 
 * fastify.post('/api/chat', createFastifyHandler({
 *   handler: async (input) => {
 *     return await streamText({ model: 'gpt-6-luna', messages: input.messages });
 *   }
 * }));
 * ```
 */
export function createFastifyHandler(config: ServerHandlerConfig): (request: any, reply: any) => Promise<void> {
  return async (request: any, reply: any) => {
    for (const [name, value] of Object.entries(corsHeaders(config.cors, request.headers?.origin))) reply.header(name, value);
    if (config.cors && request.method === 'OPTIONS') return reply.status(204).send();
    try {
      const result = await answer(config, request.body, departure(reply.raw ?? {}));
      if ('json' in result) return reply.send(result.json);
      // From here on the answer is ours to send, with the headers that plugins have set.
      reply.hijack?.();
      setHeaders(reply.raw, reply.getHeaders?.() ?? {});
      await sendResponse(result.stream, reply.raw);
    } catch (error: any) {
      if (config.onError) await config.onError(error, request, reply);
      else reply.status(statusOf(error)).send({ error: error.message });
    }
  };
}

/**
 * Create a Nest.js controller method decorator config.
 * 
 * @example
 * ```typescript
 * import { Controller, Post, Body, Res } from '@nestjs/common';
 * import { createNestHandler } from 'praisonai/ai';
 * 
 * @Controller('api')
 * export class ChatController {
 *   private handler = createNestHandler({
 *     handler: async (input) => {
 *       return await streamText({ model: 'gpt-6-luna', messages: input.messages });
 *     }
 *   });
 * 
 *   @Post('chat')
 *   async chat(@Body() body: any, @Res() res: any) {
 *     return this.handler(body, res);
 *   }
 * }
 * ```
 */
export function createNestHandler(config: ServerHandlerConfig): (body: any, res: any) => Promise<void> {
  return async (body: any, res: any) => {
    await sendThrough(config, async () => body, body, res);
  };
}

/** The JSON body of a request; `{}` when it has none. */
async function parseJsonBody(req: IncomingMessage): Promise<any> {
  const parts: Buffer[] = [];
  let size = 0;
  for await (const part of req) {
    size += part.length;
    if (size > MAX_BODY_BYTES) throw new HttpError(413, `Request body exceeds ${MAX_BODY_BYTES} bytes`);
    parts.push(Buffer.from(part));
  }
  if (size === 0) return {};
  try {
    return JSON.parse(Buffer.concat(parts).toString('utf8'));
  } catch {
    throw new HttpError(400, 'Invalid JSON body');
  }
}
