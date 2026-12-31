/**
 * A very small OpenAI-compatible chat server on a free local port, so these
 * tests see the bytes the SDK really sends. `reply` answers from the request
 * body; every body is recorded in `requests`.
 *
 * Import it before the SDK: it turns off the automatic `openai` mock.
 */
import http from 'node:http';
import type { AddressInfo } from 'node:net';

jest.unmock('openai');

export interface TinyReply {
  text?: string;
  tool?: { name: string; args?: Record<string, unknown> };
  delayMs?: number;
  /** Hold the reply until this resolves. */
  waitFor?: Promise<unknown>;
  status?: number;
}

export interface TinyChatServer {
  url: string;
  requests: any[];
  /** Requests the client dropped before they were answered. */
  readonly dropped: number;
  close(): Promise<void>;
}

export async function startTinyChatServer(
  reply: (body: any, index: number) => TinyReply,
): Promise<TinyChatServer> {
  const requests: any[] = [];
  let dropped = 0;
  const server = http.createServer(async (req, res) => {
    let raw = '';
    for await (const part of req) raw += part;
    const body = JSON.parse(raw);
    const index = requests.push(body) - 1;
    res.on('close', () => { if (!res.writableEnded) dropped++; });
    const r = reply(body, index);
    if (r.waitFor) await r.waitFor;
    if (r.delayMs) await new Promise((done) => setTimeout(done, r.delayMs));
    if (res.destroyed) return;
    // The real API refuses an empty tools list.
    const status = Array.isArray(body.tools) && body.tools.length === 0 ? 400 : r.status;
    if (status) {
      res.writeHead(status, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ error: { message: `scripted ${status}` } }));
      return;
    }
    const calls = r.tool
      ? [{ index: 0, id: `call_${index}`, type: 'function', function: { name: r.tool.name, arguments: JSON.stringify(r.tool.args ?? {}) } }]
      : undefined;
    const finish_reason = calls ? 'tool_calls' : 'stop';
    if (!body.stream) {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ choices: [{ index: 0, finish_reason, message: { role: 'assistant', content: r.text ?? null, tool_calls: calls } }] }));
      return;
    }
    res.writeHead(200, { 'content-type': 'text/event-stream' });
    const send = (delta: object, finish: string | null) =>
      res.write(`data: ${JSON.stringify({ choices: [{ index: 0, delta, finish_reason: finish }] })}\n\n`);
    send({ role: 'assistant', content: r.text ?? '', tool_calls: calls }, null);
    send({}, finish_reason);
    res.end('data: [DONE]\n\n');
  });
  await new Promise<void>((done) => server.listen(0, '127.0.0.1', done));
  return {
    url: `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1`,
    requests,
    get dropped() { return dropped; },
    close: () => new Promise((done) => { server.close(() => done()); server.closeAllConnections(); }),
  };
}

/** The conversation in a request, without the system prompt: `user: hello`. */
export const talk = (body: any): string[] =>
  body.messages.filter((m: any) => m.role !== 'system').map((m: any) => `${m.role}: ${m.content}`);
