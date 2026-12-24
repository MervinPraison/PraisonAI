/** A tiny model server (chat completions, and plain responses) on a free local port, for the team tests. */
import http from 'node:http';
import type { AddressInfo } from 'node:net';

jest.unmock('openai');

export interface SeenRequest {
  model: string;
  /** Text of the system message. */
  system: string;
  /** Text of the last user message: the prompt this turn asked. */
  prompt: string;
  /** Everything that was sent, as one string. */
  all: string;
}

export interface TeamModelServer {
  url: string;
  seen: SeenRequest[];
  peak: number;
  close(): Promise<void>;
}

/** Start it with a function that answers each request. */
export async function startTeamModelServer(
  answer: (request: SeenRequest, index: number) => string | Promise<string>,
): Promise<TeamModelServer> {
  const seen: SeenRequest[] = [];
  let open = 0;
  const server = http.createServer((req, res) => {
    let raw = '';
    req.on('data', (part) => { raw += part; });
    req.on('end', async () => {
      const body = JSON.parse(raw);
      const messages = body.messages ?? body.input;
      const textOf = (role: string) => String(messages.filter((m: any) => m.role === role).pop()?.content ?? '');
      const request = { model: body.model, system: textOf('system'), prompt: textOf('user'), all: JSON.stringify(messages) };
      const index = seen.push(request) - 1;
      result.peak = Math.max(result.peak, ++open);
      const text = await answer(request, index);
      open -= 1;
      if (!body.messages) {
        const content = [{ type: 'output_text', text, annotations: [] }];
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({
          id: 'x', object: 'response', created_at: 1, model: body.model, status: 'completed',
          output: [{ type: 'message', id: 'm', role: 'assistant', status: 'completed', content }],
          usage: { input_tokens: 1, output_tokens: 1, total_tokens: 2 },
        }));
        return;
      }
      const base = { id: 'x', created: 1, model: body.model };
      if (body.stream) {
        const chunk = (delta: object, finish_reason: string | null) =>
          `data: ${JSON.stringify({ ...base, object: 'chat.completion.chunk', choices: [{ index: 0, delta, finish_reason }] })}\n\n`;
        res.writeHead(200, { 'content-type': 'text/event-stream' });
        res.end(`${chunk({ role: 'assistant', content: text }, null)}${chunk({}, 'stop')}data: [DONE]\n\n`);
        return;
      }
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({
        ...base,
        object: 'chat.completion',
        choices: [{ index: 0, message: { role: 'assistant', content: text }, finish_reason: 'stop' }],
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
      }));
    });
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const result: TeamModelServer = {
    url: `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1`,
    seen,
    peak: 0,
    close: () => new Promise((resolve) => { server.close(() => resolve()); server.closeAllConnections(); }),
  };
  return result;
}
