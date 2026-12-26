/** The LangSmith adapter's own HTTP client, against a real local server. */

import * as http from 'http';
import type { AddressInfo } from 'net';

import { LangSmithObservabilityAdapter } from '../../../src/observability/adapters/external/langsmith';

describe('LangSmith delivery over HTTP', () => {
  let server: http.Server;
  let baseUrl: string;
  let status: number;
  let delayMs = 0;
  const requests: { method?: string; url?: string; headers: http.IncomingHttpHeaders; body: any }[] = [];
  let warn: jest.SpyInstance;

  beforeAll(async () => {
    server = http.createServer((req, res) => {
      let raw = '';
      req.on('data', (chunk) => (raw += chunk));
      req.on('end', () => {
        requests.push({ method: req.method, url: req.url, headers: req.headers, body: JSON.parse(raw) });
        res.statusCode = status;
        setTimeout(() => res.end('{}'), delayMs);
      });
    });
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    baseUrl = `http://127.0.0.1:${(server.address() as AddressInfo).port}/api/`;
  });

  afterAll(async () => {
    server.closeAllConnections();
    await new Promise((resolve) => server.close(resolve));
  });

  beforeEach(() => {
    requests.length = 0;
    delayMs = 0;
    warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
  });

  afterEach(() => warn.mockRestore());

  async function traceOnce(): Promise<string> {
    const adapter = new LangSmithObservabilityAdapter({ name: 'langsmith', apiKey: 'test-key', baseUrl });
    await adapter.initialize();
    expect(adapter.isEnabled).toBe(true);
    const trace = adapter.startTrace('agent-run', { task: 'demo' });
    adapter.endTrace(trace.traceId, 'completed');
    await adapter.flush();
    return trace.traceId;
  }

  it('sends runs with the key and a JSON body', async () => {
    status = 202;
    const id = await traceOnce();
    expect(requests.map((r) => [r.method, r.url])).toEqual([
      ['POST', '/api/runs/batch'],
    ]);
    const [{ headers, body }] = requests;
    expect(headers['x-api-key']).toBe('test-key');
    expect(headers['content-type']).toBe('application/json');
    // Begun and ended before anything was sent: one whole run.
    expect(body).toMatchObject({ post: [{ id, name: 'agent-run', start_time: expect.any(String), end_time: expect.any(String) }], patch: [] });
    expect(warn).not.toHaveBeenCalled();
  });

  it('counts an error status as not delivered', async () => {
    status = 401;
    await traceOnce();
    expect(warn.mock.calls.map((c) => String(c[0])).join('\n')).toContain('1 failed');
  });

  it('keeps up with many runs on a slow connection, in few requests', async () => {
    status = 202;
    delayMs = 20;
    const adapter = new LangSmithObservabilityAdapter({ name: 'langsmith', apiKey: 'test-key', baseUrl });
    await adapter.initialize();
    const ids: string[] = [];
    for (let i = 0; i < 300; i++) {
      const trace = adapter.startTrace('agent-run', {});
      ids.push(trace.traceId);
      if (i % 20 === 0) await new Promise((resolve) => setTimeout(resolve, 1));
      trace.end('completed');
    }
    await adapter.flush();
    expect(requests.length).toBeLessThan(20);
    const ended = requests.flatMap(({ body }) => [...body.post, ...body.patch]).filter((run) => run.end_time).map((run) => run.id);
    expect(ended.sort()).toEqual(ids.sort());
    for (const { body } of requests) expect(body.post.length + body.patch.length).toBeLessThanOrEqual(100);
    expect(warn).not.toHaveBeenCalled();
  });

  it('holds a limited number of runs while nothing arrives, and says how many were lost', async () => {
    const adapter = new LangSmithObservabilityAdapter({ name: 'langsmith' });
    let fail!: () => void;
    const down = new Promise((_, reject) => { fail = () => reject(new Error('down')); });
    (adapter as any).client = { post: () => down };
    for (let i = 0; i < 20_000; i++) adapter.startTrace('agent-run', {}).end('completed');
    expect((adapter as any).waiting).toBeLessThanOrEqual(50);
    fail();
    await adapter.flush();
    expect(String(warn.mock.calls.pop())).toContain('NOT delivered');
    expect((adapter as any).waiting).toBe(0);
  });
});
