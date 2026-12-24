/** The LangSmith adapter's own HTTP client, against a real local server. */

import * as http from 'http';
import type { AddressInfo } from 'net';

import { LangSmithObservabilityAdapter } from '../../../src/observability/adapters/external/langsmith';

describe('LangSmith delivery over HTTP', () => {
  let server: http.Server;
  let baseUrl: string;
  let status: number;
  const requests: { method?: string; url?: string; headers: http.IncomingHttpHeaders; body: any }[] = [];
  let warn: jest.SpyInstance;

  beforeAll(async () => {
    server = http.createServer((req, res) => {
      let raw = '';
      req.on('data', (chunk) => (raw += chunk));
      req.on('end', () => {
        requests.push({ method: req.method, url: req.url, headers: req.headers, body: JSON.parse(raw) });
        res.statusCode = status;
        res.end('{}');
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

  it('posts and patches runs with the key and a JSON body', async () => {
    status = 202;
    const id = await traceOnce();
    expect(requests.map((r) => [r.method, r.url])).toEqual([
      ['POST', '/api/runs'],
      ['PATCH', `/api/runs/${id}`],
    ]);
    for (const r of requests) {
      expect(r.headers['x-api-key']).toBe('test-key');
      expect(r.headers['content-type']).toBe('application/json');
      expect(r.body.id).toBe(id);
    }
    expect(warn).not.toHaveBeenCalled();
  });

  it('counts an error status as not delivered', async () => {
    status = 401;
    await traceOnce();
    expect(warn.mock.calls.map((c) => String(c[0])).join('\n')).toContain('2 failed');
  });
});
