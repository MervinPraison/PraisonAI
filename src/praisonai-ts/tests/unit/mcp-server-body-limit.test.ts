import * as http from 'http';
import type { AddressInfo } from 'net';
import { MCPServer } from '../../src/mcp/server';

describe('MCPServer HTTP body limit', () => {
  let server: MCPServer;
  let port: number;
  const start = async (config: object = {}) => {
    server = new MCPServer({
      tools: [{ name: 'echo', description: 'e', inputSchema: { type: 'object', properties: {} }, handler: async (p) => p.text }],
      ...config,
    });
    await server.startHttp(0);
    port = ((server as any).httpServer.address() as AddressInfo).port;
  };
  afterEach(() => server.stop());

  /** Sends `parts` as separate writes; `length` sets Content-Length, otherwise the body is chunked. */
  const post = (parts: Array<string | Buffer>, length?: number) => new Promise<{ status: number; body: any }>((resolve, reject) => {
    const req = http.request({ port, host: '127.0.0.1', method: 'POST', headers: length ? { 'content-length': length } : {} }, (res) => {
      let text = '';
      res.on('data', (c) => { text += c; });
      res.on('end', () => resolve({ status: res.statusCode!, body: JSON.parse(text) }));
    });
    req.on('error', reject);
    for (const part of parts) req.write(part);
    // A declared but unfinished body: the answer must not wait for the rest.
    if (!length) req.end();
  });
  const call = (text: string) => JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'tools/call', params: { name: 'echo', arguments: { text } } });

  it('refuses a body above the limit, declared or not', async () => {
    await start({ maxBodyBytes: 1000 });
    expect((await post(['{'], 5000)).status).toBe(413);
    const refused = await post([call('x'.repeat(600)), 'x'.repeat(600)]);
    expect(refused).toEqual({ status: 413, body: { error: 'Request body exceeds 1000 bytes' } });
    expect((await post([call('small')])).status).toBe(200);
  });

  it('accepts a large body under the default limit and a character split between chunks', async () => {
    await start();
    expect((await post([call('x'.repeat(2_000_000))])).status).toBe(200);
    const bytes = Buffer.from(call('café'));
    const cut = bytes.indexOf(0xc3) + 1;
    const { body } = await post([bytes.subarray(0, cut), bytes.subarray(cut)]);
    expect(JSON.stringify(body)).toContain('café');
  });
});
