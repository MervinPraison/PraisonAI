/** The servers for this machine do not answer a web page whose own name points here. */
import * as http from 'http';
import { A2A, AgentOS, AGUI } from '../../../src';

const agent = { name: 'helper', chat: async (message: string) => `heard ${message}` };
let port: number;
let stop: () => Promise<void>;

const ask = (headers: Record<string, string>, path: string, body: object) => new Promise<number>((resolve, reject) => {
  const request = http.request({ host: '127.0.0.1', port, path, method: 'POST', headers: { 'content-type': 'application/json', ...headers } }, (response) => {
    response.resume().on('end', () => resolve(response.statusCode!));
  });
  request.on('error', reject);
  request.end(JSON.stringify(body));
});
const started = (server: any, field: string) => {
  port = server[field].address().port;
  stop = () => server.stop();
};

const servers: Array<[string, string, object, (options: object) => Promise<void>]> = [
  ['A2A', '/a2a', { jsonrpc: '2.0', id: 1, method: 'message/send', params: { message: { role: 'user', parts: [{ text: 'hi' }] } } }, async (options) => {
    const server = new A2A({ agent, ...options });
    await server.serve({ port: 0 });
    started(server, 'server');
  }],
  ['AGUI', '/agui', { messages: [{ role: 'user', content: 'hi' }] }, async (options) => {
    const server = new AGUI({ agent, ...options });
    await server.serve({ port: 0 });
    started(server, 'server');
  }],
  ['AgentOS', '/api/chat', { message: 'hi' }, async (options) => {
    const server = new AgentOS({ agents: [agent], config: { port: 0, ...options } });
    await server.serve();
    started(server, '_server');
  }],
];

beforeEach(() => { jest.spyOn(console, 'log').mockImplementation(() => {}); });
afterEach(async () => {
  jest.restoreAllMocks();
  await stop();
});

describe.each(servers)('%s', (_name, path, body, serve) => {
  it('answers programs and pages of this machine only', async () => {
    await serve({});
    const page = (host: string) => ({ host, origin: `http://${host}` });
    expect(await ask(page(`page.example:${port}`), path, body)).toBe(403);
    expect(await ask({ host: `page.example:${port}`, origin: 'null' }, path, body)).toBe(403);
    for (const host of [`localhost:${port}`, `app.localhost:${port}`, `127.0.0.1:${port}`, `[::1]:${port}`]) {
      expect(await ask(page(host), path, body)).toBe(200);
    }
    // A program that knows this machine by another name, and a proxy in front of the server.
    expect(await ask({ host: `host.docker.internal:${port}` }, path, body)).toBe(200);
    expect(await ask({ host: 'app.example', origin: 'https://app.example' }, path, body)).toBe(200);
  });

  it('answers the sites that were chosen', async () => {
    await serve({ corsOrigins: ['http://page.example'] });
    expect(await ask({ host: `here.example:${port}`, origin: 'http://page.example' }, path, body)).toBe(200);
  });
});
