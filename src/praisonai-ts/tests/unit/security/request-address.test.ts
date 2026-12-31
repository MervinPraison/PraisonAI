/** A server answers a request whose address is not a valid one, and goes on. */
import * as net from 'net';
import * as os from 'os';
import * as path from 'path';
import { startWebhookServer } from '../../../src/bots/http';
import { WebSocketGateway } from '../../../src/gateway/server';
import { MCPOAuthProvider } from '../../../src/mcp/oauth';
import { MCPServer } from '../../../src/mcp/server';

const agent = { name: 'helper', chat: async (message: string) => `heard ${message}` };

/** The status line that `text` is answered with. `reset` breaks the connection off as soon as it comes. */
const ask = (port: number, text: string, reset = false) => new Promise<string>((resolve) => {
  let answer = '';
  const socket = net.connect(port, '127.0.0.1', () => socket.write(text));
  socket.setTimeout(20_000, () => socket.destroy());
  socket.on('data', (data) => {
    answer += data;
    if (reset) socket.resetAndDestroy();
  });
  socket.on('error', () => undefined);
  socket.on('close', () => resolve(answer.split('\r\n')[0]));
});
const get = (target: string) => `GET ${target} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n`;
const upgrade = (target: string) =>
  `GET ${target} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: Upgrade\r\nUpgrade: websocket\r\n`
  + 'Sec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n';

const ODD = ['//', 'http://['];

it('the gateway', async () => {
  const gateway = new WebSocketGateway({ port: 0, agents: [agent] });
  await gateway.start();
  try {
    for (const target of ODD) {
      expect(await ask(gateway.port, get(target))).toBe('HTTP/1.1 404 Not Found');
      expect(await ask(gateway.port, upgrade(target))).toBe('HTTP/1.1 404 Not Found');
    }
    expect(await ask(gateway.port, get('/health'))).toBe('HTTP/1.1 200 OK');
  } finally {
    await gateway.stop();
  }
});

it('the gateway, when a client breaks off a refused WebSocket', async () => {
  const problems: unknown[] = [];
  const note = (error: unknown) => problems.push(error);
  process.on('uncaughtException', note);
  const gateway = new WebSocketGateway({ port: 0, agents: [agent] });
  await gateway.start();
  try {
    await ask(gateway.port, upgrade('/elsewhere'), true);
    await new Promise((resolve) => setTimeout(resolve, 50));
    expect(problems).toEqual([]);
    expect(await ask(gateway.port, get('/health'))).toBe('HTTP/1.1 200 OK');
  } finally {
    process.off('uncaughtException', note);
    await gateway.stop();
  }
});

it('the webhook server of a bot', async () => {
  const server = await startWebhookServer(async () => new Response('ok'), {
    host: '127.0.0.1', port: 0, path: '/hook', secret: 'secret', name: 'test',
  });
  try {
    for (const target of ODD) expect(await ask(server.port, get(target))).toBe('HTTP/1.1 404 Not Found');
    expect(await ask(server.port, get('/health'))).toBe('HTTP/1.1 200 OK');
  } finally {
    await server.close();
  }
});

it('the MCP server', async () => {
  const server = new MCPServer({ agents: [agent] });
  await server.start({ port: 0 });
  try {
    const port = Number(new URL(server.url!).port);
    for (const target of ODD) expect(await ask(port, get(target))).toBe('HTTP/1.1 404 Not Found');
  } finally {
    await server.stop();
  }
});

it('the address a sign-in comes back to', async () => {
  const free = net.createServer().listen(0, '127.0.0.1');
  await new Promise((resolve) => free.once('listening', resolve));
  const { port } = free.address() as net.AddressInfo;
  await new Promise((resolve) => free.close(resolve));
  const provider = new MCPOAuthProvider('http://mcp.example/', {
    redirectUri: `http://127.0.0.1:${port}/callback`, openBrowser: () => undefined,
    storageFile: path.join(os.tmpdir(), `request-address-${process.pid}.json`),
  });
  await provider.redirectToAuthorization(new URL('http://login.example/?state=abc&code_challenge=x'));
  const finished = provider.completeLogin(async (code) => { expect(code).toBe('42'); });
  for (const target of ODD) expect(await ask(port, get(target))).toBe('HTTP/1.1 404 Not Found');
  expect(await ask(port, get('/callback?state=abc&code=42'))).toBe('HTTP/1.1 200 OK');
  await finished;
});
