/** `gateway status`, asked of a real gateway and of what is none. */
import { createServer, type RequestListener, type Server } from 'http';
import * as net from 'net';
import { Agent, Bot } from '../../../src/index';
import { duration, statusRequest } from '../../../src/cli/features/gateway-status';
import { WebSocketGateway, type WebSocketGatewayOptions } from '../../../src/gateway/server';
import { GatewayPIDLock } from '../../../src/gateway/pid-lock';
import { runCli } from '../../helpers/run-cli';

const env = { ...process.env };
let gateway: WebSocketGateway | undefined;
let server: Server | net.Server | undefined;
const status = (port: number, ...more: string[]) => runCli('gateway', 'status', '--port', String(port), ...more);
const agent = (name: string) => new Agent({ name, instructions: 'You help.', apiKey: 'dummy', verbose: false });
const start = async (options: WebSocketGatewayOptions = {}) => {
  gateway = new WebSocketGateway({ port: 0, agents: [agent('support'), agent('sales')], ...options });
  await gateway.start();
  return gateway.port;
};
const listen = (one: Server | net.Server) => new Promise<number>((done) => {
  server = one.listen(0, '127.0.0.1', () => done((one.address() as net.AddressInfo).port));
});
const serve = (listener: RequestListener) => listen(createServer(listener));

beforeEach(() => { delete process.env.GATEWAY_AUTH_TOKEN; });
afterEach(async () => {
  process.env = { ...env };
  await gateway?.stop();
  gateway = undefined;
  (server as Server | undefined)?.closeAllConnections?.();
  await new Promise((done) => (server?.listening ? server.close(done) : done(undefined)));
});

describe('praisonai-ts gateway status', () => {
  it('says since when it runs, and with which agents and bots', async () => {
    const running = Object.assign(new Bot('telegram', { token: '1:a' }), { start: async () => undefined, stop: async () => undefined });
    Object.defineProperty(running, 'isRunning', { value: true });
    const port = await start({ channels: [running, Object.assign(new Bot('slack', { token: 'x' }), { start: async () => undefined })] });
    const lock = new GatewayPIDLock({ port });
    await lock.acquireLock();
    try {
      const { out, code, err } = await status(port);
      expect(out.split('\n')).toEqual([
        `Gateway http://127.0.0.1:${port} is running (healthy, up 0s, PID ${process.pid})`,
        '  Agents: support, sales', '  Sessions: 0, clients: 0', '  ✓ telegram', '  ✗ slack is not running', '',
      ]);
      expect({ code, err }).toEqual({ code: 0, err: '' });
      expect((await status(port, '--json')).json).toEqual({
        host: '127.0.0.1', port, reachable: true, status: 'healthy', protocol_version: 1, uptime_s: expect.any(Number), active_sessions: 0, clients: 0,
        agents: 2, channels: { telegram: { running: true }, slack: { running: false } }, pid: process.pid,
      });
    } finally {
      lock.releaseLock();
    }
  });

  it('says what is needed to see more', async () => {
    const port = await start({ authToken: 'right-token', authScopes: { 'right-token': ['read'], 'writes-only': ['write'] } });
    const first = `Gateway http://127.0.0.1:${port} is running (healthy)\n`;
    expect(await status(port)).toMatchObject({ code: 0, out: `${first}Set GATEWAY_AUTH_TOKEN to see more.\n` });
    expect((await status(port, '--json')).json).toEqual({
      host: '127.0.0.1', port, reachable: true, status: 'healthy', protocol_version: null, uptime_s: null, active_sessions: null, clients: null, agents: null, channels: null, pid: null,
    });
    process.env.GATEWAY_AUTH_TOKEN = 'wrong-token';
    expect(await status(port)).toMatchObject({ code: 0, out: `${first}The gateway does not accept GATEWAY_AUTH_TOKEN.\n` });
    process.env.GATEWAY_AUTH_TOKEN = 'writes-only';
    expect(await status(port)).toMatchObject({ code: 0, out: `${first}GATEWAY_AUTH_TOKEN may not read more.\n` });
    process.env.GATEWAY_AUTH_TOKEN = 'right-token';
    expect((await status(port)).out).toContain('  Agents: support, sales\n');
  });

  it('asks a gateway that listens on every address at the one of this machine', async () => {
    process.env.GATEWAY_AUTH_TOKEN = 'right-token';
    const port = await start({ host: '0.0.0.0' });
    const { out, code } = await status(port, '--host', '0.0.0.0');
    expect({ out, code }).toEqual({ code: 0, out: expect.stringMatching(new RegExp(`^Gateway http://0\\.0\\.0\\.0:${port} is running \\(healthy, up 0s\\)\n  Agents: support, sales\n`)) });
    expect((await status(port, '--host', '0.0.0.0', '--json')).json).toMatchObject({ host: '0.0.0.0', agents: 2 });
  });

  it('sends the token to this machine only', () => {
    process.env.GATEWAY_AUTH_TOKEN = 'secret';
    const sent = (host: string) => statusRequest({ host, port: 1 }, '/info').headers;
    for (const host of ['127.0.0.1', '::1', 'localhost']) expect(sent(host)).toEqual({ authorization: 'Bearer secret' });
    for (const host of ['192.0.2.1', '0.0.0.0', 'localhost.example', '127.0.0.1.example', '']) expect(sent(host)).toEqual({});
  });

  it('says that nothing answers', async () => {
    const port = await listen(net.createServer());
    await new Promise((done) => server!.close(done));
    expect(await status(port)).toMatchObject({ code: 1, out: `No gateway answers at http://127.0.0.1:${port} (ECONNREFUSED).\n` });
    expect(await status(port, '--json')).toMatchObject({ code: 1, json: { reachable: false, status: null, pid: null } });
    // Its process may hang, or be about to start.
    const lock = new GatewayPIDLock({ port });
    await lock.acquireLock();
    expect((await status(port)).out).toContain(`(ECONNREFUSED). Its process runs (PID ${process.pid}).`);
    lock.releaseLock();
  });

  it.each<[string, RequestListener]>([
    ['a page', (_req, res) => { res.end('<html>hello</html>'); }],
    ['other JSON', (_req, res) => { res.end('[1]'); }],
    ['null', (_req, res) => { res.end('null'); }],
    ['an error', (_req, res) => { res.writeHead(404).end('{"status":"healthy"}'); }],
    ['a redirect', (_req, res) => { res.writeHead(302, { location: 'http://192.0.2.1/' }).end(); }],
  ])('tells another server from a gateway: %s', async (_name, listener) => {
    const port = await serve(listener);
    expect(await status(port)).toMatchObject({ code: 1, out: `What answers at http://127.0.0.1:${port} is not a gateway.\n` });
    expect((await status(port, '--json')).json).toMatchObject({ reachable: false, status: null });
  });

  it('does not wait for ever', async () => {
    const port = await serve((_req, res) => { res.write('{'); });
    expect(await status(port)).toMatchObject({ code: 1, out: `No gateway answers at http://127.0.0.1:${port} (no answer within 3 seconds).\n` });
  }, 15_000);

  it('reads the answer of a Python gateway, and one that is not healthy', async () => {
    const port = await serve((req, res) => {
      res.end(JSON.stringify(req.url === '/health'
        ? { status: 'degraded', uptime: 8052.7, agents: 1, sessions: 3, clients: 2, channels: { 'tele\u001b[2Jgram': { platform: 'telegram', running: true } } }
        : { name: 'PraisonAI Gateway', version: '1', protocol_version: 1, agents: ['helper'], sessions: 3, clients: 2 }));
    });
    expect(await status(port)).toMatchObject({
      code: 1, out: `Gateway http://127.0.0.1:${port} is running (degraded, up 2h 14m)\n  Agents: helper\n  Sessions: 3, clients: 2\n  ✓ tele[2Jgram\n`,
    });
    expect((await status(port, '--json')).json).toMatchObject({ reachable: true, status: 'degraded', protocol_version: 1, uptime_s: 8052.7, active_sessions: 3 });
  });

  it('writes a time in its two largest units', () => {
    expect([0.4, 59, 60, 3601, 8052, 90061, 86400 * 30].map(duration)).toEqual(['0s', '59s', '1m', '1h', '2h 14m', '1d 1h', '30d']);
  });
});
