/** Signing in to an MCP server, against the official SDK's own authorization server. */
import * as fs from 'node:fs';
import * as net from 'node:net';
import * as os from 'node:os';
import * as path from 'node:path';
import { createMCP } from '../../src/ai/mcp';
import { finishMCPAuth, MCPClient } from '../../src/mcp';
import { MCPAuthStorage } from '../../src/mcp/oauth';
import { MCP } from '../../src/tools/mcp';
import { startOAuthServer } from '../helpers/oauth-mcp-server';

let server: Awaited<ReturnType<typeof startOAuthServer>>;
let home: string;
let redirectUri: string;
const saved = process.env.PRAISONAI_HOME;
const opened: MCP[] = [];

beforeEach(async () => {
  server = await startOAuthServer();
  home = process.env.PRAISONAI_HOME = fs.mkdtempSync(path.join(os.tmpdir(), 'praison-oauth-'));
  const probe = net.createServer().listen(0, '127.0.0.1');
  await new Promise(resolve => probe.once('listening', resolve));
  redirectUri = `http://127.0.0.1:${(probe.address() as net.AddressInfo).port}/callback`;
  await new Promise(resolve => probe.close(resolve));
});
afterEach(async () => {
  await Promise.all(opened.splice(0).map(mcp => mcp.close()));
  await server.close();
  if (saved === undefined) delete process.env.PRAISONAI_HOME;
  else process.env.PRAISONAI_HOME = saved;
  fs.rmSync(home, { recursive: true, force: true });
});

/** What a browser and a person who agrees do. */
const browse = async (url: URL) => { void fetch(url).then(res => res.text()); };
const file = () => JSON.parse(fs.readFileSync(path.join(home, 'mcp-auth.json'), 'utf8'));
async function open(options: object, url = `${server.base}/mcp`): Promise<MCP> {
  const mcp = new MCP(url, options);
  opened.push(mcp);
  await mcp.initialize();
  return mcp;
}

it.each(['/mcp', '/mcp/sse'])('MCP signs in once at %s, keeps the login and uses it without the option', async (at) => {
  const url = server.base + at;
  const mcp = await open({ oauth: { openBrowser: browse, redirectUri } }, url);
  expect(await mcp.tools[0].run()).toBe('pong');
  expect(server.seen).toEqual({ registrations: 1, logins: 1, refreshes: 0 });

  // The format of the Python SDK, readable by its owner only.
  expect(file()[url]).toMatchObject({
    server_url: url,
    tokens: { access_token: expect.any(String), expires_at: expect.any(Number), token_endpoint: `${server.base}/token` },
    client_info: { client_id: expect.any(String) },
  });
  if (process.platform !== 'win32') expect(fs.statSync(path.join(home, 'mcp-auth.json')).mode & 0o077).toBe(0);
  expect(JSON.stringify(mcp)).not.toContain(file()[url].tokens.access_token);

  expect(await (await open({}, url)).tools[0].run()).toBe('pong');
  expect(server.seen.logins).toBe(1);
  await expect(open({ oauth: false }, url)).rejects.toThrow('Failed to initialize');
});

it('MCPClient and createMCP sign in too', async () => {
  const oauth = { openBrowser: browse, redirectUri, name: 'mine' };
  const client = new MCPClient({ serverUrl: `${server.base}/mcp`, oauth });
  expect((await client.callTool('ping')).content[0].text).toBe('pong');
  await client.disconnect();
  expect(Object.keys(file())).toEqual(['mine']);
  fs.rmSync(path.join(home, 'mcp-auth.json'));
  const mcp = await createMCP({ transport: { type: 'http', url: `${server.base}/mcp`, oauth } });
  expect((await (await mcp.tools()).ping.execute({})).content[0].text).toBe('pong');
  await mcp.close();
  expect(server.seen.logins).toBe(2);
});

it('refreshes an expired token for calls that run together, without a new sign-in', async () => {
  const mcp = await open({ oauth: { openBrowser: browse, redirectUri } });
  server.expire();
  const answers = await Promise.all([1, 2, 3, 4].map(() => mcp.tools[0].run()));
  expect(answers).toEqual(['pong', 'pong', 'pong', 'pong']);
  expect(server.seen).toMatchObject({ registrations: 1, logins: 1 });
  expect(server.seen.refreshes).toBeLessThan(4);
});

it('refreshes again and again when the refresh token stays the same', async () => {
  await server.close();
  server = await startOAuthServer({ sameRefreshToken: true });
  const mcp = await open({ oauth: { openBrowser: browse, redirectUri } });
  for (const round of [1, 2, 3]) {
    server.expire();
    expect(await Promise.all([1, 2, 3].map(() => mcp.tools[0].run()))).toEqual(['pong', 'pong', 'pong']);
    expect(server.seen).toMatchObject({ logins: 1, refreshes: round });
  }
});

it('asks to sign in again, once, when the login has ended', async () => {
  const mcp = await open({ oauth: { openBrowser: browse, redirectUri } });
  server.expire(true);
  expect(await Promise.all([1, 2, 3].map(() => mcp.tools[0].run()))).toEqual(['pong', 'pong', 'pong']);
  expect(server.seen.logins).toBe(2);
});

it('gives the address to a web app, which finishes the sign-in in another request', async () => {
  const oauth = { openBrowser: false, redirectUri: 'https://app.example.com/callback' };
  const error: any = await open({ oauth }).catch(e => e);
  expect(error.cause.name).toBe('InteractiveAuthRequired');
  const answer = await fetch(error.cause.authorizationUrl, { redirect: 'manual' });
  const back = new URL(answer.headers.get('location')!);
  expect(back.origin).toBe('https://app.example.com');
  await finishMCPAuth(`${server.base}/mcp`, back.searchParams.get('code')!, oauth);
  expect(await (await open({ oauth })).tools[0].run()).toBe('pong');
});

it('reports a refusal, a person who does not answer and an address in use', async () => {
  const refuse = async (url: URL) => {
    const state = url.searchParams.get('state')!;
    // A stranger's redirect changes nothing.
    expect((await fetch(`${redirectUri}?code=x&state=wrong`)).status).toBe(409);
    void fetch(`${redirectUri}?error=access_denied&state=${state}`).then(res => res.text());
  };
  await expect(open({ oauth: { openBrowser: refuse, redirectUri } })).rejects.toThrow('access_denied');
  await expect(open({ oauth: { openBrowser: () => {}, redirectUri, callbackTimeout: 50 } })).rejects.toThrow('Nobody signed in');
  const other = net.createServer().listen(Number(new URL(redirectUri).port), '127.0.0.1');
  await new Promise(resolve => other.once('listening', resolve));
  await expect(open({ oauth: { openBrowser: browse, redirectUri } })).rejects.toThrow('EADDRINUSE');
  await new Promise(resolve => other.close(resolve));
});

const later: Array<[string, () => Promise<void>]> = [
  ...[1, 2, 3, 5, 8].map((ticks): [string, () => Promise<void>] => [`${ticks} microtasks`, async () => { for (let i = 0; i < ticks; i++) await null; }]),
  ...[0, 20].map((ms): [string, () => Promise<void>] => [`a timer of ${ms} ms`, () => new Promise((resolve) => { setTimeout(resolve, ms); })]),
];
describe.each(later)('when the login takes %s longer to be saved', (_name, wait) => {
  beforeEach(() => {
    const { update } = MCPAuthStorage.prototype;
    jest.spyOn(MCPAuthStorage.prototype, 'update').mockImplementation(async function (this: MCPAuthStorage, ...args) {
      await wait();
      await update.apply(this, args);
      await wait();
    });
  });
  afterEach(() => { jest.restoreAllMocks(); });

  it.each([false, true])('calls that run together share a refresh (same refresh token: %s)', async (sameRefreshToken) => {
    await server.close();
    server = await startOAuthServer({ sameRefreshToken });
    const one = await open({ oauth: { openBrowser: browse, redirectUri } });
    const two = await open({ oauth: { openBrowser: browse, redirectUri } });
    for (let round = 0; round < 3; round++) {
      server.expire();
      const calls = [one, two, one, two, one, two].map((mcp) => mcp.tools[0].run());
      expect(await Promise.all(calls)).toEqual(Array(6).fill('pong'));
    }
    expect(server.seen.logins).toBe(1);
  });

  it('a login that has ended is asked for once', async () => {
    const mcp = await open({ oauth: { openBrowser: browse, redirectUri } });
    server.expire(true);
    expect(await Promise.all([1, 2, 3].map(() => mcp.tools[0].run()))).toEqual(['pong', 'pong', 'pong']);
    expect(server.seen.logins).toBe(2);
  });
});
