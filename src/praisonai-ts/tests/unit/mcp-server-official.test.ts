/** `MCPServer` and `serveAgents()` with clients made with the official MCP SDK, over real HTTP and stdio. */
import { startModelServer } from '../helpers/http-model-server';
import { alarm } from '../helpers/wait';
import { spawnSync } from 'node:child_process';
import * as http from 'node:http';
import * as path from 'node:path';
import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { SSEClientTransport } from '@modelcontextprotocol/sdk/client/sse.js';
import { StdioClientTransport } from '@modelcontextprotocol/sdk/client/stdio.js';
import { StreamableHTTPClientTransport } from '@modelcontextprotocol/sdk/client/streamableHttp.js';
import { ProgressNotificationSchema, ToolListChangedNotificationSchema } from '@modelcontextprotocol/sdk/types.js';
import { z } from 'zod';
import { Agent } from '../../src/agent';
import { ApprovalManager } from '../../src/ai/tool-approval';
import { serveAgents } from '../../src/mcp';
import { MCPSecurity, createApiKeyPolicy, createRateLimitPolicy } from '../../src/mcp/security';
import { MCPServer, type MCPServerConfig } from '../../src/mcp/server';
import { tool } from '../../src/tools/decorator';

const cleanups: Array<() => Promise<unknown>> = [];
afterEach(async () => { for (const cleanup of cleanups.splice(0).reverse()) await cleanup(); });

const text = (value: string) => [{ type: 'text', text: value }];
const empty = { type: 'object' as const, properties: {} };
const add = {
  name: 'add', description: 'Add',
  inputSchema: { type: 'object' as const, properties: { a: { type: 'number' }, b: { type: 'number' } }, required: ['a', 'b'] },
  handler: async ({ a, b }: any) => a + b,
};

async function serve(config: MCPServerConfig = { tools: [add] }): Promise<MCPServer> {
  const server = new MCPServer(config);
  cleanups.push(() => server.stop());
  await server.start({ port: 0 });
  return server;
}
async function connect(url: string, headers: Record<string, string> = {}, kind: 'http' | 'sse' = 'http') {
  const client = new Client({ name: 'test', version: '1.0.0' });
  const options = { requestInit: { headers } };
  const transport = kind === 'sse' ? new SSEClientTransport(new URL(url), options) : new StreamableHTTPClientTransport(new URL(url), options);
  cleanups.push(() => client.close());
  await client.connect(transport as any);
  return { client, transport: transport as StreamableHTTPClientTransport };
}
/** A plain HTTP request, where `Host` and `Origin` can be anything. */
const send = (server: MCPServer, method: string, body?: unknown, headers: Record<string, string> = {}, route = '/mcp') =>
  new Promise<{ status: number; body: any; headers: http.IncomingHttpHeaders }>((resolve, reject) => {
    const req = http.request(new URL(route, server.url), { method, headers: { 'content-type': 'application/json', ...headers } }, (res) => {
      let data = '';
      res.on('data', (chunk) => { data += chunk; });
      res.on('end', () => resolve({ status: res.statusCode!, body: data && data.startsWith('{') || data.startsWith('[') ? JSON.parse(data) : data, headers: res.headers }));
    });
    req.on('error', reject);
    req.end(body === undefined ? undefined : JSON.stringify(body));
  });
const rpc = (method: string, params: object = {}, id: number | undefined = 1) => ({ jsonrpc: '2.0', id, method, params });

describe('sessions and streaming', () => {
  it('gives every client its own session, which the client can end', async () => {
    const seen: Array<string | undefined> = [];
    const server = await serve({ tools: [{ name: 'who', description: 'd', inputSchema: empty, handler: async (_args, context) => { seen.push(context?.sessionId); return 'ok'; } }] });
    const [one, two] = [await connect(server.url!), await connect(server.url!)];
    expect(one.client.getServerVersion()).toMatchObject({ name: 'praisonai-mcp-server' });
    expect(one.transport.sessionId).toBeTruthy();
    expect(two.transport.sessionId).not.toBe(one.transport.sessionId);
    await one.client.callTool({ name: 'who' });
    await two.client.callTool({ name: 'who' });
    expect(seen).toEqual([one.transport.sessionId, two.transport.sessionId]);

    const headers = { 'mcp-session-id': one.transport.sessionId!, accept: 'application/json, text/event-stream' };
    await one.transport.terminateSession();
    expect((await send(server, 'POST', rpc('tools/list'), headers)).status).toBe(404);
    expect((await two.client.listTools()).tools).toHaveLength(1);
  });

  it('starts a session without the global `crypto`, as on Node 18', async () => {
    const own = Object.getOwnPropertyDescriptor(globalThis, 'crypto');
    cleanups.push(async () => {
      if (own) Object.defineProperty(globalThis, 'crypto', own);
      else delete (globalThis as { crypto?: unknown }).crypto;
    });
    Object.defineProperty(globalThis, 'crypto', { value: undefined, writable: true, configurable: true });
    const { client } = await connect((await serve()).url!);
    expect((await client.listTools()).tools).toHaveLength(1);
  });

  it('streams progress while a tool runs, and passes on a cancellation', async () => {
    let finish!: () => void;
    let cancelled!: (reason: unknown) => void;
    let waiting!: () => void;
    const begun = new Promise<void>(resolve => { waiting = resolve; });
    const stopped = new Promise(resolve => { cancelled = resolve; });
    const server = await serve({
      tools: [
        { name: 'count', description: 'd', inputSchema: empty, handler: async (_args, context) => {
          await context?.reportProgress(1, 2, 'half');
          await new Promise<void>(resolve => { finish = resolve; });
          return 'done';
        } },
        { name: 'wait', description: 'd', inputSchema: empty, handler: (_args, context) => new Promise((_resolve, reject) => {
          waiting();
          context!.signal!.addEventListener('abort', () => { cancelled(context!.signal!.reason); reject(new Error('stopped')); });
        }) },
      ],
    });
    const { client } = await connect(server.url!);
    const progress: unknown[] = [];
    // The tool ends only once its first message has arrived.
    const result = await client.callTool({ name: 'count' }, undefined, { onprogress: (p) => { progress.push(p); finish(); } });
    expect(result.content).toEqual(text('done'));
    expect(progress).toEqual([{ progress: 1, total: 2, message: 'half' }]);

    const controller = new AbortController();
    const call = client.callTool({ name: 'wait' }, undefined, { signal: controller.signal });
    void begun.then(() => controller.abort('enough'));
    await expect(call).rejects.toThrow();
    expect(String(await stopped)).toContain('enough');
  });

  it('tells connected clients about a tool that is added later', async () => {
    const server = await serve();
    const { client } = await connect(server.url!);
    const changed = new Promise<void>(resolve => client.setNotificationHandler(ToolListChangedNotificationSchema, () => resolve()));
    await client.ping();
    // The stream for news opens just after the connection does.
    const again = setInterval(() => server.addTool({ name: 'late', description: 'd', execute: async () => 'here' }), 20);
    await changed;
    clearInterval(again);
    expect((await client.listTools()).tools.map(t => t.name)).toEqual(['add', 'late']);
    expect((await client.callTool({ name: 'late' })).content).toEqual(text('here'));
  });

  it('ends a session that nobody uses, but not one with an open stream', async () => {
    const time = alarm(50);
    cleanups.push(async () => time.restore());
    const server = await serve({ tools: [add], sessionTtl: 0.05 });
    const start = await send(server, 'POST', rpc('initialize', { protocolVersion: '2025-06-18', capabilities: {}, clientInfo: { name: 'x', version: '1' } }),
      { accept: 'application/json, text/event-stream' });
    const headers = { 'mcp-session-id': start.headers['mcp-session-id'] as string, accept: 'application/json, text/event-stream' };
    expect((await send(server, 'POST', rpc('ping'), headers)).status).toBe(200);
    const { client } = await connect(server.url!.replace(/mcp$/, 'sse'), {}, 'sse');
    await time.ring();
    expect((await send(server, 'POST', rpc('ping'), headers)).status).toBe(404);
    await expect(client.ping()).resolves.toEqual({});
  });

  it('refuses more sessions than allowed', async () => {
    const server = await serve({ tools: [add], maxSessions: 1 });
    await connect(server.url!);
    await expect(connect(server.url!)).rejects.toThrow(/Too many active sessions/);
  });

  it('serves the older SSE clients', async () => {
    const server = await serve();
    const { client } = await connect(server.url!.replace(/mcp$/, 'sse'), {}, 'sse');
    expect((await client.callTool({ name: 'add', arguments: { a: 2, b: 3 } })).content).toEqual(text('5'));
  });

  it('stops while clients are connected, and can start again', async () => {
    const server = await serve();
    await connect(server.url!);
    await connect(server.url!.replace(/mcp$/, 'sse'), {}, 'sse');
    await server.stop();
    expect([server.isRunning(), server.url]).toEqual([false, undefined]);
    await server.start({ port: 0 });
    const { client } = await connect(server.url!);
    expect((await client.listTools()).tools).toHaveLength(1);
  });

  it('says when the port is taken', async () => {
    const server = await serve();
    const other = new MCPServer({ port: Number(new URL(server.url!).port) });
    await expect(other.start()).rejects.toThrow(/EADDRINUSE/);
    expect(other.isRunning()).toBe(false);
  });
});

describe('plain JSON-RPC clients', () => {
  it('answers requests with JSON, and notifications with nothing', async () => {
    const server = await serve();
    const start = await send(server, 'POST', rpc('initialize', { protocolVersion: '2025-06-18' }));
    expect(start.body.result.protocolVersion).toBe('2025-06-18');
    expect((await send(server, 'POST', rpc('initialize', { protocolVersion: '1.0' }))).body.result.protocolVersion).toBe('2025-11-25');
    const note = { jsonrpc: '2.0', method: 'notifications/initialized' };
    expect(await send(server, 'POST', note)).toMatchObject({ status: 202, body: '' });
    const batch = await send(server, 'POST', [rpc('ping', {}, 1), note, rpc('nope', {}, 2)]);
    expect(batch.body).toEqual([{ jsonrpc: '2.0', id: 1, result: {} }, { jsonrpc: '2.0', id: 2, error: { code: -32601, message: 'Method not found: nope' } }]);
    expect((await send(server, 'GET')).status).toBe(405);
    expect((await send(server, 'GET', undefined, {}, '/health')).body).toEqual({ status: 'ok', server: 'praisonai-mcp-server' });
  });
});

describe('tools', () => {
  it('publishes everything that an Agent takes as a tool', async () => {
    const double = (n: number) => Number(n) * 2;
    const greet = tool({ name: 'greet', description: 'Greet', parameters: z.object({ name: z.string().describe('Who') }), execute: async ({ name }) => ({ hello: name }) });
    const server = await serve({ tools: [add, double, greet] });
    const { client } = await connect(server.url!);
    const tools = Object.fromEntries((await client.listTools()).tools.map(t => [t.name, t]));
    expect(Object.keys(tools)).toEqual(['add', 'double', 'greet']);
    expect(tools.greet).toMatchObject({ description: 'Greet', inputSchema: { type: 'object', properties: { name: { type: 'string', description: 'Who' } }, required: ['name'] } });
    expect((await client.callTool({ name: 'double', arguments: { n: 4 } })).content).toEqual(text('8'));
    expect((await client.callTool({ name: 'greet', arguments: { name: 'Ann' } })).content).toEqual(text('{"hello":"Ann"}'));
    expect(() => new MCPServer({ tools: [{ type: 'function', function: { name: 'empty' } }] })).toThrow(/no function to run/);
  });

  it('reports a failed tool as a result, and an unknown one as an error', async () => {
    const server = await serve({ tools: [add, { name: 'boom', description: 'd', inputSchema: empty, handler: async () => { throw new Error('no luck'); } }] });
    const { client } = await connect(server.url!);
    expect(await client.callTool({ name: 'boom' })).toEqual({ content: text('no luck'), isError: true });
    expect(await client.callTool({ name: 'add', arguments: { a: 1 } })).toMatchObject({ isError: true, content: [{ text: expect.stringContaining('b') }] });
    await expect(client.callTool({ name: 'nope' })).rejects.toMatchObject({ code: -32602, message: expect.stringContaining('Tool not found: nope') });
  });

  it('sends a complete MCP result and structured content as they are', async () => {
    const picture = { content: [{ type: 'image', data: 'AAAA', mimeType: 'image/png' }] };
    const server = await serve({
      tools: [
        { name: 'picture', description: 'd', inputSchema: empty, annotations: { readOnlyHint: true }, handler: async () => picture },
        { name: 'sum', description: 'd', inputSchema: empty, outputSchema: { type: 'object', properties: { total: { type: 'number' } }, required: ['total'] }, handler: async () => ({ total: 3 }) },
        { name: 'nothing', description: 'd', inputSchema: empty, handler: async () => undefined },
      ],
    });
    const { client } = await connect(server.url!);
    expect((await client.listTools()).tools[0].annotations).toEqual({ readOnlyHint: true });
    expect(await client.callTool({ name: 'picture' })).toEqual(picture);
    expect((await client.callTool({ name: 'sum' })).structuredContent).toEqual({ total: 3 });
    expect((await client.callTool({ name: 'nothing' })).content).toEqual(text(''));
  });

  it('serves resources and prompts', async () => {
    const server = await serve({
      resources: [{ uri: 'notes://1', name: 'one', handler: async () => ({ contents: [{ uri: 'notes://1', text: 'note' }] }) }],
      prompts: [{ name: 'review', arguments: [{ name: 'what', required: true }], handler: async ({ what }) => ({ messages: [{ role: 'user', content: { type: 'text', text: `Review ${what}` } }] }) }],
    });
    const { client } = await connect(server.url!);
    expect((await client.listResources()).resources).toEqual([{ uri: 'notes://1', name: 'one' }]);
    expect((await client.readResource({ uri: 'notes://1' })).contents).toEqual([{ uri: 'notes://1', text: 'note' }]);
    expect((await client.listPrompts()).prompts[0].name).toBe('review');
    expect((await client.getPrompt({ name: 'review', arguments: { what: 'it' } })).messages[0].content).toEqual({ type: 'text', text: 'Review it' });
    await expect(client.readResource({ uri: 'notes://2' })).rejects.toThrow(/Resource not found/);
  });

  it('offers the tools of an agent, with the agent’s approval', async () => {
    const approvals = new ApprovalManager();
    approvals.onApprovalRequest(async ({ input }: any) => input.city !== 'Rome');
    const weather = tool({ name: 'weather', description: 'Weather', parameters: z.object({ city: z.string() }), execute: async ({ city }) => `Sunny in ${city}` });
    const agent = new Agent({ name: 'Helper', instructions: 'Help', apiKey: 'test', tools: [weather, function ping() { return 'pong'; }], approval: approvals });
    const server = await serve({ agent });
    const { client } = await connect(server.url!);
    expect((await client.listTools()).tools.map(t => t.name)).toEqual(['weather', 'ping']);
    expect((await client.callTool({ name: 'weather', arguments: { city: 'Paris' } })).content).toEqual(text('Sunny in Paris'));
    expect(await client.callTool({ name: 'weather', arguments: { city: 'Rome' } })).toMatchObject({ isError: true, content: [{ text: expect.stringContaining('denied') }] });
  });
});

describe('serveAgents', () => {
  it('publishes each agent, with one conversation per session_id', async () => {
    const model = await startModelServer((request: any, index: number) => ({ text: `answer ${index}` }));
    cleanups.push(() => model.close());
    const agent = (name: string, instructions: string) => new Agent({ name, instructions, apiKey: 'test', baseURL: model.url, stream: false, verbose: false } as any);
    const server = await serveAgents([agent('Support Desk', 'You help.\nBe kind.'), agent('support-desk', 'Other')], { port: 0 });
    cleanups.push(() => server.stop());
    const { client } = await connect(server.url!);
    const { tools } = await client.listTools();
    expect(tools.map(t => t.name)).toEqual(['ask_support_desk', 'ask_support_desk_2', 'list_agents']);
    expect(tools[0]).toMatchObject({ description: 'Ask the Support Desk agent.', inputSchema: { required: ['message'] } });
    expect(JSON.parse((await client.callTool({ name: 'list_agents' }) as any).content[0].text)).toEqual({
      agents: [{ name: 'Support Desk', description: 'You help.' }, { name: 'support-desk', description: 'Other' }],
    });

    const ask = (name: string, args: object) => client.callTool({ name, arguments: { message: 'hi', ...args } }) as Promise<any>;
    const first = await ask('ask_support_desk', {});
    expect(first).toMatchObject({ content: text('answer 0'), structuredContent: { status: 'ok', session_id: expect.any(String) } });
    const { session_id } = first.structuredContent;
    await ask('ask_support_desk', { session_id });
    await ask('ask_support_desk', {});
    await ask('ask_support_desk_2', { session_id });
    const turns = model.requests.map((request: any) => request.body.messages.filter((m: any) => m.role !== 'system').length);
    expect(turns).toEqual([1, 3, 1, 1]);
  });

  it('refuses a transport it does not know', async () => {
    await expect(serveAgents([], { transport: 'carrier-pigeon' as any })).rejects.toThrow(/http-stream/);
  });
});

describe('access', () => {
  it('asks every request of a session for the token', async () => {
    const server = await serve({ tools: [add], authToken: 'secret' });
    const { client, transport } = await connect(server.url!, { Authorization: 'Bearer secret' });
    expect((await client.listTools()).tools).toHaveLength(1);
    const headers = { 'mcp-session-id': transport.sessionId!, accept: 'application/json, text/event-stream' };
    for (const method of ['POST', 'GET', 'DELETE']) expect((await send(server, method, method === 'POST' ? rpc('ping') : undefined, headers)).status).toBe(401);
    expect((await send(server, 'GET', undefined, {}, '/sse')).status).toBe(401);
    await expect(connect(server.url!)).rejects.toThrow();
  });

  it('refuses other sites when it has no token', async () => {
    const server = await serve();
    const status = async (headers: Record<string, string>) => (await send(server, 'POST', rpc('ping'), headers)).status;
    expect(await status({ origin: 'https://example.com' })).toBe(403);
    expect(await status({ host: 'example.com' })).toBe(403);
    expect(await status({ origin: 'null' })).toBe(403);
    expect(await status({ origin: 'http://localhost:5173' })).toBe(200);
    expect(await status({ host: 'localhost:1' })).toBe(200);
  });

  it('serves the web origins it is told to', async () => {
    const server = await serve({ tools: [add], allowedOrigins: ['https://app.example.com'] });
    const allowed = await send(server, 'OPTIONS', undefined, { origin: 'https://app.example.com', 'access-control-request-headers': 'mcp-session-id' });
    expect(allowed).toMatchObject({ status: 204, headers: { 'access-control-allow-origin': 'https://app.example.com', 'access-control-allow-headers': 'mcp-session-id' } });
    expect((await send(server, 'POST', rpc('ping'), { origin: 'https://app.example.com' })).status).toBe(200);
    expect((await send(server, 'POST', rpc('ping'), { origin: 'https://example.com' })).status).toBe(403);
    expect((await send(server, 'POST', rpc('ping'), { host: 'app.example.com' })).status).toBe(200);
    expect((await send(server, 'POST', rpc('ping'), { host: 'example.com' })).status).toBe(403);
  });

  it('applies the policies of `security`', async () => {
    const refused: string[] = [];
    const security = new MCPSecurity({ onViolation: (policy, request, result) => refused.push(`${policy.name}: ${result.reason} (${request.ip})`) });
    security.addPolicy(createApiKeyPolicy({ keys: ['key-1'], header: 'X-API-Key' }));
    security.addPolicy(createRateLimitPolicy({ requests: 2, window: 60_000, keyExtractor: request => String(request.headers?.['x-user']) }));
    const server = await serve({ tools: [add], security });
    const status = async (headers: Record<string, string>) => (await send(server, 'POST', rpc('ping'), headers)).status;
    expect(await status({})).toBe(401);
    expect(await status({ 'x-api-key': 'key-2' })).toBe(401);
    const ann = { 'x-api-key': 'key-1', 'x-user': 'ann' };
    expect([await status(ann), await status(ann), await status(ann)]).toEqual([200, 200, 429]);
    expect(await status({ ...ann, 'x-user': 'bob' })).toBe(200);
    expect(refused).toEqual([
      'api-key: Authentication required (127.0.0.1)', 'api-key: Invalid credentials (127.0.0.1)', 'rate-limit: Rate limit exceeded (127.0.0.1)',
    ]);
    expect(JSON.stringify(security)).not.toContain('key-1');
  });

  it('asks for one of the `apiKeys` when no policy checks the caller', async () => {
    const security = new MCPSecurity({ apiKeys: ['key-1'], policies: [createRateLimitPolicy({ requests: 2, window: 60_000 })] });
    expect(security.requiresAuthentication).toBe(true);
    const server = await serve({ tools: [add], security });
    const status = async (headers: Record<string, string>) => (await send(server, 'POST', rpc('ping'), headers)).status;
    // Strangers do not use up the rate limit.
    expect([await status({}), await status({ 'x-api-key': 'key-2' }), await status({ authorization: 'Bearer key-2' })]).toEqual([401, 401, 401]);
    expect([await status({ 'x-api-key': 'key-1' }), await status({ authorization: 'Bearer key-1' })]).toEqual([200, 200]);
    security.removeApiKey('key-1');
    expect(await status({ 'x-api-key': 'key-1' })).toBe(401);
  });

  it('leaves the `apiKeys` to a policy that checks the caller', async () => {
    const allowed = async (config: ConstructorParameters<typeof MCPSecurity>[0], headers = {}) =>
      (await new MCPSecurity({ apiKeys: ['k'], ...config }).check({ headers, path: '/mcp' })).allowed;
    const own = (type: 'authentication' | 'ip-filter', context?: { authenticated: boolean }) =>
      ({ policies: [{ name: 'own', type, validate: () => ({ allowed: true, context }) }] });
    expect(await allowed(own('authentication'))).toBe(true);
    expect(await allowed(own('ip-filter', { authenticated: true }))).toBe(true);
    expect(await allowed(own('ip-filter'))).toBe(false);
    expect(await allowed(own('ip-filter'), { 'x-api-key': 'k' })).toBe(true);
    expect(await allowed({ policies: [{ name: 'admin', type: 'authenticate', auth: { method: 'api-key' }, match: { path: '/admin' } }] })).toBe(true);
    // A list without a key in it is not the same as no list.
    const warned = jest.spyOn(console, 'warn').mockImplementation(() => {});
    expect(await allowed({ apiKeys: [] })).toBe(false);
    warned.mockRestore();
    expect(await allowed({ apiKeys: undefined })).toBe(true);
    const added = new MCPSecurity();
    added.addApiKey('k');
    expect(await added.check({})).toMatchObject({ allowed: false, code: 401 });
  });

  it('runs the documented custom policy, and refuses one that checks nothing', async () => {
    const security = new MCPSecurity();
    security.addPolicy({ name: 'office', type: 'ip-filter', validate: async ({ ip }) => (ip === '10.0.0.1' ? { allowed: true } : { allowed: false, reason: 'IP not whitelisted' }) });
    expect(await security.validate({ ip: '10.0.0.1' })).toMatchObject({ allowed: true });
    expect(await security.validate({ ip: '10.0.0.2' })).toEqual({ allowed: false, reason: 'IP not whitelisted', code: 403 });
    expect(await new MCPSecurity({ policies: [{ name: 'empty', type: 'authorization' }] }).validate({})).toMatchObject({ allowed: false });
  });
});

describe('stdio', () => {
  const program = ['-r', 'ts-node/register/transpile-only', path.join(__dirname, '../fixtures/mcp/praisonai-server.cjs')];

  it('serves a client that starts it, and keeps what tools print away from the protocol', async () => {
    const transport = new StdioClientTransport({ command: process.execPath, args: program, stderr: 'pipe', cwd: path.resolve(__dirname, '../..') });
    let printed = '';
    transport.stderr!.on('data', (chunk) => { printed += chunk; });
    const client = new Client({ name: 'test', version: '1.0.0' });
    const errors: Error[] = [];
    client.onerror = (error) => { errors.push(error); };
    cleanups.push(() => client.close());
    await client.connect(transport);
    expect((await client.callTool({ name: 'shout', arguments: { text: 'hi' } })).content).toEqual(text('HI'));
    expect(errors).toEqual([]);
    expect(printed).toContain('printed by a tool\nwritten by a tool');
  }, 30_000);

  it('finishes the calls that run and exits when its input ends', () => {
    const run = spawnSync(process.execPath, program, {
      cwd: path.resolve(__dirname, '../..'), encoding: 'utf8', timeout: 30_000,
      input: `${JSON.stringify(rpc('tools/call', { name: 'shout', arguments: { text: 'bye' } }))}\n`,
    });
    expect(run.status).toBe(0);
    expect(JSON.parse(run.stdout)).toEqual({ jsonrpc: '2.0', id: 1, result: { content: text('BYE') } });
  }, 40_000);
});
