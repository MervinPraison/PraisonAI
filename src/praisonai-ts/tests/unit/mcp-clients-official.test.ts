/** Every MCP client of this SDK against servers made with the official MCP SDK. */
import * as os from 'node:os';
import * as path from 'node:path';
import { createMCP } from '../../src/ai/mcp';
import { getApprovalManager } from '../../src/ai/tool-approval';
import { MCPClient } from '../../src/mcp';
import { splitCommand } from '../../src/utils/split-command';
import { MCP } from '../../src/tools/mcp';
import { startOfficialServer, type OfficialServerOptions } from '../helpers/official-mcp-server';

const cleanups: Array<() => Promise<unknown>> = [];
afterEach(async () => { for (const cleanup of cleanups.splice(0).reverse()) await cleanup(); });
async function serve(options?: OfficialServerOptions) {
  const server = await startOfficialServer(options);
  cleanups.push(server.close);
  return server;
}
const local = path.join(__dirname, '../fixtures/mcp/notes-server.cjs');
const command = `"${process.execPath}" "${local}"`;
function track<T extends object>(client: T): T {
  cleanups.push(async () => ('close' in client ? (client as any).close() : (client as any).disconnect()));
  return client;
}
const byName = (mcp: MCP) => Object.fromEntries(mcp.tools.map(tool => [tool.name, tool]));

describe('MCPClient', () => {
  it.each([
    ['the address of the endpoint', '/mcp', {}],
    ['the address of the server, as before', '', {}],
    ['an endpoint with another name', '/api', { path: '/api' }],
    ['the parent of the endpoint, as before', '/v1', { path: '/v1/mcp' }],
    ['an address that ends in /sse', '/sse', {}],
  ])('connects to %s', async (_label, path, options) => {
    const { base } = await serve(options);
    const client = track(new MCPClient({ serverUrl: base + path }));
    await client.connect();
    expect(client.getSession().serverInfo).toMatchObject({ name: 'official', capabilities: { tools: {} } });
    expect((await client.listTools()).map(tool => tool.name)).toContain('add');
    expect(await client.callTool('add', { a: 2, b: 3 })).toEqual({ content: [{ type: 'text', text: '5' }] });
  });

  it('connects over SSE when asked to, with or without the path', async () => {
    const { base, requests } = await serve();
    for (const serverUrl of [base, `${base}/sse`]) {
      requests.length = 0;
      const client = track(new MCPClient({ serverUrl, transport: 'sse' }));
      expect((await client.callTool('add', { a: 1, b: 1 })).content[0].text).toBe('2');
      expect(requests[0].url).toBe('/sse');
    }
  });

  it('sends the key and headers with every request', async () => {
    const { base, requests } = await serve({ token: 'dummy' });
    await expect(new MCPClient({ serverUrl: `${base}/mcp` }).connect()).rejects.toMatchObject({ code: 401 });
    requests.length = 0;
    for (const config of [{ apiKey: 'dummy' }, { headers: { Authorization: 'Bearer dummy' } }, { authProvider: { getAccessToken: async () => 'dummy' } }]) {
      const client = track(new MCPClient({ serverUrl: `${base}/mcp`, ...config }));
      expect((await client.callTool('add', { a: 1, b: 2 })).content[0].text).toBe('3');
      expect(JSON.stringify(client)).not.toContain('dummy');
    }
    expect(requests.every(({ headers }) => headers.authorization === 'Bearer dummy')).toBe(true);
  });

  it('gives agent tools every block of the answer, and an error when the tool failed', async () => {
    const { base } = await serve();
    const client = track(new MCPClient({ serverUrl: base }));
    const tools = Object.fromEntries((await client.getToolsAsAISDK()).map(tool => [tool.function.name, tool]));
    expect(await tools.lines.execute({})).toBe('one\ntwo');
    await expect(tools.fail.execute({})).rejects.toThrow('the disk is full');
    expect(tools.add.function.parameters.properties.a).toEqual({ type: 'number', description: 'First' });
  });

  it('connects again when the server has forgotten the session', async () => {
    const { base, sessions } = await serve({ unknownSession: 404 });
    const client = track(new MCPClient({ serverUrl: base }));
    await client.connect();
    sessions.clear();
    const answers = await Promise.all([client.callTool('add', { a: 1, b: 2 }), client.callTool('add', { a: 3, b: 4 })]);
    expect(answers.map(answer => answer.content[0].text)).toEqual(['3', '7']);
    expect(sessions.size).toBe(1);
  });

  it('starts a command, and lists and reads what the server has', async () => {
    const client = track(new MCPClient({ command: process.execPath, args: [local] }));
    await client.connect();
    expect(client.getSession()).toMatchObject({
      resources: [{ uri: 'notes://today' }], prompts: [{ name: 'review', arguments: [{ name: 'topic' }] }],
    });
    expect((await client.readResource('notes://today')).contents[0].text).toBe('Buy milk');
    expect((await client.getPrompt('review', { topic: 'x' })).messages[0].content.text).toBe('Review x');
  });

  it('hears about tools that are added later', async () => {
    let added!: () => void;
    const { base } = await serve({ setup: server => { added = () => server.registerTool('late', {}, async () => ({ content: [] })); } });
    const client = track(new MCPClient({ serverUrl: base }));
    await client.connect();
    const refreshed = new Promise<void>(resolve => {
      const refresh = client.refreshTools.bind(client);
      client.refreshTools = async () => { await refresh(); resolve(); };
    });
    // The stream for notifications opens right after the handshake.
    await new Promise(resolve => setTimeout(resolve, 100));
    added();
    await refreshed;
    expect((await client.listTools()).map(tool => tool.name)).toContain('late');
  });

  it('keeps the tools it knows when the list cannot be loaded again', async () => {
    const server = await startOfficialServer();
    const client = track(new MCPClient({ serverUrl: server.base }));
    await client.connect();
    await server.close();
    await expect(client.refreshTools()).rejects.toThrow();
    expect(client.getSession().tools.map(tool => tool.name)).toEqual(['add', 'lines', 'fail']);
  });

  it('shows the tools of the last list it asked for, also when an earlier one comes later', async () => {
    const answers: Array<(page: object) => void> = [];
    const client = track(new MCPClient());
    Object.assign(client, { transport: { send: () => new Promise(resolve => answers.push(resolve)), close() {} } });
    const both = [client.refreshTools(), client.refreshTools()];
    answers[1]({ tools: [{ name: 'new' }] });
    await both[1];
    answers[0]({ tools: [{ name: 'old' }] });
    await both[0];
    expect(client.getSession().tools).toEqual([{ name: 'new' }]);
  });
});

describe('MCP', () => {
  it('starts a local server from a command line, with the variables it is given', async () => {
    process.env.GAP_FAKE_SECRET = 'not for the server';
    try {
      const mcp = track(new MCP(`${command} 'two words'`, { args: ['last'], env: { GIVEN: 'yes' }, cwd: os.tmpdir() }));
      expect(mcp.transportType).toBe('stdio');
      await mcp.initialize();
      const answer = JSON.parse(await byName(mcp).whoami.run());
      expect(answer).toMatchObject({ args: ['two words', 'last'], env: { GIVEN: 'yes', PATH: process.env.PATH } });
      expect(answer.env.GAP_FAKE_SECRET).toBeUndefined();
    } finally {
      delete process.env.GAP_FAKE_SECRET;
    }
  });

  it('offers the resources and prompts of a local server as tools, as Python does', async () => {
    const mcp = track(new MCP(command));
    await mcp.initialize();
    const tools = byName(mcp);
    expect(await tools.list_mcp_resources.run()).toContain('notes://today');
    expect(await tools.read_mcp_resource.run({ uri: 'notes://today' })).toContain('Buy milk');
    expect(await tools.get_mcp_prompt.run({ name: 'review', arguments: { topic: 'x' } })).toContain('Review x');
  });

  it('starts a local server again after it ended, but does not repeat the call', async () => {
    const mcp = track(new MCP(command));
    await mcp.initialize();
    const { whoami, crash } = byName(mcp);
    const first = JSON.parse(await whoami.run()).pid;
    await expect(crash.run()).rejects.toThrow(/closed/i);
    expect(JSON.parse(await whoami.run()).pid).not.toBe(first);
  });

  it('connects again when the server has forgotten the session', async () => {
    const { base, sessions } = await serve({ unknownSession: 404 });
    const mcp = track(new MCP(`${base}/mcp`));
    await mcp.initialize();
    sessions.clear();
    const { add } = byName(mcp);
    expect(await Promise.all([add.run({ a: 1, b: 2 }), add.run({ a: 3, b: 4 })])).toEqual(['3', '7']);
  });

  it('keeps only the tools that are allowed, and can put a prefix before their names', async () => {
    const { base } = await serve();
    const names = async (options: object) => {
      const mcp = track(new MCP(`${base}/mcp`, options));
      await mcp.initialize();
      return mcp.tools.map(tool => tool.name);
    };
    expect(await names({ allowedTools: ['add'], disabledTools: ['add'] })).toEqual(['add']);
    expect(await names({ disabledTools: ['add'] })).toEqual(['lines', 'fail']);
    expect(await names({ allowedTools: [] })).toEqual([]);
    expect(await names({ allowedTools: undefined })).toHaveLength(3);
    const mcp = track(new MCP(`${base}/mcp`));
    await mcp.initialize();
    mcp.withToolPrefix('my server');
    expect(mcp.toOpenAITools()[0].function.name).toBe('my_server_add');
    expect(await mcp.tools[0].run({ a: 1, b: 2 })).toBe('3');
  });

  it('stops waiting for a call when the run is cancelled or takes too long', async () => {
    const { base } = await serve({ setup: server => { server.registerTool('slow', {}, () => new Promise(() => {})); } });
    const mcp = track(new MCP(`${base}/mcp`, { timeout: 150 }));
    await mcp.initialize();
    const { slow } = byName(mcp);
    await expect(slow.run()).rejects.toThrow(/timed out/i);
    const controller = new AbortController();
    const call = slow.run({}, { signal: controller.signal });
    controller.abort();
    await expect(call).rejects.toThrow(/abort/i);
  });

  it('asks a person before a tool that the server calls destructive', async () => {
    const asked: string[] = [];
    getApprovalManager().addAutoDeny('erase', input => { asked.push(JSON.stringify(input)); return true; });
    const mcp = track(new MCP(command));
    await mcp.initialize();
    await expect(byName(mcp).erase.execute({ id: '7' })).rejects.toThrow(/denied/i);
    expect(asked).toEqual(['{"id":"7"}']);
    const free = track(new MCP(command, { approval: 'never' }));
    await free.initialize();
    expect(await byName(free).erase.execute({ id: '7' })).toBe('erased 7');
  });

  it('keeps its earlier form, and says what is wrong with an address', async () => {
    const { base } = await serve();
    const mcp = track(new MCP(`${base}/mcp`, 'http-streaming', false, { headers: { 'X-Team': 'a' } }));
    await mcp.initialize();
    expect(mcp.isConnected).toBe(true);
    expect(() => new MCP(base, 'telepathy' as any)).toThrow('Unknown transport type');
    await expect(new MCP('no-such-program-here').initialize()).rejects.toThrow('ENOENT');
  });
});

it('gives a call more time as long as the server reports progress', async () => {
  const { base } = await serve({ setup: server => {
    server.registerTool('steps', {}, async (extra: any) => {
      const { progressToken } = extra._meta ?? {};
      for (let progress = 1; progress <= 8; progress++) {
        await new Promise(resolve => setTimeout(resolve, 100));
        if (progressToken !== undefined) await extra.sendNotification({ method: 'notifications/progress', params: { progressToken, progress } });
      }
      return { content: [{ type: 'text', text: progressToken === undefined ? 'nobody listens' : 'done' }] };
    });
  } });
  const client = track(new MCPClient({ serverUrl: base, requestTimeout: 400 }));
  expect((await client.callTool('steps')).content[0].text).toBe('done');
  const mcp = track(new MCP(`${base}/mcp`, { timeout: 400 }));
  await mcp.initialize();
  expect(await byName(mcp).steps.run()).toBe('done');
  const created = track(await createMCP({ transport: { type: 'http', url: `${base}/mcp` } }));
  expect(await (await created.tools()).steps.execute({})).toMatchObject({ content: [{ text: 'done' }] });
});

it('createMCP reports errors that belong to no call, and refuses what WebSocket cannot do', async () => {
  const { base } = await serve();
  const onUncaughtError = jest.fn();
  const client = await createMCP({ transport: { type: 'http', url: `${base}/mcp` }, onUncaughtError });
  await client.close();
  expect(onUncaughtError).not.toHaveBeenCalled();
  await expect(createMCP({ transport: { type: 'websocket', url: 'ws://127.0.0.1:1', headers: { A: 'b' } } }))
    .rejects.toThrow('cannot send headers');
});

it('splits a command line as a shell does', () => {
  expect(splitCommand(`npx  -y pkg "a b" 'c "d"' "e \\"f\\"" ''`)).toEqual(['npx', '-y', 'pkg', 'a b', 'c "d"', 'e "f"', '']);
  // A backslash in quotes stays, as in a shell.
  expect(splitCommand('grep -cP "\\d+" notes.txt')).toEqual(['grep', '-cP', '\\d+', 'notes.txt']);
  expect(() => splitCommand('say "hi')).toThrow('without its pair');
});
