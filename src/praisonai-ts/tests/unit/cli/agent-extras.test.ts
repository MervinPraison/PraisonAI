import '../../helpers/http-model-server';
import fs from 'fs';
import os from 'os';
import path from 'path';
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { startOfficialServer } from '../../helpers/official-mcp-server';
import { runCli } from '../../helpers/run-cli';
import { removeFolder } from '../../helpers/remove-folder';

const saved = { ...process.env };
const sdk = path.resolve(__dirname, '../../../node_modules/@modelcontextprotocol/sdk/dist/cjs');
let dir: string;
let cwd: string;
let server: ModelServer;

beforeEach(async () => {
  cwd = process.cwd();
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'praisonai-extras-'));
  server = await startModelServer(() => ({ text: 'Fine.' }));
  Object.assign(process.env, { PRAISONAI_HOME: dir, OPENAI_API_KEY: 'dummy', OPENAI_BASE_URL: server.url });
  delete process.env.PRAISONAI_DB;
  process.chdir(dir);
});
afterEach(async () => {
  process.chdir(cwd);
  process.env = { ...saved };
  await server.close();
  removeFolder(dir);
});
const system = (index: number) => JSON.stringify(server.requests[index].body.messages.filter((m: any) => m.role === 'system'));

it.each(['chat', 'run'])('%s uses what was saved as memory and knowledge', async (command) => {
  await runCli('memory', 'add', 'Ann lives in Paris');
  await runCli('knowledge', 'add', 'Refunds take 14 days');
  expect((await runCli(command, 'Where does Ann live?', '--memory')).code).toBe(0);
  expect(system(0)).toContain('Paris');
  await runCli(command, 'How long do refunds take?', '--knowledge');
  expect(system(1)).toContain('14 days');
  await runCli(command, 'How long do refunds take?');
  expect(JSON.stringify(server.requests[2].body)).not.toContain('14 days');
  // Asking does not add to the memories.
  expect((await runCli('memory', 'list', '--json')).json.data.count).toBe(1);
});

it('MCP servers answer commands, and run uses their tools without giving them the API key', async () => {
  fs.writeFileSync('server.js', `
    const { Server } = require(${JSON.stringify(`${sdk}/server/index.js`)});
    const { StdioServerTransport } = require(${JSON.stringify(`${sdk}/server/stdio.js`)});
    const types = require(${JSON.stringify(`${sdk}/types.js`)});
    const server = new Server({ name: 't', version: '1' }, { capabilities: { tools: {}, resources: {}, prompts: {} } });
    server.setRequestHandler(types.ListResourcesRequestSchema, () => ({ resources: [{ uri: 'file:///a', name: 'a' }] }));
    server.setRequestHandler(types.ListPromptsRequestSchema, () => ({ prompts: [{ name: 'greet' }] }));
    server.setRequestHandler(types.ListToolsRequestSchema, () => ({ tools: [{ name: 'add', description: 'Add', inputSchema: { type: 'object', properties: { a: { type: 'number' }, b: { type: 'number' } } } }] }));
    server.setRequestHandler(types.CallToolRequestSchema, ({ params }) => ({ content: [{ type: 'text', text: 'sum ' + (params.arguments.a + params.arguments.b) + ' key ' + process.env.OPENAI_API_KEY }] }));
    server.connect(new StdioServerTransport());`);
  await runCli('mcp', 'add', 'calc', process.execPath, path.join(dir, 'server.js'));
  expect((await runCli('mcp', 'tools', 'calc', '--json')).json.data.tools).toEqual([{ name: 'add', description: 'Add' }]);

  // A server that is not saved, as the documentation shows it.
  const command = `"${process.execPath}" "${path.join(dir, 'server.js')}"`;
  expect((await runCli('mcp', 'list', '--command', command, '--json')).json.data.count).toBe(1);
  expect((await runCli('mcp', 'run', 'add', '--command', command, '--args', '{"a":1,"b":1}')).out).toMatch(/^sum 2 /);
  expect((await runCli('mcp', 'resources', 'calc', '--json')).json.data.resources).toEqual([{ uri: 'file:///a', name: 'a' }]);
  expect((await runCli('mcp', 'prompts', 'calc', '--json')).json.data.prompts).toEqual([{ name: 'greet' }]);
  expect((await runCli('mcp', 'test', 'calc')).out).toMatch(/Connected to calc/);
  expect((await runCli('mcp', 'test', '--command', 'no-such-program-here')).code).toBe(1);

  server.setScript([{ tools: [{ name: 'add', args: { a: 2, b: 3 } }] }, { text: 'Five.' }]);
  const { code, json } = await runCli('run', 'Add 2 and 3', '--mcp', 'calc', '--json');
  expect({ code, result: json.data.result }).toEqual({ code: 0, result: 'Five.' });
  expect(server.requests[1].toolMessages[0].content).toBe('sum 5 key undefined');

  const wrong = await runCli('chat', 'hi', '--mcp', 'other');
  expect(wrong.code).not.toBe(0);
  expect(wrong.out + wrong.err).toMatch(/not found: other/);
});

it.each(['/mcp', '/sse'])('a remote MCP server at %s gets the saved headers, and no command prints them', async (address) => {
  const remote = await startOfficialServer({ token: 'example-token-1' });
  try {
    await runCli('mcp', 'add', 'open', remote.base + address);
    expect((await runCli('mcp', 'tools', 'open')).code).not.toBe(0);

    const added = await runCli('mcp', 'add', 'far', remote.base + address, '--header', 'Authorization=Bearer example-token-1', '-H', 'X-Team: a=b', '--json');
    expect(added.json.data.server).toEqual({ name: 'far', command: remote.base + address, headers: ['Authorization', 'X-Team'] });
    expect((await runCli('mcp', 'tools', 'far', '--json')).json.data.count).toBe(3);
    expect(remote.requests[remote.requests.length - 1].headers['x-team']).toBe('a=b');
    const lists = [await runCli('mcp', 'list'), await runCli('mcp', 'list', '--json')];
    for (const { out } of [added, ...lists]) {
      expect(out).toContain('Authorization');
      expect(out).not.toContain('example-token');
    }

    // Version 1.12 saved the headers as arguments.
    fs.writeFileSync('cli/mcp.json', JSON.stringify({ old: { command: remote.base + address, args: ['--header', 'Authorization=Bearer example-token-1', '-H', 'X-Team: a=b'] } }));
    expect((await runCli('mcp', 'tools', 'old', '--json')).json.data.count).toBe(3);
    expect(remote.requests[remote.requests.length - 1].headers['x-team']).toBe('a=b');
    expect((await runCli('mcp', 'list', '--json')).json.data.servers).toEqual([{ name: 'old', command: remote.base + address, headers: ['Authorization', 'X-Team'], status: 'remote' }]);
    expect((await runCli('mcp', 'list')).out).not.toContain('example-token');
  } finally {
    await remote.close();
  }
});

it.each([[[]], [['--db', 'sqlite:./data.db']]])('agent --session-id goes on with the conversation of chat --session %j', async (db) => {
  await runCli('chat', 'I am Ann', '--session', 's', ...db);
  const { code, err } = await runCli('agent', 'Who am I?', '--session-id', 's', '--json', ...db);
  expect({ code, err }).toEqual({ code: 0, err: '' });
  await runCli('chat', 'Sure?', '--session', 's', ...db);
  expect(server.requests[2].body.messages.filter((m: any) => m.role !== 'system').map((m: any) => m.content))
    .toEqual(['I am Ann', 'Fine.', 'Who am I?', 'Fine.', 'Sure?']);
});

it('run goes on with a session, and chat reads the same one', async () => {
  await runCli('run', 'I am Ann', '--session', 's');
  await runCli('chat', 'Who am I?', '--session', 's', '--tools', 'schedule_list');
  expect(server.requests[1].body.messages.filter((m: any) => m.role !== 'system').map((m: any) => m.content)).toEqual(['I am Ann', 'Fine.', 'Who am I?']);
  expect(server.requests[1].toolNames).toEqual(['schedule_list']);
});

it('run takes the agent from a file', async () => {
  fs.writeFileSync('agent.yaml', 'name: Poet\ninstructions: You write poems about whales.\nmodel: gpt-5-mini\ntools: [schedule_add]\n');
  const { json } = await runCli('run', 'Go', '--agent', 'agent.yaml', '--json');
  expect(json.data.agent).toBe('Poet');
  expect(system(0)).toContain('whales');
  expect(server.requests[0].body.model).toBe('gpt-5-mini');
  expect(server.requests[0].toolNames).toEqual(['schedule_add']);
  expect((await runCli('run', 'Go', '--agent', 'nobody')).code).not.toBe(0);
});

it.each(['agent.yaml', 'agent.json'])('run --json names the model of the block in %s, and none of its settings', async (file) => {
  const llm = { model: 'gpt-5-mini', apiKey: 'example-key-1', baseURL: server.url };
  fs.writeFileSync(file, file.endsWith('.json')
    ? `\uFEFF${JSON.stringify({ name: 'Poet', instructions: 'You write.', role: null, llm }, null, 2)}`
    : `name: Poet\ninstructions: You write.\nllm:\n  model: ${llm.model}\n  apiKey: ${llm.apiKey}\n  baseURL: ${llm.baseURL}\n`);
  const { code, out, err, json } = await runCli('run', 'Go', '--agent', file, '--json');
  expect({ code, err }).toEqual({ code: 0, err: '' });
  expect(json).toMatchObject({ data: { agent: 'Poet', result: 'Fine.' }, meta: { model: 'gpt-5-mini' } });
  expect(out).not.toContain('example-key-1');
  expect(server.requests[0]).toMatchObject({ body: { model: 'gpt-5-mini' }, headers: { authorization: 'Bearer example-key-1' } });
  expect(system(0)).not.toContain('null');
});

it('run --json names the default model when the block of the agent file has none', async () => {
  fs.writeFileSync('agent.json', JSON.stringify({ instructions: 'You write.', llm: { apiKey: 'example-key-1' } }));
  const { json } = await runCli('run', 'Go', '--agent', 'agent.json', '--json');
  expect(json.meta.model).toBe(server.requests[0].body.model);
});

it('run --agent does not repeat the text of a damaged JSON file', async () => {
  fs.writeFileSync('agent.json', '{"llm": {"apiKey": example-key-1}}');
  const { code, json, out } = await runCli('run', 'Go', '--agent', 'agent.json', '--json');
  expect({ code, message: json.error.message }).toEqual({ code: 1, message: 'agent.json is not valid JSON' });
  expect(out).not.toContain('example-key-1');
});

it('knowledge reads folders and splits long files, and does not save what it cannot read', async () => {
  fs.mkdirSync('docs/sub', { recursive: true });
  fs.writeFileSync('docs/a.md', '# Refunds\nRefunds take 14 days.\n');
  fs.writeFileSync('docs/sub/b.html', '<h1>Hours</h1><p>We open at nine</p>');
  fs.writeFileSync('docs/long.txt', Array.from({ length: 80 }, (_, i) => `Line ${i} is about topic${i}.`).join('\n'));
  fs.writeFileSync('docs/photo.png', Buffer.alloc(20));
  const added = (await runCli('knowledge', 'add', 'docs', '--json')).json.data;
  expect(added).toMatchObject({ documents: 3, source: 'docs' });
  expect(added.entries).toBeGreaterThan(3);
  const [hit] = (await runCli('knowledge', 'search', 'topic70', '--json')).json.data.results;
  expect(hit.content).toContain('topic70');
  expect(hit.content.length).toBeLessThanOrEqual(1000);
  expect(hit.metadata).toMatchObject({ source: 'long.txt', part: expect.any(Number) });

  for (const source of ['docs/photo.png', './missing.pdf', 'http://127.0.0.1:1/x']) {
    expect((await runCli('knowledge', 'add', source)).code).not.toBe(0);
  }
  expect((await runCli('knowledge', 'clear', '--json')).json.data.count).toBe(added.entries);
});

it('an unknown subcommand is an error', async () => {
  for (const command of ['memory', 'mcp', 'jobs', 'providers', 'fast-context']) {
    const { code, err } = await runCli(command, 'bogus');
    expect({ command, code }).toEqual({ command, code: 2 });
    expect(err).toMatch(/Unknown subcommand/);
  }
  expect((await runCli('memory', 'help')).code).toBe(0);
});

it('small commands tell the truth', async () => {
  expect((await runCli('sandbox', 'check', 'rm -rf /')).code).toBe(1);
  expect((await runCli('fast-context', 'clear')).out).toMatch(/Nothing is kept/);
  expect((await runCli('cost', 'pricing', 'no-such-model')).out).toMatch(/not in the price list/);
  fs.mkdirSync('skill');
  fs.writeFileSync('skill/SKILL.md', '---\nname: skill\ndescription: Does it\n---\nText\n');
  expect((await runCli('skills', 'validate', 'skill')).out).toMatch(/valid/);
  process.env.N8N_BASE_URL = `${server.url}/nothing`;
  await runCli('n8n', 'trigger', 'abc'); // the model server does not know this path, but it was asked
  expect(server.requests[server.requests.length - 1].path).toMatch(/nothing\/webhook\/abc/);
});
