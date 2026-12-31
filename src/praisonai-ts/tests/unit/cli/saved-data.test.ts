import '../../helpers/http-model-server';
import fs from 'fs';
import os from 'os';
import path from 'path';
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { runCli } from '../../helpers/run-cli';
import { removeFolder } from '../../helpers/remove-folder';

const saved = { ...process.env };
let home: string;
let cwd: string;

beforeEach(() => {
  cwd = process.cwd();
  home = fs.mkdtempSync(path.join(os.tmpdir(), 'praisonai-cli-'));
  process.env.PRAISONAI_HOME = home;
  delete process.env.PRAISONAI_DB;
  process.chdir(home);
});
afterEach(() => {
  process.chdir(cwd);
  process.env = { ...saved };
  removeFolder(home);
});

const json = async (...argv: string[]) => {
  const result = await runCli(...argv, '--json');
  if (result.code !== 0) throw new Error(`${argv.join(' ')} failed: ${result.out}${result.err}`);
  return result.json;
};
/** The command fails, says so with `reason`, and does not print a success. */
const fails = async (argv: string[], reason: RegExp) => {
  const result = await runCli(...argv);
  expect({ argv, code: result.code === 0 }).toEqual({ argv, code: false });
  expect(result.out + result.err).toMatch(reason);
  expect(result.out).not.toMatch(/✓/);
};

describe.each([['the PraisonAI folder', []], ['--db', ['--db', 'sqlite:./data.db']]])('saved in %s', (_place, db) => {
  it('memory', async () => {
    await runCli('memory', 'add', 'the sky is blue', ...db);
    await runCli('memory', 'add', 'someone else', '--user-id', 'ann', ...db);
    const list = await json('memory', 'list', ...db);
    expect(JSON.stringify(list)).toContain('the sky is blue');
    expect(JSON.stringify(list)).not.toContain('someone else');
    expect(JSON.stringify(await json('memory', 'list', '--user-id', 'ann', ...db))).toContain('someone else');
    expect(JSON.stringify(await json('memory', 'search', 'SKY', ...db))).toContain('the sky is blue');
    await json('memory', 'clear', ...db);
    expect(JSON.stringify(await json('memory', 'list', ...db))).not.toContain('sky');
    expect(JSON.stringify(await json('memory', 'list', '--user-id', 'ann', ...db))).toContain('someone else');
  });

  it('knowledge, from a Word file, and not from a file that is missing', async () => {
    await json('knowledge', 'add', path.join(__dirname, '../../fixtures/knowledge/handbook.docx'), ...db);
    expect(JSON.stringify(await json('knowledge', 'search', 'refunds', ...db))).toContain('14 working days');
    await fails(['knowledge', 'add', 'missing.pdf', ...db], /File not found: missing\.pdf/);
    await fails(['knowledge', 'add', 'http://127.0.0.1:1/', ...db], /URL blocked/);
  });

  it('knowledge, from text and from a file', async () => {
    fs.writeFileSync('notes.txt', 'whales are mammals');
    await json('knowledge', 'add', 'cats purr', ...db);
    await json('knowledge', 'add', 'notes.txt', ...db);
    const list = JSON.stringify(await json('knowledge', 'list', ...db));
    expect(list).toContain('cats purr');
    expect(list).toContain('whales are mammals');
    expect(JSON.stringify(await json('knowledge', 'search', 'whales', ...db))).toContain('mammals');
  });

  it('search answers a question asked in normal words, and leaves out what does not fit', async () => {
    for (const text of ['My dog is called Rex', 'The office wifi password is blue42', 'I am allergic to peanuts']) {
      await json('memory', 'add', text, ...db);
      await json('knowledge', 'add', text, ...db);
      await json('vector', 'add', text, ...db);
    }
    const ask = async (command: string, query: string) =>
      (await json(command, 'search', query, ...db)).data.results.map((hit: any) => hit.entry?.content ?? hit.content);
    for (const command of ['memory', 'knowledge', 'vector']) {
      expect(await ask(command, 'Which allergies do I have?')).toEqual(['I am allergic to peanuts']);
      expect(await ask(command, 'What is my dog called?')).toEqual(['My dog is called Rex']);
      expect(await ask(command, 'Where was I born?')).toEqual([]);
    }
  });

  it('vector', async () => {
    await json('vector', 'add', 'one text', ...db);
    expect(JSON.stringify(await json('vector', 'list', ...db))).toContain('one text');
  });

  it('session', async () => {
    await json('session', 'create', 's1', ...db);
    expect((await runCli('session', 'create', 's2')).out).toMatch(/--session s2$/m);
    if (db.length) expect((await runCli('session', 'create', 's2', ...db)).out).toMatch(/--session s2 --db sqlite:.*data\.db$/m);
    await json('memory', 'add', 'not a session', ...db);
    expect(JSON.stringify(await json('session', 'list', ...db))).toContain('s1');
    expect(JSON.stringify(await json('session', 'list', ...db))).not.toContain('cli-memory');
    await fails(['session', 'create', 's1', ...db], /exists/);
    await json('session', 'delete', 's1', ...db);
    expect(JSON.stringify(await json('session', 'list', ...db))).not.toContain('s1');
    await fails(['session', 'delete', 's1', ...db], /not found/i);
  });
});

it('keeps entries that several commands add at the same time', async () => {
  const { cliPath, FileStore, SavedList, updateJson } = await import('../../../src/cli/runtime/local-store');
  const list = () => new SavedList(new FileStore(), 'memory');
  await Promise.all(Array.from({ length: 20 }, (_, i) => list().add(`m${i}`)));
  expect(await list().all()).toHaveLength(20);
  await Promise.all(Array.from({ length: 20 }, (_, i) => updateJson<string[]>(cliPath('x.json'), [], (all) => { all.push(`${i}`); })));
  expect(JSON.parse(fs.readFileSync(cliPath('x.json'), 'utf8'))).toHaveLength(20);
});

it('refuses a database that ends with the command', async () => {
  await fails(['memory', 'add', 'x', '--db', 'memory:'], /lost when this command ends/);
});

it('graph-rag keeps a graph and follows its relations', async () => {
  await json('graph-rag', 'add', 'ts', 'TypeScript adds types');
  await json('graph-rag', 'add', 'js', 'A language for the web');
  await json('graph-rag', 'add', 'tea', 'Tea is a drink');
  await json('graph-rag', 'relate', 'ts', 'extends', 'js');
  const { data } = await json('graph-rag', 'search', 'typescript');
  expect(data.results.map((hit: any) => [hit.id, hit.content])).toEqual([
    ['ts', 'TypeScript adds types\nts extends js'], ['js', 'A language for the web'],
  ]);
  expect((await json('graph-rag', 'search', 'coffee')).data.results).toEqual([]);
  expect((await json('graph-rag', 'list')).data).toMatchObject({ nodes: { length: 3 }, edges: [{ source: 'ts', type: 'extends', target: 'js' }] });
  expect((await runCli('graph-rag', 'list')).out).toContain('ts extends js');
  await fails(['graph-rag', 'relate', 'ts', 'likes', 'nobody'], /no document "nobody"/);
  await fails(['graph-rag', 'add', 'only-id'], /graph-rag add <id> <text>/);
});

describe('saved lists of the CLI', () => {
  it('mcp servers, with the arguments of the server as they were typed', async () => {
    await json('mcp', 'add', 'fs', 'npx', '-y', 'server-fs', '--root', '/tmp');
    const { data } = await json('mcp', 'list');
    expect(data.servers).toEqual([{ name: 'fs', command: 'npx', args: ['-y', 'server-fs', '--root', '/tmp'], status: 'stopped' }]);
    await fails(['mcp', 'stop', 'fs'], /not running/);
    await json('mcp', 'remove', 'fs');
    expect((await json('mcp', 'list')).data.servers).toEqual([]);
    await fails(['mcp', 'remove', 'fs'], /not found/i);
    await fails(['mcp', 'start', 'fs'], /not found/i);
  });

  it('mcp start runs the server and reports its exit code', async () => {
    await json('mcp', 'add', 'ok', process.execPath, '-e', 'process.exit(3)');
    expect((await runCli('mcp', 'start', 'ok')).code).toBe(3);
    expect((await json('mcp', 'list')).data.servers[0].status).toBe('stopped');
    process.env.MY_SECRET_KEY = 'x';
    await json('mcp', 'add', 'env', process.execPath, '-e', 'process.exit(process.env.MY_SECRET_KEY ? 1 : 0)');
    expect((await runCli('mcp', 'start', 'env')).code).toBe(0);
    process.env.PRAISONAI_SHELL_ENV_ALLOWLIST = 'MY_SECRET_KEY';
    expect((await runCli('mcp', 'start', 'env')).code).toBe(1);
    await json('mcp', 'add', 'bad', path.join(home, 'no-such-program'));
    await fails(['mcp', 'start', 'bad'], /Could not start/);
  });

  it('mcp stop ends a server that another command runs', async () => {
    const { runInForeground, stopRunning, isRunning } = await import('../../../src/cli/runtime/foreground');
    let started!: () => void;
    const running = new Promise<void>((resolve) => { started = resolve; });
    const ended = runInForeground('a/b', process.execPath, ['-e', 'setInterval(() => {}, 1000)'], started);
    await running;
    expect(isRunning('a/b')).toBe(true);
    expect(await stopRunning('a/b')).toBe(true);
    expect(await ended).toBe(0);
    expect(isRunning('a/b')).toBe(false);
  });

  it('jobs', async () => {
    await json('jobs', 'add', 'report', '--storage', './sub/jobs.json');
    expect(JSON.stringify(await json('jobs', 'list', '--storage', './sub/jobs.json'))).toContain('report');
    const { id } = (await json('jobs', 'add', 'second')).job;
    expect(JSON.stringify(await json('jobs', 'list'))).toContain('second');
    await json('jobs', 'cancel', id);
    expect((await json('jobs', 'get', id)).job.status).toBe('cancelled');
    await fails(['jobs', 'cancel', 'nosuch'], /Could not cancel/);
  });

  it('checkpoints', async () => {
    for (let i = 0; i < 12; i++) await json('checkpoints', 'create', `c${i}`, '--state', '{"a":1}');
    const { checkpoints } = await json('checkpoints', 'list');
    expect(checkpoints).toHaveLength(12);
    const { id } = checkpoints[0];
    expect(JSON.stringify(await json('checkpoints', 'restore', id))).toContain('"a":1');
    await json('checkpoints', 'delete', id);
    expect((await json('checkpoints', 'list')).checkpoints).toHaveLength(11);
    await fails(['checkpoints', 'delete', id], /not found/i);
  });

  it('a checkpoint id cannot name a file elsewhere', async () => {
    fs.writeFileSync('other.json', '{"id":"other","name":"x","state":{},"timestamp":"2026-01-01"}');
    fs.mkdirSync('points');
    await fails(['checkpoints', 'get', '../other', '--storage', './points'], /./);
    await fails(['checkpoints', 'delete', '../other', '--storage', './points'], /./);
    expect(fs.existsSync('other.json')).toBe(true);
  });

  it('plans, costs, autonomy and context', async () => {
    await json('planning', 'create', 'my plan');
    expect(JSON.stringify(await json('planning', 'list'))).toContain('my plan');
    await json('planning', 'todo', 'add', 'buy milk');
    expect(JSON.stringify(await json('planning', 'todo', 'list'))).toContain('buy milk');
    await json('cost', 'add', 'gpt-4o', '100', '5');
    expect((await json('cost', 'summary')).stats).toMatchObject({ requestCount: 1, totalTokens: 105 });
    await json('cost', 'reset');
    expect((await json('cost', 'summary')).stats.requestCount).toBe(0);
    await json('autonomy', 'set', 'full_auto');
    expect((await json('autonomy', 'status')).mode).toBe('full_auto');
    await json('context', 'create', '--budget', '100');
    await json('context', 'add', 'keep this', '--priority', '0.9');
    await json('context', 'add', 'drop this one', '--priority', '0.1');
    expect((await json('context', 'optimize', '--target', '3')).data.removed).toBe(1);
    expect((await json('context', 'build')).data.context).toBe('user: keep this');
    expect((await json('context', 'stats')).data).toEqual({ itemCount: 1, tokenCount: 3, maxTokens: 100 });
    await json('context', 'clear');
    expect((await json('context', 'stats')).data.itemCount).toBe(0);
  });

  it('says when a saved file is damaged, and leaves it alone', async () => {
    fs.mkdirSync('cli');
    fs.writeFileSync('cli/planning.json', '{"plans": [');
    await fails(['planning', 'create', 'x'], /not valid JSON/);
    expect(fs.readFileSync('cli/planning.json', 'utf8')).toBe('{"plans": [');
  });
});

it.each([
  [['telemetry', 'enable'], /PRAISONAI_TELEMETRY_ENABLED=true/],
  [['approval', 'cancel', 'nosuch'], /not found|no pending/i],
  [['approval', 'auto-approve', 'shell'], /./],
  [['jobs', 'retry', 'nosuch'], /only a failed job/i],
  [['checkpoints', 'restore', 'nosuch'], /No checkpoint/i],
  [['run', 'hi', '--tools', 'nosuch'], /Tool not found: nosuch/],
  [['skills', 'info', 'nosuch'], /not found/i],
] as Array<[string[], RegExp]>)('%j does not claim to have worked', fails);

describe('with a model', () => {
  const local = ['--model', 'ollama/test'];
  let server: ModelServer;
  afterEach(() => server.close());
  const start = async (...args: Parameters<typeof startModelServer>) => {
    server = await startModelServer(...args);
    process.env.OPENAI_API_KEY = 'dummy';
    process.env.OPENAI_BASE_URL = server.url;
    process.env.OLLAMA_BASE_URL = server.url;
  };

  it.each([[[]], [['--db', 'sqlite:./data.db']]])('chat --session goes on where the last command ended %j', async (db: string[]) => {
    await start([{ text: 'Hello Ann.' }, { text: 'You are Ann.' }]);
    await json('chat', 'I am Ann', '--session', 'talk', ...local, ...db);
    await json('chat', 'Who am I?', '--session', 'talk', ...local, ...db);
    const sent = server.requests[1].body.messages.filter((m: any) => m.role !== 'system').map((m: any) => [m.role, m.content]);
    expect(sent).toEqual([['user', 'I am Ann'], ['assistant', 'Hello Ann.'], ['user', 'Who am I?']]);
    expect(JSON.stringify(await json('session', 'export', 'talk', ...db))).toContain('You are Ann.');
  });

  it('tools add saves a tool that run --tools gives to the model', async () => {
    fs.writeFileSync('tool.js', `module.exports = { name: 'lookup', description: 'Look up', parameters: { type: 'object', properties: { q: { type: 'string' } } }, execute: async ({ q }) => 'found ' + q };`);
    await start([{ tools: [{ name: 'lookup', args: { q: 'x' } }] }, { text: 'done' }]);
    await json('tools', 'add', './tool.js');
    expect(JSON.stringify(await json('tools', 'list'))).toContain('lookup');
    expect((await json('run', 'go', '--tools', 'lookup')).data.result).toBe('done');
    expect(server.requests[1].toolMessages[0].content).toContain('found x');
  });

  it.each([
    ['tool.js', 'module.exports = function lookup(q, times = 1) { calls++; return `${q} ${times} ${calls}`; };', 'lookup'],
    ['tool.js', 'exports.lookup = async (q, times = 1) => { calls++; return `${q} ${times} ${calls}`; };', 'lookup'],
    ['tool.js', 'module.exports = async function lookup(q, times = 1) { calls++; // execute the query, (once)\n return `${q} ${times} ${calls}`; };', 'lookup'],
    ['look-up.js', 'module.exports = (q, times = 1) => { calls++; return `${q} ${times} ${calls}`; };', 'look_up'],
  ])('a file that exports a plain function is a tool, and runs only when asked (%s: %s)', async (file, code, name) => {
    fs.writeFileSync(file, `let calls = 0;\n${code}`);
    await start([{ tools: [{ name, args: { q: 7 } }] }, { text: 'done' }]);
    expect((await json('run', 'go', '--tools', `./${file}`)).data.result).toBe('done');
    expect(server.requests[0].body.tools[0].function).toMatchObject({ name, parameters: { required: ['q'] } });
    expect(server.requests[1].toolMessages[0].content).toBe('7 1 1');
  });

  it('a file may export a function that makes the tool', async () => {
    fs.writeFileSync('tool.js', "module.exports = (config = {}) => ({ name: 'made', description: 'd', execute: async () => 'x' });");
    expect((await json('tools', 'add', './tool.js')).data.tool.name).toBe('made');
    fs.writeFileSync('new.js', "class Made { name = 'made2'; async execute() { return 'x'; } }\nmodule.exports = () => new Made();");
    expect((await json('tools', 'add', './new.js')).data.tool.name).toBe('made2');
    // Whether this one does something or makes a tool shows only when it runs.
    fs.writeFileSync('unclear.js', "const make = () => ({ name: 'made3', execute: async () => 'x' });\nmodule.exports = () => make();");
    await start([{ tools: [{ name: 'unclear', args: {} }] }, { text: 'done' }]);
    await json('run', 'go', '--tools', './unclear.js');
    expect(server.requests[1].toolMessages[0].content).toContain('Export the tool itself');
    // The tool is made elsewhere, so the function shows it by a name only.
    fs.writeFileSync('lib.js', "class WeatherTool { name = 'weather'; execute() { return 'sun'; } }\nmodule.exports = { WeatherTool, createWeatherTool: () => new WeatherTool(), other: () => new WeatherTool() };");
    for (const [i, made] of ["require('./lib').createWeatherTool", "() => require('./lib').createWeatherTool()", "() => { const { WeatherTool } = require('./lib'); return new WeatherTool(); }"].entries()) {
      fs.writeFileSync(`made${i}.js`, `module.exports = ${made};`);
      expect((await json('tools', 'add', `./made${i}.js`)).data.tool.name).toBe('weather');
    }
    fs.writeFileSync('hidden.js', "module.exports = () => require('./lib').other();");
    await json('tools', 'add', './hidden.js');
    await fails(['tools', 'test', 'hidden', '--live'], /returns a tool, not a result/);
    fs.writeFileSync('bad.js', 'module.exports = { a: 1 };');
    await fails(['tools', 'add', './bad.js'], /export a function, or an object with name and execute/);
  });

  it('context chat sends the saved context and adds the answer', async () => {
    await start([{ text: 'Paris.' }]);
    await json('context', 'add', 'We talk about France');
    expect((await json('context', 'chat', 'Capital?', ...local)).data.response).toBe('Paris.');
    expect(server.requests[0].body.messages.map((m: any) => m.content)).toEqual(['We talk about France', 'Capital?']);
    expect((await json('context', 'stats')).data.itemCount).toBe(3);
  });

  it('jobs process asks an agent', async () => {
    await start([{ text: 'the report' }]);
    const { id } = (await json('jobs', 'add', 'report', 'Write it')).job;
    expect(JSON.stringify(await json('jobs', 'process', id))).toContain('the report');
    expect(JSON.stringify(await json('jobs', 'get', id))).toContain('completed');
  });
});

(process.platform === 'win32' ? it.skip : it)('only the owner can read what commands save', async () => {
  await json('checkpoints', 'create', 'one');
  await json('cache', 'set', 'key', 'value');
  await json('memory', 'add', 'text');
  await json('jobs', 'add', 'job');
  const files = (dir: string): string[] => fs.readdirSync(dir, { withFileTypes: true })
    .flatMap((item) => item.isDirectory() ? files(path.join(dir, item.name)) : [path.join(dir, item.name)]);
  const all = files(home);
  expect(all.length).toBeGreaterThanOrEqual(4);
  expect(all.filter((file) => fs.statSync(file).mode & 0o077)).toEqual([]);
});

it('--help after a command shows its help and does not run it', async () => {
  await runCli('memory', 'add', 'the sky is blue');
  const help = await runCli('memory', 'clear', '--help');
  expect({ code: help.code, out: help.out }).toEqual({ code: 0, out: expect.stringContaining('memory') });
  expect(JSON.stringify(await json('memory', 'list'))).toContain('the sky is blue');
});

it('a flag that takes a number gets one', async () => {
  expect(JSON.stringify(await json('sandbox', 'exec', 'echo hello', '--timeout', '5000'))).toMatch(/"stdout":"hello/);
});

it('--ttl 0 expires at once', async () => {
  await json('cache', 'set', 'k', 'v', '--ttl', '0');
  const [entry] = (await json('cache', 'list')).data.entries;
  expect(entry.expiresAt).toBeLessThanOrEqual(entry.createdAt + 50);
});

it('a missing API key exits with 5', async () => {
  delete process.env.OPENAI_API_KEY;
  delete process.env.OPENAI_BASE_URL;
  const result = await runCli('chat', 'hi', '--json');
  expect({ code: result.code, error: result.json.error.code }).toEqual({ code: 5, error: 'MISSING_API_KEY' });
});
