import '../../helpers/http-model-server';
import { execFileSync } from 'child_process';
import fs from 'fs';
import os from 'os';
import path from 'path';
import { Readable } from 'stream';
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { runCli, runMain } from '../../helpers/run-cli';

jest.mock('@ai-sdk/deepseek', () => ({
  createDeepSeek: (options: object) => jest.requireActual('@ai-sdk/openai-compatible')
    .createOpenAICompatible({ name: 'deepseek', baseURL: process.env.TEST_DEEPSEEK_URL, ...options }),
}), { virtual: true });

const saved = { ...process.env };
const stdin = Object.getOwnPropertyDescriptor(process, 'stdin')!;
let server: ModelServer;
let home: string;
let cwd: string;

beforeEach(() => {
  cwd = process.cwd();
  home = fs.mkdtempSync(path.join(os.tmpdir(), 'praisonai-cli-'));
  process.chdir(home);
  process.env.PRAISONAI_HOME = home;
  process.env.OPENAI_API_KEY = 'dummy';
});
afterEach(async () => {
  process.chdir(cwd);
  Object.defineProperty(process, 'stdin', stdin);
  process.env = { ...saved };
  await server?.close();
  fs.rmSync(home, { recursive: true, force: true });
});
const start = async (...args: Parameters<typeof startModelServer>) => {
  server = await startModelServer(...args);
  process.env.OPENAI_BASE_URL = server.url;
};
/** What each request held besides the system message. */
const conversations = () => server.requests.map(({ body }) =>
  body.messages.filter((m: any) => m.role !== 'system').map((m: any) => m.content));

describe('interactive', () => {
  const talk = (...lines: string[]) => {
    Object.defineProperty(process, 'stdin', { configurable: true, value: Readable.from([lines.map((line) => `${line}\n`).join('')]) });
    return runCli('interactive', '--model', 'gpt-4o-mini');
  };

  it('answers every line with the model, which knows what was said before', async () => {
    await start([{ text: 'Hello Ann.' }, { text: 'You are Ann.' }]);
    const { out, code } = await talk('I am Ann', 'Who am I?', '/tokens', '/exit', 'not read');
    expect(code).toBe(0);
    expect(out).toContain('Hello Ann.\n');
    expect(out).toContain('You are Ann.\n');
    expect(out).not.toContain('You said');
    expect(out).toMatch(/Token count: [1-9]/);
    expect(conversations()).toEqual([['I am Ann'], ['I am Ann', 'Hello Ann.', 'Who am I?']]);
  });

  it('/model, /undo and /clear change what the model gets', async () => {
    await start(['a', 'b', 'c', 'd'].map((text) => ({ text })));
    await talk('one', '/model gpt-4o', 'two', '/undo', 'three', '/clear', 'four');
    expect(server.requests.map(({ body }) => body.model)).toEqual(['gpt-4o-mini', 'gpt-4o', 'gpt-4o', 'gpt-4o']);
    expect(conversations()).toEqual([['one'], ['one', 'a', 'two'], ['one', 'a', 'three'], ['four']]);
  });

  it('shows a failure, goes on, and ends with an error', async () => {
    await start([{ status: 400, error: { message: 'bad request' } }, { text: 'fine' }]);
    const { out, code } = await talk('one', 'two', '/nosuch');
    expect(out).toMatch(/Error: .*bad request/);
    expect(out).toContain('fine');
    expect(out).toContain('Unknown command: /nosuch');
    expect(code).toBe(1);
  });

  it('/commit commits what is staged, and says when there is nothing', async () => {
    await start([]);
    const git = (...args: string[]) => execFileSync('git', args, { cwd: home, encoding: 'utf8' });
    expect((await talk('/commit first')).out).toContain('Nothing committed: this folder is not in a git repository');
    git('init', '-q');
    git('config', 'user.email', 'a@example.com');
    git('config', 'user.name', 'a');
    fs.writeFileSync('a.txt', 'a');
    expect((await talk('/commit first')).out).toContain('Nothing committed: no staged changes');
    git('add', 'a.txt');
    expect((await talk('/commit first')).out).toContain('Committed with message: first');
    expect(git('log', '--format=%s')).toBe('first\n');
  });
});

it('git log gives the whole subject and author of a commit, with | in them', async () => {
  const git = (...args: string[]) => execFileSync('git', ['-c', 'user.name=A | B', '-c', 'user.email=a@example.com', ...args]);
  git('init', '-q');
  git('commit', '-q', '--allow-empty', '-m', 'first | commit | here');
  const { json } = await runCli('git', 'log', '--json');
  expect(JSON.stringify(json)).toContain('"first | commit | here"');
  expect(JSON.stringify(json)).toContain('"A | B"');
});

describe('agents run', () => {
  it.each(['sequential', 'parallel'])('runs every agent (%s)', async (mode) => {
    await start(({ body }) => ({ text: `answer of ${body.messages[0].content.match(/plan|write|check/)?.[0]}` }));
    const { json } = await runCli('agents', 'run', '--agents', 'plan,write,check', '--process', mode, 'Make a poster', '--json');
    expect(json.data.results).toEqual(['answer of plan', 'answer of write', 'answer of check']);
    expect(server.requests).toHaveLength(3);
    // The task stays in the user message.
    for (const request of server.requests) {
      expect(request.body.messages[0].content).not.toContain('poster');
      expect(JSON.stringify(request.body.messages.slice(1))).toContain('Make a poster');
    }
  });

  it.each(['sequential', 'parallel'])('prints each answer on lines of its own (%s)', async (mode) => {
    await start(() => ({ text: 'Hello from a model.' }));
    const { out } = await runCli('agents', 'run', '--agents', 'plan,write', '--process', mode, 'Make a poster');
    expect(out.match(/^Hello from a model\.$/gm)).toHaveLength(2);
  });

  it('-p is the profile in every command', () => {
    const { COMMANDS, GLOBAL_FLAGS } = require('../../../src/cli/spec/cli-spec') as typeof import('../../../src/cli/spec/cli-spec');
    const taken = GLOBAL_FLAGS.map(({ short }) => short).filter(Boolean);
    const twice = Object.entries(COMMANDS).flatMap(([name, { flags = [] }]) => flags.filter(({ short }) => taken.includes(short)).map((flag) => `${name} ${flag.name}`));
    expect(twice).toEqual([]);
  });
});

it('auto refuses a pattern it does not know, before it asks the model', async () => {
  await start([]);
  const { code, json } = await runCli('auto', 'a poster', '--pattern', 'foo', '--json');
  expect(code).toBe(2);
  expect(json.error.message).toContain('Unknown pattern: foo. Use one of: sequential');
  expect(server.requests).toHaveLength(0);
});

describe('eval reliability', () => {
  const run = () => runCli('eval', 'reliability', '--input', 'Weather in Paris?', '--expected-tools', 'weather,news', '--json');

  it('passes when the model calls the tools', async () => {
    await start([{ tools: [{ name: 'weather', args: {} }, { name: 'news', args: {} }] }, { text: 'done' }]);
    const { code, json } = await run();
    expect(json).toMatchObject({ success: true, data: { status: 'PASSED', results: { called: ['weather', 'news'], missing: [] } } });
    expect(code).toBe(0);
  });

  it('fails when it does not', async () => {
    await start([{ tools: [{ name: 'weather', args: {} }] }, { text: 'done' }]);
    const { code, json } = await run();
    expect(json).toMatchObject({ success: false, data: { status: 'FAILED', results: { called: ['weather'], missing: ['news'] } } });
    expect(code).toBe(1);
  });

  it('fails when a forbidden tool is called', async () => {
    await start([{ tools: [{ name: 'weather', args: {} }, { name: 'delete', args: {} }] }, { text: 'done' }]);
    const { code, json } = await runCli('eval', 'reliability', '--input', 'Weather?', '--expected-tools', 'weather', '--forbidden-tools', 'delete', '--json');
    expect(json).toMatchObject({ success: false, data: { status: 'FAILED', results: { missing: [], forbidden_called: ['delete'] } } });
    expect(code).toBe(1);
  });

  it('needs a question to ask', async () => {
    await start([]);
    const { code, out } = await runCli('eval', 'reliability', '--expected-tools', 'weather', '--json');
    expect(out).toMatch(/--input is required/);
    expect(code).toBe(2);
  });
});

describe('eval accuracy', () => {
  const verdict = (score: string) => ({ text: `**SCORE:** ${score}\n**REASONING:** because` });
  const run = (...extra: string[]) => runCli('eval', 'accuracy', '--input', 'What is 2+2?', '--expected', '4', '--json', ...extra);

  it('lets a model judge the answer', async () => {
    await start([{ text: 'Two and two make four.' }, verdict('9/10')]);
    const { code, json } = await run('--model', 'gpt-4o', '--llm', 'gpt-4o-mini');
    expect(json).toMatchObject({ success: true, data: { status: 'PASSED', results: [{ output: 'Two and two make four.', score: 9, passed: true, reasoning: 'because' }] } });
    expect(code).toBe(0);
    expect(server.requests.map(({ body }) => body.model)).toEqual(['gpt-4o-mini', 'gpt-4o']);
    expect(server.requests[1].body.messages[0].content).toContain('EXPECTED OUTPUT:\n4\n');
  });

  it.each([
    ['a wrong answer that holds the expected text', { text: '14' }, verdict('1')],
    ['a verdict without a score', { text: '4' }, { text: 'looks good to me' }],
  ])('fails with exit code 1 for %s', async (_what, answer, judged) => {
    await start([answer, judged]);
    const { code, json } = await run();
    expect(json).toMatchObject({ success: false, data: { status: 'FAILED', summary: { avg_score: 1, pass_rate: 0 } } });
    expect(code).toBe(1);
  });

  it('goes by the average of the iterations and --threshold', async () => {
    const replies = () => [{ text: '4' }, verdict('10'), { text: '5' }, verdict('5')];
    await start(replies());
    expect((await run('--iterations', '2')).json.data).toMatchObject({ status: 'PASSED', summary: { avg_score: 7.5, pass_rate: 0.5, iterations: 2 } });
    server.setScript(replies());
    expect((await run('--iterations', '2', '--threshold', '8.5')).code).toBe(1);
  });

  it('is an error, not a verdict, when the judge cannot be asked', async () => {
    await start([{ text: '4' }, { status: 400, error: { message: 'no such model' } }]);
    const { code, json } = await run();
    expect(json.success).toBe(false);
    expect(json.error.message).toMatch(/could not be judged: .*no such model/);
    expect(code).toBe(1);
  });

  it.each([['--iterations', '0'], ['--iterations', 'many'], ['--threshold', '11']])('refuses %s %s', async (flag, value) => {
    await start([]);
    const { code, json } = await run(flag, value);
    expect(json.error.message).toContain(flag);
    expect(code).toBe(2);
  });

  it('tests the first agent of a YAML file, with its instructions and tools', async () => {
    fs.writeFileSync('adder.js', "module.exports = { name: 'adder', description: 'Adds', parameters: { type: 'object', properties: {} }, execute: async () => 'sum is 4' };");
    expect((await runCli('tools', 'add', './adder.js')).code).toBe(0);
    fs.writeFileSync('agents.yaml', `
framework: praisonai
topic: maths
roles:
  tutor:
    role: Maths Tutor
    goal: Teach sums
    backstory: You love sums.
    llm: gpt-4o-mini
    tools: [adder]
    tasks:
      t:
        description: not run
        expected_output: x
`);
    await start([{ tools: [{ name: 'adder', args: {} }] }, { text: '4' }, verdict('10')]);
    const { code } = await run('--agent', 'agents.yaml', '--model', 'gpt-4o');
    expect(code).toBe(0);
    const [ask, , judge] = server.requests;
    expect(ask.body).toMatchObject({ model: 'gpt-4o-mini', tools: [{ function: { name: 'adder' } }] });
    expect(JSON.stringify(ask.body.messages)).toContain('You love sums.');
    expect(server.requests[1].toolMessages[0].content).toBe('sum is 4');
    expect(judge.body.model).toBe('gpt-4o');

    server.setScript([{ tools: [{ name: 'adder', args: {} }] }, { text: '4' }]);
    const reliable = await runCli('eval', 'reliability', '--agent', 'agents.yaml', '--input', '2+2', '--expected-tools', 'adder', '--json');
    expect(reliable.json.data.results.called).toEqual(['adder']);
  });
});

describe('eval judge', () => {
  it.each([['8', 0, true], ['3', 1, false]])('score %s exits with %d', async (score, exit, success) => {
    await start([{ text: `SCORE: ${score}\nREASONING: r` }]);
    fs.writeFileSync('out.txt', 'text from a file');
    const { code, json } = await runCli('eval', 'judge', '--file', 'out.txt', '--criteria', 'is short', '--json');
    expect(json).toMatchObject({ success, data: { result: { score: Number(score), passed: success } } });
    expect(code).toBe(exit);
    expect(JSON.stringify(server.requests[0].body.messages)).toMatch(/is short.*text from a file/);
  });

  it('list-judges names them', async () => {
    expect((await runCli('eval', 'list-judges', '--json')).json.data.judges).toEqual(['accuracy', 'criteria', 'recipe']);
  });
});

it('eval performance asks what it is given, as often as it is told', async () => {
  await start(() => ({ text: 'hello' }));
  const { json } = await runCli('eval', 'performance', '--input', 'Hi', '--iterations', '3', '--warmup', '0', '--json');
  expect(json.data.summary).toMatchObject({ iterations: 3, warmup_runs: 0 });
  expect(conversations()).toEqual([['Hi'], ['Hi'], ['Hi']]);
});

it('chat gives the model AGENTS.md, as run does', async () => {
  delete process.env.PRAISONAI_INSTRUCTION_FILES; // set for the tests in jest.setup.ts
  fs.writeFileSync('AGENTS.md', 'Answer in French.');
  await start(() => ({ text: 'Bonjour.' }));
  expect((await runMain('chat', 'Hi')).out).toBe('Bonjour.\n');
  expect((await runMain('chat', 'Hi', '--stream')).out).toBe('Bonjour.\n');
  const { json } = await runMain('chat', 'Hi', '--json');
  expect(json).toMatchObject({ data: { response: 'Bonjour.' }, meta: { tokens: { input: 100, output: 20 } } });
  expect(server.requests).toHaveLength(3);
  for (const { body } of server.requests) expect(body.messages[0]).toMatchObject({ role: 'system', content: expect.stringContaining('Answer in French.') });
});

it('chat asks for markdown only when a person reads the answer in a terminal', async () => {
  await start(() => ({ text: 'ok' }));
  const asked = async (terminal: boolean, ...argv: string[]) => {
    const before = Object.getOwnPropertyDescriptor(process.stdout, 'isTTY');
    Object.defineProperty(process.stdout, 'isTTY', { value: terminal, configurable: true });
    try {
      expect((await runCli('chat', 'Hi', ...argv)).code).toBe(0);
    } finally {
      if (before) Object.defineProperty(process.stdout, 'isTTY', before);
      else delete (process.stdout as { isTTY?: boolean }).isTTY;
    }
    return JSON.stringify(server.requests[server.requests.length - 1].body.messages).includes('markdown');
  };
  expect(await asked(true)).toBe(true);
  expect(await asked(true, '--stream')).toBe(true);
  expect(await asked(false)).toBe(false);
  expect(await asked(false, '--stream')).toBe(false);
  expect(await asked(true, '--json')).toBe(false);
  expect(await asked(true, '--output', 'text')).toBe(false);
});

it.each([['chat'], ['run'], ['agent']])('%s --json keeps the lines of LOGLEVEL=debug off stdout', async (command) => {
  await start(() => ({ text: 'ok' }));
  const { info } = console;
  process.env.LOGLEVEL = 'debug';
  try {
    const { json, err } = await runMain(command, 'Hi', '--json');
    expect(json.success).toBe(true);
    expect(err).toContain('[DEBUG]');
    expect((await runMain(command, 'Hi')).out).toContain('[DEBUG]');
  } finally {
    delete process.env.LOGLEVEL;
    console.info = info;
  }
});

it('a failed job says so in short lines, and with --verbose in full', async () => {
  await start(() => ({ status: 400, error: { message: 'bad request' } }));
  await runMain('jobs', 'add', 'report', 'Write it');
  const { err } = await runMain('jobs', 'start', '--once');
  expect(err.match(/^✗ report .*attempt \d of 3: .*bad request$/gm)).toHaveLength(3);
  expect(err).not.toMatch(/Context|stack|\n\s+at /);
  await runMain('jobs', 'add', 'report', 'Write it');
  expect((await runMain('jobs', 'start', '--once', '--verbose')).err).toContain('"stack"');
});

describe('llm', () => {
  /** The AI SDK asks OpenAI's Responses API. */
  const answer = (text: string) => ({ body: {
    id: 'r', object: 'response', created_at: 1, status: 'completed', model: 'm', usage: { input_tokens: 5, output_tokens: 3, total_tokens: 8 },
    output: [{ type: 'message', id: 'm', role: 'assistant', status: 'completed', content: [{ type: 'output_text', text, annotations: [] }] }],
  } });
  const asked = () => server.requests.map(({ body }) => ({ model: body.model, input: JSON.stringify(body.input) }));

  it('json asks the model and prints its JSON', async () => {
    await start([answer('```json\n{"city":"Paris"}\n```'), answer('{"city":"Paris"}'), answer('Paris, I think')]);
    expect(JSON.parse((await runCli('llm', 'json', 'A city')).out)).toEqual({ city: 'Paris' });
    expect((await runCli('llm', 'json', 'A city', '--json')).json).toMatchObject({ success: true, data: { object: { city: 'Paris' } } });
    expect(asked()[0].input).toContain('A city');
    expect(await runCli('llm', 'json', 'A city')).toMatchObject({ code: 1, err: expect.stringContaining('the answer is not JSON: Paris, I think') });
    expect((await runCli('llm', 'json')).out).toContain('Example code');
    expect(server.requests).toHaveLength(3);
  });

  it('trace sends the prompt, to the model of --config', async () => {
    fs.writeFileSync('my.yaml', 'model: openai/gpt-6-sol');
    await start([answer('Paris.')]);
    const { json } = await runCli('llm', 'trace', 'Capital of France?', '--config', 'my.yaml', '--json');
    expect(json.data.response).toBe('Paris.');
    expect(asked()).toEqual([{ model: 'gpt-6-sol', input: expect.stringContaining('Capital of France?') }]);
  });
});

describe('providers and llm test', () => {
  const KEYS = ['GOOGLE_API_KEY', 'GOOGLE_GENERATIVE_AI_API_KEY', 'GEMINI_API_KEY', 'OLLAMA_BASE_URL', 'OLLAMA_API_BASE', 'OLLAMA_HOST', 'OLLAMA_API_KEY'];
  const plainFetch = globalThis.fetch;
  beforeEach(() => { KEYS.forEach((name) => delete process.env[name]); });
  afterEach(() => { globalThis.fetch = plainFetch; });

  it.each(['GEMINI_API_KEY', 'GOOGLE_API_KEY', 'GOOGLE_GENERATIVE_AI_API_KEY'])('take the Google key from %s, as agents do', async (name) => {
    process.env[name] = 'google-key';
    await start(() => ({ text: 'test ok' }));
    globalThis.fetch = ((url: string, init: RequestInit) =>
      plainFetch(String(url).replace(/^https:\/\/generativelanguage\.googleapis\.com/, server.origin), init)) as typeof fetch;

    expect((await runCli('providers', 'doctor', 'google', '--json')).json.data).toMatchObject({ env_key: name, status: 'ready' });
    const all = (await runCli('providers', 'doctor', '--json')).json.data;
    expect(JSON.stringify(all)).toContain(`"${name}"`);
    expect(await runCli('providers', 'test', 'google', '--json')).toMatchObject({ code: 0 });
    expect(server.requests[0].headers['x-goog-api-key']).toBe('google-key');
  });

  it('need no key for a server on this machine', async () => {
    expect((await runCli('providers', 'doctor', 'ollama', '--json')).json.data)
      .toMatchObject({ status: 'ready', base_url: 'http://127.0.0.1:11434/v1' });
    await start(() => ({ text: 'test ok' }));
    // Not OLLAMA_BASE_URL, which was the only variable they looked at.
    process.env.OLLAMA_HOST = server.origin;
    for (const command of ['providers', 'llm']) {
      expect(await runCli(command, 'test', 'ollama', '--json')).toMatchObject({ code: 0, json: { success: true } });
    }
    expect(server.requests.map(({ body }) => body.model)).toEqual(['llama3.2', 'llama3.2']);
  });

  it('ask an OpenAI-compatible server at the address of --base-url or OPENAI_COMPATIBLE_BASE_URL', async () => {
    delete process.env.OPENAI_COMPATIBLE_BASE_URL;
    delete process.env.OPENAI_COMPATIBLE_API_KEY;
    await start(() => ({ text: 'test ok' }));
    const url = server.url;
    delete process.env.OPENAI_BASE_URL;
    const test = (command: string, ...more: string[]) => runCli(command, 'test', 'openai-compatible', '--model', 'my-model', ...more, '--json');

    expect(await test('providers')).toMatchObject({ code: 2, json: { error: { message: expect.stringContaining('--base-url or OPENAI_COMPATIBLE_BASE_URL') } } });
    expect((await test('llm')).json.error.message).toContain('OPENAI_COMPATIBLE_BASE_URL');
    expect((await runCli('providers', 'doctor', 'openai-compatible', '--json')).json.data.status).toBe('missing_base_url');
    expect(await runCli('llm', 'validate', 'openai-compatible', '--json')).toMatchObject({ code: 1, json: { data: { valid: false } } });
    expect((await runCli('llm', 'providers', '--json')).json.data.providers).toContainEqual(expect.objectContaining({ id: 'openai-compatible', status: 'missing_base_url' }));
    for (const command of ['providers', 'llm']) expect(await test(command, '--base-url', url)).toMatchObject({ code: 0, json: { success: true } });

    process.env.OPENAI_COMPATIBLE_BASE_URL = url;
    process.env.OPENAI_COMPATIBLE_API_KEY = 'own-key';
    expect((await runCli('providers', 'doctor', 'openai-compatible', '--json')).json.data).toMatchObject({ status: 'ready', base_url: url });
    for (const command of ['providers', 'llm']) expect(await test(command)).toMatchObject({ code: 0 });
    expect(server.requests.map(({ path: where, headers, body }) => [where, headers.authorization, body.model])).toEqual([
      ...Array(2).fill(['/v1/chat/completions', undefined, 'my-model']),
      ...Array(2).fill(['/v1/chat/completions', 'Bearer own-key', 'my-model']),
    ]);
  });

  it('send DeepSeek no temperature, which its thinking models ignore', async () => {
    await start(() => ({ text: 'test ok' }));
    process.env.DEEPSEEK_API_KEY = 'k';
    process.env.TEST_DEEPSEEK_URL = server.url;
    for (const command of ['providers', 'llm']) expect(await runCli(command, 'test', 'deepseek', '--json')).toMatchObject({ code: 0 });
    expect(server.requests.map(({ body }) => [body.model, body.temperature])).toEqual(Array(2).fill(['deepseek-flash', undefined]));
  });

  it.each([
    ['GOOGLE_VERTEX_API_KEY', true], ['GOOGLE_APPLICATION_CREDENTIALS', false], ['GOOGLE_VERTEX_PROJECT', false],
  ])('take %s for Google Vertex', async (name, isKey) => {
    const names = ['GOOGLE_VERTEX_API_KEY', 'GOOGLE_APPLICATION_CREDENTIALS', 'GOOGLE_VERTEX_PROJECT'];
    names.forEach((each) => delete process.env[each]);
    expect((await runCli('providers', 'doctor', 'google-vertex', '--json')).json.data.status).toBe('missing_key');
    process.env[name] = 'value';
    expect((await runCli('providers', 'doctor', 'google-vertex', '--json')).json.data).toMatchObject({ status: 'ready', has_key: isKey });
  });

  it('info says that a local server is available without a key', async () => {
    for (const name of ['ollama', 'lmstudio']) {
      expect((await runCli('providers', 'info', name, '--json')).json.data).toMatchObject({ available: true, is_builtin: true, has_api_key: false });
      expect((await runCli('providers', 'info', name)).out).toMatch(/Available: ✅ Yes[^]*API Key: Not needed/);
    }
    expect((await runCli('providers', 'info', 'groq', '--json')).json.data.available).toBe(false);
  });

  it.each(['elevenlabs', 'deepgram'])('say that %s has no chat models', async (provider) => {
    process.env[`${provider.toUpperCase()}_API_KEY`] = 'k';
    for (const command of ['providers', 'llm']) {
      const { code, json } = await runCli(command, 'test', provider, '--json');
      expect(code).toBe(2);
      expect(json.error.message).toContain(`'${provider}' has no chat models, only `);
    }
  });

  it('never ask for a model called "default"', async () => {
    process.env.XAI_API_KEY = process.env.TOGETHER_API_KEY = 'k';
    // @ai-sdk/xai may be missing here; the line before the request names the model either way.
    expect((await runCli('llm', 'test', 'xai')).out).toContain('xai/grok-');
    for (const command of ['providers', 'llm']) {
      const { code, json } = await runCli(command, 'test', 'togetherai', '--json');
      expect(code).toBeGreaterThan(0);
      expect(json.error.message).toContain("Which model of 'togetherai'?");
    }
  });
});

describe('what a new user types', () => {
  it.each([['chat'], ['run'], ['agent'], ['agent', 'chat'], ['agents']])('%s %s asks the whole question when it has no quotes', async (...command) => {
    await start(() => ({ text: 'ok' }));
    expect(await runCli(...command, 'write', 'a', 'poem', '--model', 'gpt-4o-mini')).toMatchObject({ code: 0 });
    expect(conversations()[0]).toEqual(['write a poem']);
  });

  it.each([
    ['run', 'hi'], ['agent', 'hi'], ['agents', 'hi'], ['workflow', 'flow.yaml'], ['eval', 'judge', '--input', 'hi'],
    ['eval', 'accuracy', '--input', 'hi', '--expected', 'hi'], ['research', 'hi'], ['guardrail', 'check', 'hi'],
  ])('%s %s prints nothing but JSON with --json --verbose', async (...command) => {
    fs.writeFileSync('flow.yaml', 'steps:\n  - {name: one, task: hi}\n');
    await start(() => ({ text: 'ok' }));
    const { json } = await runCli(...command, '--model', 'gpt-4o-mini', '--json', '--verbose');
    expect(json).toHaveProperty('success');
  });

  it('keeps the warnings of the AI SDK out of the JSON on stdout', async () => {
    const { info } = console;
    // The SDK prints them with `console.info` while the request runs.
    await start(() => { console.info('AI SDK Warning System'); return { text: 'ok' }; });
    try {
      const { err, json } = await runMain('llm', 'test', 'openai', '--json');
      expect(json.success).toBe(true);
      expect(err).toContain('AI SDK Warning System');
    } finally {
      console.info = info;
    }
  });

  it('workflow names the steps that it skipped, and does not count them', async () => {
    fs.writeFileSync('flow.yaml', 'steps:\n  - {name: one, task: hi}\n  - {name: two, task: hi, condition: "{{one}} contains no"}\n');
    await start(() => ({ text: 'yes' }));
    const { out } = await runCli('workflow', 'flow.yaml', '--model', 'gpt-4o-mini');
    expect(out).toContain('Skipped step: two');
    expect(out).toMatch(/Steps executed\s+1\n/);
  });
});
