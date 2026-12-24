import '../../helpers/http-model-server';
import { execFileSync } from 'child_process';
import fs from 'fs';
import os from 'os';
import path from 'path';
import { Readable } from 'stream';
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { runCli } from '../../helpers/run-cli';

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

  it('needs a question to ask', async () => {
    await start([]);
    const { code, out } = await runCli('eval', 'reliability', '--expected-tools', 'weather', '--json');
    expect(out).toMatch(/--input is required/);
    expect(code).toBe(1);
  });
});
