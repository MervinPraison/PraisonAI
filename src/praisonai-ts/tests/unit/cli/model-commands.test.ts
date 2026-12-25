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
    expect(code).toBe(1);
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
    expect(code).toBe(1);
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
