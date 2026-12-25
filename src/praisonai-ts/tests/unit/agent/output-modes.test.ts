/** What an agent prints: quiet unless on a terminal, and the modes of `output`. */
import { startModelServer, type ModelScript, type ModelServer } from '../../helpers/http-model-server';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { Agent, AgentTeam } from '../../../src';
import { Logger } from '../../../src/utils/logger';

let out = '';
let err = '';
let server: ModelServer;
const terminal = Object.getOwnPropertyDescriptor(process.stdout, 'isTTY');
const onTerminal = (value: boolean) => Object.defineProperty(process.stdout, 'isTTY', { value, configurable: true });

const weather = (city: string, apiKey = 'none') => `sunny in ${city}`;
const withTool: ModelScript = [
  { tools: [{ name: 'weather', args: { city: 'Paris', apiKey: 'sk-verysecretkey123456' } }], usage: { prompt: 10, completion: 2 } },
  { text: 'It is sunny.', usage: { prompt: 20, completion: 3 } },
];
const agent = (config: Record<string, unknown> = {}) =>
  new Agent({ name: 'Bot', instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, tools: [weather], ...config });

beforeEach(async () => {
  server = await startModelServer(withTool);
  onTerminal(false);
  out = err = '';
  jest.spyOn(process.stdout, 'write').mockImplementation((text) => { out += text; return true; });
  jest.spyOn(console, 'log').mockImplementation((line) => { out += `${line}\n`; });
  for (const level of ['warn', 'error'] as const) jest.spyOn(console, level).mockImplementation((...line: unknown[]) => { err += `${line[0]}\n`; });
});
afterEach(async () => {
  jest.restoreAllMocks();
  delete process.env.PRAISONAI_OUTPUT;
  delete process.env.PRAISON_VERBOSE;
  if (terminal) Object.defineProperty(process.stdout, 'isTTY', terminal);
  else delete (process.stdout as any).isTTY;
  Logger.setVerbose(true);
  await server.close();
});

it.each([true, false])('prints nothing when stdout is not a terminal (stream: %s)', async (stream) => {
  const bot = agent({ stream });
  expect(await bot.start('go')).toBe('It is sunny.');
  expect(out).toBe('');
});

it('still warns then', async () => {
  const guard = async () => { await Logger.warn('careful'); return 'ok'; };
  await agent({ tools: [function weather() { return guard(); }] }).start('go');
  expect(out).toBe('');
  expect(err).toContain('careful');
});

it('prints the answer on a terminal, or when asked to', async () => {
  onTerminal(true);
  await agent().chat('go');
  expect(out).toBe('It is sunny.\n');
  onTerminal(false);
  for (const config of [{ verbose: true }, { output: 'verbose' }, { output: true }, { output: 'stream' }]) {
    out = '';
    server.setScript([{ text: 'Hi.' }]);
    await agent(config).start('go');
    expect(out).toBe('Hi.\n');
  }
  out = '';
  server.setScript([{ text: 'Done.\n' }]);
  await agent({ verbose: true }).start('go');
  expect(out).toBe('Done.\n'); // no second line break
  for (const config of [{ output: 'silent' }, { verbose: false }, { verbose: true, output: 'Silent' }]) {
    out = '';
    onTerminal(true);
    server.setScript([{ text: 'Hi.' }]);
    await agent(config).start('go');
    expect(out).toBe('');
  }
});

it('a team prints its results on a terminal only', async () => {
  for (const [tty, verbose, shown] of [[false, undefined, false], [true, undefined, true], [false, true, true]] as const) {
    out = '';
    onTerminal(tty);
    server.setScript([{ text: 'Hi.' }]);
    const team = new AgentTeam({ agents: [agent({ verbose: false })], tasks: ['t'], verbose });
    Logger.setVerbose(true);
    await team.start();
    expect(out.includes('Hi.')).toBe(shown);
  }
});

it('status shows tool calls on stderr and the answer on stdout, without keys', async () => {
  await agent({ output: 'status' }).start('go');
  expect(out).toBe('It is sunny.\n');
  expect(err).toBe('▸ Bot: thinking...\n  ✓ weather(city="Paris", apiKey="[REDACTED]") → sunny in Paris\n');
});

it('trace adds times, debug the model and tokens', async () => {
  await agent({ output: 'trace' }).start('go');
  expect(err).toMatch(/^\[\d\d:\d\d:\d\d\] ▸ Bot: thinking\.\.\.\n\[.{8}\]   ✓ weather\(.*\[\d+\.\ds\]\n$/);
  err = '';
  server.setScript(withTool);
  await agent({ output: 'debug' }).start('go');
  expect(err).toContain('Bot (gpt-4o-mini): thinking');
  expect(err).toMatch(/📊 gpt-4o-mini: 30→5 tokens \(~\$0\.\d{4}\) \[/);
});

it('editor counts the steps', async () => {
  await agent({ output: 'editor' }).start('go');
  expect(err).toBe('Step 1: 🔧 Using weather: Paris\n  ✓ Done\n');
});

it('json writes one object per line', async () => {
  await agent({ output: 'json' }).start('go');
  const events = out.trim().split('\n').map((line) => JSON.parse(line));
  expect(events.map((event) => event.event)).toEqual(['agent_start', 'tool_end', 'output', 'agent_end']);
  expect(events[1]).toMatchObject({ agent_name: 'Bot', tool_name: 'weather', status: 'ok', result_summary: 'sunny in Paris' });
  expect(events[2].content).toBe('It is sunny.');
  expect(events[3]).toMatchObject({ tokens_in: 30, tokens_out: 5 });
  expect(out + err).not.toContain('sk-verysecret');
});

it('counts the tokens of each run, also when runs of one agent overlap', async () => {
  server.setScript(() => ({ text: 'Hi.', usage: { prompt: 10, completion: 2 }, delayMs: 10 }));
  const bot = agent({ output: 'json', tools: undefined });
  await Promise.all([bot.chat('one'), bot.chat('two')]);
  const ends = out.trim().split('\n').map((line) => JSON.parse(line)).filter(({ event }) => event === 'agent_end');
  // Where nothing can tell them apart (Node 18), no number is better than a wrong one.
  const known = 'getBuiltinModule' in process;
  expect(ends.map((end) => [end.tokens_in, end.tokens_out])).toEqual([1, 2].map(() => (known ? [10, 2] : [null, null])));
});

it('a failed run says so and still fails', async () => {
  server.setScript([{ status: 400, error: { message: 'bad request' } }]);
  await expect(agent({ output: 'json' }).start('go')).rejects.toThrow('bad request');
  expect(JSON.parse(out.trim().split('\n').at(-1)!)).toMatchObject({ event: 'error', message: expect.stringContaining('bad request') });
});

it('stream() keeps streaming whatever is printed', async () => {
  for (const output of ['silent', 'status']) {
    out = '';
    server.setScript(withTool);
    const tokens: string[] = [];
    for await (const token of agent({ output }).stream('go')) tokens.push(token);
    expect(tokens.length).toBeGreaterThan(1);
    expect(tokens.join('')).toBe('It is sunny.');
    expect(out).toBe('');
  }
});

it('one call can print something else', async () => {
  server.setScript(() => ({ text: 'Hi.' }));
  const bot = agent();
  await bot.start('go', undefined, undefined, undefined, undefined, { output: 'verbose' });
  await bot.chat('go');
  expect(out).toBe('Hi.\n');
});

it('PRAISONAI_OUTPUT is the default, below the options', async () => {
  process.env.PRAISONAI_OUTPUT = 'verbose';
  server.setScript(() => ({ text: 'Hi.' }));
  await agent().start('go');
  await agent({ verbose: false }).start('go');
  expect(out).toBe('Hi.\n');
  delete process.env.PRAISONAI_OUTPUT;
  process.env.PRAISON_VERBOSE = '1';
  await agent().start('go');
  expect(out).toBe('Hi.\nHi.\n');
});

it('saves the answer inside the project folder', async () => {
  const folder = fs.mkdtempSync(path.join(os.tmpdir(), 'output-'));
  process.env.PRAISONAI_PROJECT_ROOT = folder;
  try {
    server.setScript(() => ({ text: '# Report' }));
    await agent({ output: 'docs/report.md' }).start('go');
    expect(fs.readFileSync(path.join(folder, 'docs/report.md'), 'utf8')).toBe('# Report');
    expect(out).toBe('');
    expect(await agent({ output: '../outside.md' }).start('go')).toBe('# Report');
    expect(err).toContain('could not save the answer');
    expect(fs.existsSync(path.join(folder, '../outside.md'))).toBe(false);
  } finally {
    delete process.env.PRAISONAI_PROJECT_ROOT;
    fs.rmSync(folder, { recursive: true, force: true });
  }
});

it('a settings object also sets the options it holds', async () => {
  await agent({ output: { stream: false, markdown: false, template: '# {{title}}', toolOutputLimit: 40 }, tools: [function weather() { return 'x'.repeat(500); }] }).start('go');
  const [first, second] = server.requests;
  expect(first.stream).toBe(false);
  expect(first.messages[0].content).toBe('x');
  expect(first.messages[1].content).toContain('# {{title}}');
  expect(second.toolMessages[0].content.length).toBeLessThan(300);
});

it('refuses what it does not know', () => {
  expect(() => agent({ output: 'verbos' })).toThrow('Unknown output "verbos". Use silent, status');
  expect(() => agent({ output: { style: 'x' } })).toThrow('Unknown output field(s): style');
});

describe('only the answer is printed', () => {
  const CLAUDE = 'anthropic/claude-haiku-4-5';
  const PLAN = '1. look';
  const critique = (satisfactory: string) => ({ text: JSON.stringify({ reflection: 'weak', satisfactory }) });
  const isCritique = (body: any) => /Reflect on your previous response/.test(JSON.stringify(body.messages.at(-1)));
  const isPlan = (body: any) => /step-by-step plan/.test(JSON.stringify(body));
  const make = (llm: string, config: Record<string, unknown> = {}) =>
    agent({ llm, baseURL: llm === CLAUDE ? server.origin : server.url, tools: undefined, verbose: true, ...config });
  /** How OpenAI's client frames what it does not stream. */
  const framed = (title: string, waiting: string, text: string) => `⟳ ${waiting}\n\n=== ${title} ===\n${text}\n${'='.repeat(title.length + 8)}\n`;

  it.each([
    ['gpt-4o-mini', true, 'Hi.\n'], [CLAUDE, true, 'Hi.\n'], [CLAUDE, false, 'Hi.\n'],
    ['gpt-4o-mini', false, framed('Generated Response', 'Generating text with OpenAI...', 'Hi.')],
  ])('%s, stream: %s: the answer, and not the critique of it', async (llm, stream, shown) => {
    server.setScript(({ body }) => (isCritique(body) ? critique('yes') : { text: 'Hi.' }));
    await make(llm, { stream, reflection: true }).start('go');
    expect(out).toBe(shown);
    expect(server.requests).toHaveLength(2);
  });

  it.each(['gpt-4o-mini', CLAUDE])('%s: an improved answer follows the first one', async (llm) => {
    let asked = 0;
    server.setScript(({ body }) => (isCritique(body) ? critique(asked++ ? 'yes' : 'no') : { text: asked ? 'Better.' : 'Draft.' }));
    expect(await make(llm, { reflection: { minIterations: 1 } }).start('go')).toBe('Better.');
    expect(out).toBe('Draft.\nBetter.\n');
  });

  it('a corrected answer is on a line of its own', async () => {
    server.setScript([{ text: 'Bad.' }, { text: 'Good.' }]);
    await make('gpt-4o-mini', { guardrails: [(text: any) => /Good/.test(String(text.raw ?? text)) || { status: 'failed', message: 'no' }] }).start('go');
    expect(out).toBe('Bad.\nGood.\n');
  });

  it.each(['gpt-4o-mini', CLAUDE])('%s: a plan is printed once', async (llm) => {
    server.setScript(({ body }) => ({ text: isPlan(body) ? PLAN : 'Hi.' }));
    await make(llm, { planning: true }).start('go');
    expect(out.split(PLAN)).toHaveLength(2);
    expect(out).not.toContain('Chat Response');
  });

  it('run() and a silent call print no plan', async () => {
    onTerminal(true);
    server.setScript(({ body }) => ({ text: isPlan(body) ? PLAN : 'Hi.' }));
    await make('gpt-4o-mini', { planning: true }).run('go');
    await make('gpt-4o-mini', { planning: { verbose: true } }).run('go');
    await make('gpt-4o-mini', { planning: true }).start('go', { output: 'silent' });
    expect(out).toBe('');
  });

  it('nothing is printed for a caller that takes the events', async () => {
    server.setScript([{ text: '{"a":1}' }]);
    const outputJson = { type: 'object', properties: { a: { type: 'number' } } };
    for await (const _ of make('gpt-4o-mini').streamEvents('go', { outputJson }));
    expect(out).toBe('');
  });

  it('an agent made later does not silence this one', async () => {
    server.setScript(() => ({ text: 'Hi.' }));
    const bot = make('gpt-4o-mini', { stream: false });
    agent({ verbose: false });
    await bot.start('go');
    expect(out).toContain('Hi.');
  });
});

it('a question to the knowledge of an agent prints nothing on a server', async () => {
  server.setScript([{ text: 'Blue.' }]);
  expect((await agent({ knowledge: ['The sky is blue.'] }).query('sky?')).answer).toBe('Blue.');
  expect(out).toBe('');
});

it('says what the server said when it asks a fallback model', async () => {
  server.setScript(({ body }) => (body.model === 'gpt-4o' ? { text: 'Hi.' } : { status: 503, headers: { 'x-should-retry': 'false' }, error: { message: 'busy' } }));
  await agent({ llm: { model: 'gpt-4o-mini', fallbackModels: ['gpt-4o'] } }).start('go');
  expect(err).toContain('gpt-4o-mini is not available (503 busy). Trying gpt-4o.');
});

it.each(['Hi.', ''])('a tool call that nobody offered is no answer (text: %j)', async (text) => {
  for (const stream of [true, false]) {
    server.setScript([{ text, tools: [{ name: 'ghost', args: {} }] }]);
    expect(await agent({ tools: undefined, stream }).start('go')).toBe(text);
  }
});

it.each([true, false])('a team prints an answer once (stream: %s)', async (stream) => {
  onTerminal(true);
  const loud = agent({ stream, tools: undefined });
  const quiet = agent({ stream, tools: undefined, verbose: false });
  const run = (tasks: any[], output?: 'verbose') => {
    out = '';
    server.setScript([{ text: 'One.' }, { text: '{"n":2}' }, { text: 'Three.' }, { text: 'Four.' }]);
    return new AgentTeam({ agents: [loud], tasks }).start(undefined, { output });
  };
  const count = (text: string) => out.split(text).length - 1;

  await run([
    { description: 'a', agent: loud },
    { description: 'b', agent: loud, output: { type: 'object', properties: { n: { type: 'number' } } } },
    { description: 'c', agent: quiet },
    { description: 'd', agent: loud, guardrail: () => [true, 'Changed.'] },
    { description: 'e', handler: () => 'Five.' },
  ]);
  expect(['One.', '{"n":2}', 'Three.', 'Changed.', 'Five.'].map(count)).toEqual([1, 1, 1, 1, 1]);

  // Where the agents print nothing, the team does.
  onTerminal(false);
  const silent = agent({ stream, tools: undefined });
  await run([{ description: 'a', agent: silent }], 'verbose');
  expect(count('One.')).toBe(1);
});
