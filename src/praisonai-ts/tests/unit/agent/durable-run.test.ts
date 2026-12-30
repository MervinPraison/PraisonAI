/** `durable: true`: each step of a run is on the disk before the next one is taken. */
import { mkdirSync, mkdtempSync, readdirSync, rmSync } from 'fs';
import { tmpdir } from 'os';
import { join } from 'path';
import { Agent, type AgentEvent } from '../../../src/agent/simple';
import { ToolExecutionError } from '../../../src/errors';
import { RunJournal, type JournalEvent } from '../../../src/runtime';
import { mockModel, modelError, toolCall } from '../../../src/testing';
import { tool, type ToolContext } from '../../../src/tools/decorator';
import { childPrograms } from '../../helpers/child-program';

let dir: string;
let journalPath: string;
let journal: RunJournal;
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'durable-'));
  journalPath = join(dir, 'journal.db');
  journal = new RunJournal(journalPath);
});
afterEach(async () => {
  await journal.close();
  rmSync(dir, { recursive: true, force: true });
});

const make = (script: Parameters<typeof mockModel>[0], more: object = {}) =>
  new Agent({ name: 'Shop', instructions: 'x', llm: mockModel(script), verbose: false, stream: false, durable: true, journalPath, ...more });
const call = (id: string, name: string, args: Record<string, unknown> = {}) => ({ ...toolCall(name, args), id });
const steps = (events: JournalEvent[]) => events.map(({ seq, kind, payload }) => [seq, kind, payload]);
const status = async (agent: Agent) => (await journal.runMeta(agent.lastDurableRunId!))?.status;

function add({ a, b }: { a: number; b: number }) { return a + b; }
function fail() { throw new Error('no money'); }

it('writes each decision, begin and result, with the calls of a round next to each other', async () => {
  const agent = make([{ text: 'Adding.', toolCalls: [call('c1', 'add', { a: 1, b: 2 }), call('c2', 'add', { a: 3, b: 4 })] } as any, call('c1', 'fail'), 'It is 3 and 7.'], { tools: [add, fail] });
  await expect(agent.start('Add them')).resolves.toBe('It is 3 and 7.');

  const id = agent.lastDurableRunId!;
  expect(await journal.runMeta(id)).toMatchObject({ agent: 'Shop', task: 'Add them', status: 'succeeded', metadata: { version: 1, explicit_resume: false } });
  const decision = (callId: string, name: string, args: object, content: string, round: number) => ({
    message: { role: 'assistant', content, tool_calls: [{ id: callId, type: 'function', function: { name, arguments: JSON.stringify(args) } }] }, round,
  });
  const rows = steps(await journal.events(id));
  const third = (rows[rows.length - 1][2] as any).tool_call_id;
  expect(third).toMatch(/^call_\w{32}$/);
  expect(rows).toEqual([
    [0, 'model_decision', decision('c1', 'add', { a: 1, b: 2 }, 'Adding.', 0)],
    [0, 'tool_call', { name: 'add', args: { a: 1, b: 2 }, tool_call_id: 'c1', idempotency_key: `${id}:0:add` }],
    [0, 'tool_result', { tool_call_id: 'c1', result: '3', ok: true }],
    [0, 'iteration', { index: 0 }],
    [1, 'model_decision', decision('c2', 'add', { a: 3, b: 4 }, '', 0)],
    [1, 'tool_call', { name: 'add', args: { a: 3, b: 4 }, tool_call_id: 'c2', idempotency_key: `${id}:1:add` }],
    [1, 'tool_result', { tool_call_id: 'c2', result: '7', ok: true }],
    [1, 'iteration', { index: 1 }],
    // Asked with the id of the first call, as servers do that count from zero in every reply.
    [2, 'model_decision', decision(third, 'fail', {}, '', 1)],
    [2, 'tool_call', { name: 'fail', args: {}, tool_call_id: third, idempotency_key: `${id}:2:fail` }],
    [2, 'tool_result', { tool_call_id: third, result: 'Error: no money', ok: false }],
  ]);
  expect(await journal.lastIteration(id)).toBe(1);
  expect(readdirSync(`${journalPath}-locks`)).toEqual([]);
});

it('has the call on the disk while its tool runs, and its result before anybody hears of it', async () => {
  const seen: string[][] = [];
  // From another connection, as after a crash.
  const look = async () => { seen.push((await journal.events(agent.lastDurableRunId!)).map(({ seq, kind }) => `${seq} ${kind}`)); };
  const pay = tool({ name: 'pay', description: 'x', execute: async () => { await look(); return 'paid'; } });
  const agent = make([call('c1', 'pay'), 'Done.'], { tools: [pay], stream: true });
  const events: AgentEvent[] = [];
  for await (const event of agent.streamEvents('Pay')) {
    events.push(event);
    if (event.type === 'tool_result') await look();
  }
  expect(seen).toEqual([['0 model_decision', '0 tool_call'], ['0 model_decision', '0 tool_call', '0 tool_result', '0 iteration']]);
  expect(events.map(({ type }) => type)).toEqual(['tool_call', 'tool_result', 'text', 'finish']);
});

it('writes the result of a call that was refused, is unknown, is over the limit or cannot be read', async () => {
  const refuse = { pre_tool_call: ({ toolName }: any) => (toolName === 'add' ? null : undefined) };
  const agent = make([[call('c1', 'add'), call('c2', 'nothing'), { ...call('c3', 'fail'), arguments: '[1]' }, call('c4', 'fail')] as any, 'Sorry.'],
    { tools: [add, fail], hooks: refuse, maxToolCallsPerTurn: 3 });
  await agent.start('Go');
  const events = steps(await journal.events(agent.lastDurableRunId!));
  expect(events.filter(([, kind]) => kind === 'tool_call')).toEqual([]);
  expect(events.filter(([, kind]) => kind === 'tool_result').map(([seq, , payload]: any) => [seq, payload.ok, payload.result])).toEqual([
    [0, false, 'Error: Tool call "add" was blocked by a pre_tool_call hook.'],
    [1, false, 'Error: Function nothing not registered'],
    [2, false, expect.stringContaining('Invalid arguments for tool fail')],
    [3, false, expect.stringContaining('Tool call limit reached')],
  ]);
  expect(events.filter(([, kind]) => kind === 'iteration')).toEqual([[0, 'iteration', { index: 0 }]]);
});

it('tells the tool the run and a key for the call', async () => {
  const told: ToolContext[] = [];
  const pay = tool({ name: 'pay', description: 'x', execute: (_: object, context?: ToolContext) => { told.push(context!); return 'paid'; } });
  const agent = make([[call('c1', 'pay'), call('c2', 'pay')] as any, 'Done.'], { tools: [pay] });
  await agent.start('Pay twice');
  const id = agent.lastDurableRunId!;
  expect(told.map(({ runId, idempotencyKey }) => [runId, idempotencyKey])).toEqual([[id, `${id}:0:pay`], [id, `${id}:1:pay`]]);

  const plain = make([call('c1', 'pay'), 'Done.'], { tools: [pay], durable: false });
  await plain.start('Pay');
  expect(Object.keys(told[2])).not.toContain('idempotencyKey');
  expect(Object.keys(told[2])).not.toContain('runId');
  expect(plain.lastDurableRunId).toBeUndefined();
});

describe('how it ends', () => {
  it('cancelled, while a tool is at work', async () => {
    const stop = new AbortController();
    let finish!: (text: string) => void;
    const slow = tool({ name: 'slow', description: 'x', execute: () => { stop.abort(); return new Promise<string>((done) => { finish = done; }); } });
    const agent = make([call('c1', 'slow'), 'Never.'], { tools: [slow] });
    await expect(agent.start('Go', { signal: stop.signal })).rejects.toThrow();
    expect(await status(agent)).toBe('cancelled');
    // What the tool still gives is not part of the run any more.
    finish('late');
    await new Promise(setImmediate);
    expect((await journal.events(agent.lastDurableRunId!)).map(({ kind }) => kind)).toEqual(['model_decision', 'tool_call']);
  });

  it('cancelled, when the reader of a stream goes away', async () => {
    const agent = make([call('c1', 'add', { a: 1, b: 1 }), 'Two.'], { tools: [add] });
    for await (const event of agent.streamEvents('Go')) if (event.type === 'tool_result') break;
    while ((await status(agent)) === 'running') await new Promise(setImmediate);
    expect(await status(agent)).toBe('cancelled');
  });

  it('out of time', async () => {
    const slow = tool({ name: 'slow', description: 'x', execute: () => new Promise(() => undefined) });
    const agent = make([call('c1', 'slow')], { tools: [slow], maxExecutionTime: 0.05 });
    await expect(agent.start('Go')).rejects.toMatchObject({ code: 'TIME_LIMIT' });
    expect(await status(agent)).toBe('cancelled');
  });

  it('open, after an error that may pass', async () => {
    const agent = make([call('c1', 'add', { a: 1, b: 1 }), modelError(503)], { tools: [add] });
    await expect(agent.start('Go')).rejects.toThrow('503');
    expect(await status(agent)).toBe('running');
    expect(await journal.interruptedRuns()).toEqual([agent.lastDurableRunId]);
  });

  it('failed, after a tool error that is said to be for good', async () => {
    const agent = make([new ToolExecutionError('gone', { toolName: 'x', isRetryable: false })]);
    await expect(agent.start('Go')).rejects.toThrow('gone');
    expect(await status(agent)).toBe('failed');
  });

  it('with an outcome instead of an error', async () => {
    const agent = make([call('c1', 'add', { a: 1, b: 1 }), modelError(503)], { tools: [add] });
    expect(await agent.run('Go', { returnOutcome: true })).toMatchObject({ succeeded: false, reason: 'failed' });
    expect(await status(agent)).toBe('running');
  });
});

it('asks the model again after a passing failure without writing the round twice', async () => {
  const agent = make([call('c1', 'add', { a: 1, b: 1 }), modelError(503), call('c2', 'add', { a: 2, b: 2 }), 'Done.'], { tools: [add], retry: { maxRetries: 1, baseDelay: 0.001 } });
  await agent.start('Go');
  expect((await journal.events(agent.lastDurableRunId!)).filter(({ kind }) => kind === 'model_decision').map(({ seq, payload }) => [seq, payload.round])).toEqual([[0, 0], [1, 1]]);
});

it('goes on in one run when an answer is sent back', async () => {
  const agent = make([call('c1', 'add', { a: 1, b: 1 }), 'bad', call('c2', 'add', { a: 2, b: 2 }), 'good'], { tools: [add], guardrails: (text: string) => text === 'good' });
  await expect(agent.start('Go')).resolves.toBe('good');
  expect((await journal.events(agent.lastDurableRunId!)).filter(({ kind }) => kind === 'iteration')).toHaveLength(2);
});

it('writes one run for an agent and the agents that its tools and handoffs call', async () => {
  const helper = make([call('h1', 'add', { a: 1, b: 1 }), 'helped'], { name: 'Helper', tools: [add] });
  const expert = make(['transferred'], { name: 'Expert' });
  const agent = make([call('c1', 'helper', { input: 'help' }), call('c2', 'transfer_to_expert'), 'Done.'], { tools: [helper.asTool('Helps', 'helper')], handoffs: [expert] });
  await expect(agent.start('Go')).resolves.toBe('Done.');
  expect(helper.lastDurableRunId ?? expert.lastDurableRunId).toBeUndefined();
  const events = await journal.events(agent.lastDurableRunId!);
  expect(events.filter(({ kind }) => kind === 'tool_result').map(({ payload }) => payload.result)).toEqual(['helped', 'transferred']);
  // On its own it writes its own.
  const alone = make(['ok'], { name: 'Alone' });
  await alone.start('Go');
  expect(await status(alone)).toBe('succeeded');
});

it('keeps the runs of several agents apart that work at once in one file', async () => {
  const agents = Array.from({ length: 6 }, (_, i) => make([call('c1', 'add', { a: i, b: 1 }), call('c1', 'add', { a: i, b: 2 }), `done ${i}`], { name: `A${i}`, tools: [add] }));
  await Promise.all(agents.map((agent) => agent.start('Go')));
  for (const [i, agent] of agents.entries()) {
    const results = (await journal.events(agent.lastDurableRunId!)).filter(({ kind }) => kind === 'tool_result').map(({ payload }) => payload.result);
    expect(results).toEqual([String(i + 1), String(i + 2)]);
    expect(await journal.runMeta(agent.lastDurableRunId!)).toMatchObject({ agent: `A${i}`, status: 'succeeded' });
  }
});

describe('a journal that cannot be written', () => {
  it('stops the run before it begins', async () => {
    mkdirSync(journalPath);
    const ran = jest.fn(() => 'x');
    const agent = make([call('c1', 'pay'), 'Done.'], { tools: [tool({ name: 'pay', description: 'x', execute: ran })] });
    await expect(agent.start('Go')).rejects.toThrow(`Agent Shop: the journal ${journalPath} could not be written, so the run did not begin.`);
    expect(ran).not.toHaveBeenCalled();
    rmSync(journalPath, { recursive: true });
  });

  it('stops it before the tool runs', async () => {
    const ran = jest.fn(() => 'x');
    const agent = make([call('c1', 'pay'), 'Done.'], { tools: [tool({ name: 'pay', description: 'x', execute: ran })] });
    const append = jest.spyOn(RunJournal.prototype, 'append').mockRejectedValue(new Error('database or disk is full'));
    await expect(agent.start('Go')).rejects.toThrow(
      `Agent Shop: the journal ${journalPath} could not be written, so the tool "pay" was not run. database or disk is full`);
    append.mockRestore();
    const { append: write } = RunJournal.prototype;
    const second = jest.spyOn(RunJournal.prototype, 'append').mockImplementation(function (this: RunJournal, event, added) {
      return ([event].flat()[0] as JournalEvent).kind === 'tool_call' ? Promise.reject(new Error('disk full')) : write.call(this, event, added);
    });
    const other = make([call('c1', 'pay'), 'Done.'], { tools: [tool({ name: 'pay', description: 'x', execute: ran })], retry: { maxRetries: 2, baseDelay: 0.001 } });
    await expect(other.start('Go')).rejects.toThrow('so the tool "pay" was not run. disk full');
    second.mockRestore();
    expect(ran).not.toHaveBeenCalled();
    expect(await status(other)).toBe('running');
  });

  it('and does not ask again, whatever `shouldRetry` says', async () => {
    const append = jest.spyOn(RunJournal.prototype, 'append').mockRejectedValueOnce(new Error('fetch failed'));
    const model = mockModel([call('call_0', 'add', { a: 1, b: 1 }), call('call_0', 'add', { a: 1, b: 1 }), 'Two.']);
    const agent = make([], { tools: [add], llm: { model, fallbackModels: ['gpt-4o-mini'] }, retry: { maxRetries: 2, baseDelay: 0.001, shouldRetry: () => true } });
    await expect(agent.start('Go')).rejects.toMatchObject({ code: 'JOURNAL_NOT_WRITTEN' });
    append.mockRestore();
    expect(model.requests).toHaveLength(1);
  });

  it('stops it after a tool whose result it could not keep', async () => {
    const { append: write } = RunJournal.prototype;
    const spy = jest.spyOn(RunJournal.prototype, 'append').mockImplementation(function (this: RunJournal, event, added) {
      return ([event].flat()[0] as JournalEvent).kind === 'tool_result' ? Promise.reject(new Error('disk full')) : write.call(this, event, added);
    });
    const agent = make([call('c1', 'add', { a: 1, b: 1 }), 'Done.'], { tools: [add] });
    await expect(agent.start('Go')).rejects.toThrow(/a tool has ended whose result is not on the disk\. disk full/);
    spy.mockRestore();
    expect((await journal.events(agent.lastDurableRunId!)).map(({ kind }) => kind)).toEqual(['model_decision', 'tool_call']);
  });

  it('stops it when another program writes the same run', async () => {
    const agent = make([call('c1', 'pay'), 'Done.'], { tools: [tool({ name: 'pay', description: 'x', execute: () => 'x' })],
      hooks: { pre_tool_call: async () => { await journal.append({ runId: agent.lastDurableRunId!, seq: 0, kind: 'tool_call', payload: {} }); } } });
    await expect(agent.start('Go')).rejects.toThrow('so the tool "pay" was not run. another program is writing this run');
  });
});

it('says where it does not work', () => {
  expect(() => make(['x'], { backend: { execute: async () => 'x' } })).toThrow('durable does not work with');
  (globalThis as any).document = {};
  try {
    expect(() => make(['x'])).toThrow('durable needs Node.js: it writes a file.');
    expect(() => make(['x'], { durable: false })).not.toThrow();
  } finally {
    delete (globalThis as any).document;
  }
});

it('loads nothing for an agent without it', async () => {
  const programs = childPrograms();
  try {
    const { out, err, code } = await programs.start(`
      const { Agent } = sdk('agent/simple');
      const { mockModel, toolCall } = sdk('testing');
      const loaded = () => Object.keys(require.cache).map((file) => file.replace(/.*src./, '')).filter((file) => /durable|runtime.(journal|run-claim)|sqlite/.test(file)).sort();
      function add() { return 'x'; }
      const make = (more) => new Agent({ instructions: 'x', llm: mockModel([toolCall('add'), 'ok']), tools: [add], verbose: false, ...more });
      (async () => {
        await make({}).run('Go');
        console.log(JSON.stringify(loaded()));
        // An ES module has to load the class with \`import 'praisonai'\`, but not the rest.
        sdk('runtime/journal');
        console.log(JSON.stringify(loaded()));
        await make({ durable: true, journalPath: process.env.FILE }).run('Go');
        console.log(JSON.stringify(loaded()));
      })();`, { FILE: journalPath }).ended;
    expect({ code, err }).toEqual({ code: 0, err: '' });
    const [without, named, withIt] = out.trim().split('\n').map((line) => JSON.parse(line));
    expect(without).toEqual([]);
    expect(named).toEqual(['runtime/journal.js']);
    expect(withIt).toEqual(expect.arrayContaining(['agent/loop/durable.js', 'runtime/journal.js', 'runtime/run-claim.js']));
  } finally {
    await programs.close();
  }
}, 20_000);

describe('the answer in the journal', () => {
  const meta = async (agent: Agent) => (await journal.runMeta(agent.lastDurableRunId!))!;

  it.each(['length', 'content_filter', 'error'] as const)('says that the model stopped early: %s', async (finishReason) => {
    const agent = make([{ text: 'Once upon', finishReason }], { outputContinuation: false });
    const { stopReason } = await agent.run('Tell', { returnOutcome: true });
    expect(stopReason).not.toBe('completed');
    expect(await meta(agent)).toMatchObject({ status: 'succeeded', answer: 'Once upon', metadata: { stop_reason: stopReason } });
    const whole = make(['The end.']);
    await whole.start('Tell');
    expect((await meta(whole)).metadata).not.toHaveProperty('stop_reason');
  });

  it('keeps a text that looks like a number a text', async () => {
    const { TypedOutput } = await import('../../../src/agent/loop/typed-output');
    const typed = new TypedOutput({ type: ['string', 'number'] });
    await typed.check('123', true);
    expect([await typed.read('123'), await typed.readJson('123')]).toEqual(['123', '123']);
    await typed.check('124');
    expect(await typed.readJson('124')).toBe(124);
  });

  it('belongs to no run when it comes from the cache', async () => {
    const agent = make(['one', 'two'], { cache: true });
    await agent.chat('Go');
    expect(agent.lastDurableRunId).toEqual(expect.any(String));
    expect(await agent.chat('Go')).toBe('one');
    expect(agent.lastDurableRunId).toBeUndefined();
  });
});
