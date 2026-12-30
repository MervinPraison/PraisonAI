/** `pause()`: a flow waits for an answer, and `flow.answer()` goes on in any process. */
import { spawn, type ChildProcess } from 'child_process';
import fs from 'fs';
import os from 'os';
import path from 'path';
import { z } from 'zod';
import { runCli } from '../../helpers/run-cli';
import { Agent, AgentFlow, FileStepCache, If, Include, InMemoryStepCache, Loop, Parallel, Repeat, Route, Task, pause, setRecipeResolver, type FlowEvent, type FlowStep, type StepCacheProtocol } from '../../../src';
import { toUIMessageStreamResponse } from '../../../src/ai/ui-message';
import { db } from '../../../src/db';
import { mockModel } from '../../../src/testing';
import { Logger } from '../../../src/utils/logger';
import { YAMLWorkflowParser } from '../../../src/workflows/yaml-parser';

let folder: string;
let file: string;
let ran: string[];
beforeEach(() => {
  ran = [];
  folder = fs.mkdtempSync(path.join(os.tmpdir(), 'praison-pause-'));
  file = path.join(folder, 'run.json');
});
const children: ChildProcess[] = [];
afterEach(() => children.splice(0).forEach((child) => child.kill('SIGKILL')));
afterEach(() => fs.rmSync(folder, { recursive: true, force: true }));

/** A step that notes that it ran, and with what. */
const step = (name: string, execute: (input: any, context: any) => any = (input) => `${name}(${text(input)})`) =>
  new Task({ name, execute: (input, context) => { ran.push(name); return execute(input, context); } });
const text = (value: unknown) => (typeof value === 'string' ? value : JSON.stringify(value));
/** What ran since the last call. */
const took = () => ran.splice(0);
const answerOf = z.object({ ok: z.boolean(), note: z.string().optional() });
const check = (more: object = {}) => pause({ name: 'check', message: (input) => `Send this?\n${text(input)}`, output: answerOf, ...more });
/** A flow as a new program makes it: only the file is the same. */
const flowOf = (steps: FlowStep[], cache: StepCacheProtocol | true = new FileStepCache(file), more: object = {}) =>
  new AgentFlow({ name: 'f', steps, cache, ...more });
const saved = () => fs.readFileSync(file, 'utf8');

const source = (name: string) => JSON.stringify(path.resolve(__dirname, '../../../src', name));
const start = (program: string) => {
  const child = spawn(process.execPath, ['-r', 'ts-node/register/transpile-only', '-e', program], { stdio: ['pipe', 'pipe', 'inherit'] });
  children.push(child);
  let said = '';
  const waiting: Array<() => void> = [];
  child.stdout.on('data', (data) => { said += data; waiting.forEach((look) => look()); });
  return {
    child,
    said: () => said,
    until: (part: string) => new Promise<void>((resolve, reject) => {
      child.on('close', () => reject(new Error(`It ended before it said ${part}: ${said}`)));
      const look = () => { if (said.includes(part)) resolve(); };
      waiting.push(look);
      look();
    }),
    ended: new Promise<number | string | null>((resolve) => child.on('close', (code, signal) => resolve(code ?? signal))),
  };
};

describe('in several processes', () => {
  /** The flow of an agent without a name, a pause and a last step, then `then`. */
  const program = (then: string) => `
    const { AgentFlow, Task, pause } = require(${source('workflows/index.ts')});
    const { FileStepCache } = require(${source('workflows/file-step-cache.ts')});
    const { Agent } = require(${source('agent/simple.ts')});
    const { mockModel } = require(${source('testing.ts')});
    const { z } = require('zod');
    const say = (text) => process.stdout.write(text + ';');
    const draft = new Agent({ instructions: 'Draft it.', verbose: false, llm: mockModel(() => { say('draft'); return 'Dear Ada'; }) });
    const send = new Task({ name: 'send', execute: (input, context) => { say('send'); return { sent: input.ok }; } });
    const check = pause({ name: 'check', message: (input) => 'Send this? ' + input, output: z.object({ ok: z.boolean() }) });
    const flow = new AgentFlow({ name: 'invoice', cache: new FileStepCache(${JSON.stringify(file)}), steps: [draft, check, send] });
    const show = ({ output, paused, results }) => say(JSON.stringify({ output, paused: paused && [paused.step, paused.message], steps: results.length }));
    ${then}`;

  it('the step before the pause runs once and the step after it once', async () => {
    const first = start(program("flow.start('invoice 42').then(show);"));
    expect(await first.ended).toBe(0);
    expect(first.said()).toBe('draft;{"paused":["check","Send this? Dear Ada"],"steps":1};');

    const second = start(program("flow.answer({ ok: true }, 'invoice 42').then(show);"));
    expect(await second.ended).toBe(0);
    expect(second.said()).toBe('send;{"output":{"sent":true},"steps":3};');

    const third = start(program("flow.answer({ ok: false }, 'invoice 42').then(show, (error) => say(error.message));"));
    expect(await third.ended).toBe(0);
    expect(third.said()).toBe('The pause "check" was answered already. If the flow stopped after it, call run() to go on.;');
  }, 60_000);

  it('of answers that are given at the same moment one counts', async () => {
    await start(program("flow.start('invoice 42').then(show);")).ended;
    const answers = [true, false, true].map((ok) => start(program(`
      say('ready');
      process.stdin.once('data', () => flow.answer({ ok: ${ok} }, 'invoice 42').then(show, (error) => say(error.message)).then(() => process.exit(0)));`)));
    await Promise.all(answers.map(({ until }) => until('ready;')));
    for (const { child } of answers) child.stdin.write('go');
    expect(await Promise.all(answers.map(({ ended }) => ended))).toEqual([0, 0, 0]);
    const said = answers.map((one) => one.said()).join('');
    expect(said).not.toContain('draft;');
    expect(said.split('send;')).toHaveLength(2);
    expect(said.split('was answered already')).toHaveLength(3);
  }, 60_000);

  it('a process that is killed after the answer was kept: run() goes on', async () => {
    await start(program("flow.start('invoice 42').then(show);")).ended;
    const killed = start(program(`
      // The process dies in the middle of the last step, which is the same step for the cache.
      FileStepCache.prototype.set = async () => { say('at work'); setInterval(() => {}, 1e6); return new Promise(() => {}); };
      flow.answer({ ok: true }, 'invoice 42').then(show);`));
    await killed.until('at work;');
    killed.child.kill('SIGKILL');
    await killed.ended;
    const next = start(program("flow.run('invoice 42').then(show);"));
    expect(await next.ended).toBe(0);
    expect(next.said()).toBe('send;{"output":{"sent":true},"steps":3};');
  }, 60_000);
});

it('ends with `paused`, and answer() gives the data to the next step and to the context', async () => {
  const steps = [step('draft'), check(), step('send', (input, context) => [input, context.get('check'), context.get('draft')])];
  const first = await flowOf(steps).run('x');
  expect(first).toEqual({
    output: undefined, context: expect.anything(), results: [expect.objectContaining({ stepName: 'draft', status: 'completed' })],
    paused: { step: 'check', message: 'Send this?\ndraft(x)', id: expect.stringMatching(/^[0-9a-f]{32}$/) },
  });
  const again = await flowOf(steps).run('x');
  expect(again.paused).toEqual(first.paused);
  expect(took()).toEqual(['draft']);

  const done = await flowOf(steps).answer({ ok: true, other: 1 }, 'x', { pauseId: first.paused!.id });
  // The schema leaves out what it does not know.
  expect(done.output).toEqual([{ ok: true }, { ok: true }, 'draft(x)']);
  expect('paused' in done).toBe(false);
  expect(done.results.map(({ stepName, status, cached }) => [stepName, status, cached])).toEqual([
    ['draft', 'completed', true], ['check', 'completed', undefined], ['send', 'completed', undefined],
  ]);
  expect(took()).toEqual(['send']);
  expect((await flowOf(steps).run('x')).results.every(({ cached }) => cached)).toBe(true);
  expect(took()).toEqual([]);
});

describe('what answer() refuses is not kept', () => {
  const steps = () => [step('draft'), check(), step('send')];

  it.each([
    [{ ok: 'yes' }, 'The answer does not fit the pause "check": '], [undefined, 'The answer does not fit the pause "check": '],
    [{ ok: true, note: new Date(0) }, 'the answer.note is a Date'], [new Map(), 'the answer is a Map'],
  ])('data that does not fit: %p', async (data, message) => {
    await flowOf(steps()).run('x');
    const before = saved();
    await expect(flowOf(steps()).answer(data, 'x')).rejects.toThrow(message);
    expect(saved()).toBe(before);
    expect(took()).toEqual(['draft']);
    expect((await flowOf(steps()).answer({ ok: true }, 'x')).output).toBe('send({"ok":true})');
  });

  it('null for a field that has no null, also when the field has a default', async () => {
    const steps = () => [pause({ name: 'check', output: z.object({ ok: z.boolean().default(true), note: z.string().nullable() }) }), step('send')];
    await flowOf(steps()).run('x');
    await expect(flowOf(steps()).answer({ ok: null, note: null }, 'x')).rejects.toThrow('The answer does not fit the pause "check": ok: ');
    expect(took()).toEqual([]);
    expect((await flowOf(steps()).answer({ note: null }, 'x')).output).toBe('send({"ok":true,"note":null})');
  });

  it('with another input or other variables, before a step runs', async () => {
    await flowOf(steps()).run('x', { variables: { who: 'Ada' } });
    took();
    const before = saved();
    for (const [input, options] of [['y', { variables: { who: 'Ada' } }], ['x', {}]] as const) {
      await expect(flowOf(steps()).answer({ ok: true }, input, options)).rejects.toThrow('Flow f does not wait for an answer with this input, these variables');
    }
    expect(took()).toEqual([]);
    expect(saved()).toBe(before);
  });

  it('when a step before the pause has changed: the new question has to be seen first', async () => {
    const first = await flowOf(steps()).run('x');
    const changed = () => [new Task({ name: 'draft', execute: (input) => { ran.push('better'); return `better(${input})`; } }), check(), step('send')];
    // Also the second time: nobody was shown the new question.
    for (let i = 0; i < 2; i++) await expect(flowOf(changed()).answer({ ok: true }, 'x')).rejects.toThrow('The answer was not used: flow f no longer comes to the pause "check" as it was asked');
    expect(took()).toEqual(['draft', 'better']);
    const { paused } = await flowOf(changed()).run('x');
    expect(paused!.message).toBe('Send this?\nbetter(x)');
    expect(paused!.id).not.toBe(first.paused!.id);
    expect((await flowOf(changed()).answer({ ok: true }, 'x')).output).toBe('send({"ok":true})');
    expect(took()).toEqual(['send']);
  });

  it('when the question itself has changed', async () => {
    await flowOf([check()]).run('x');
    await expect(flowOf([check({ output: z.object({ ok: z.boolean(), by: z.string().optional() }) })]).answer({ ok: true }, 'x')).rejects.toThrow('was not used');
    await flowOf([check()]).run('x');
    await expect(flowOf([check({ message: 'Shred this?' })]).answer({ ok: true }, 'x')).rejects.toThrow('was not used');
  });

  it('a late or second answer that would count for the next pause', async () => {
    const two = () => [check(), step('between'), pause({ name: 'sure' }), step('send')];
    const first = await flowOf(two()).run('x');
    const { paused } = await flowOf(two()).answer({ ok: true }, 'x', { pauseId: first.paused!.id });
    expect(paused).toMatchObject({ step: 'sure', message: 'between({"ok":true})' });
    await expect(flowOf(two()).answer({ ok: true }, 'x', { pauseId: first.paused!.id })).rejects.toThrow(`The pause "${first.paused!.id}" was answered already`);
    await expect(flowOf(two()).answer({ ok: true }, 'x', { pauseId: 'other' })).rejects.toThrow('The answer is for another pause: flow f waits at "sure".');
    expect((await flowOf(two()).answer('yes', 'x', { pauseId: paused!.id })).output).toBe('send(yes)');
    expect(took()).toEqual(['between', 'send']);
  });

  it('when the cache cannot be written, or the run is cancelled', async () => {
    const cache = new InMemoryStepCache();
    const flow = flowOf(steps(), cache);
    await flow.run('x');
    const full = jest.spyOn(cache, 'add').mockImplementation(() => { throw new Error('ENOSPC'); });
    await expect(flow.answer({ ok: true }, 'x')).rejects.toThrow('ENOSPC');
    full.mockRestore();
    await expect(flow.answer({ ok: true }, 'x', { signal: AbortSignal.abort() })).rejects.toThrow();
    expect(took()).toEqual(['draft']);
    expect((await flow.answer({ ok: true }, 'x')).output).toBe('send({"ok":true})');
  });
});

it('a run whose pause cannot be kept fails, as nobody could answer it', async () => {
  const cache = { get: () => undefined, set: () => { throw new Error('ENOSPC'); } };
  const warned = jest.spyOn(Logger, 'warnAlways').mockResolvedValue(undefined);
  await expect(flowOf([step('draft'), check()], cache).run('x')).rejects.toThrow('ENOSPC');
  warned.mockRestore();
});

it('an answer that comes in while another one starts does not run the steps after the pause', async () => {
  const cache = new InMemoryStepCache();
  const steps = () => [step('draft'), check(), step('send')];
  await flowOf(steps(), cache).run('x');
  const { paused } = await flowOf(steps(), cache).run('x');
  const { get } = cache;
  // The other one is kept right after this one was told that the flow waits.
  cache.get = function (key) {
    const found = get.call(this, key);
    if (key === paused!.id) this.add(key, { output: { ok: false }, variables: {} });
    return found;
  };
  await expect(flowOf(steps(), cache).answer({ ok: true }, 'x')).rejects.toThrow('The pause "check" was answered already.');
  // Also with a cache of one's own that has only get() and set().
  const kept = new Map(), own = { get: (key: string) => kept.get(key), set: (key: string, value: any) => { kept.set(key, value); } };
  await flowOf(steps(), own).run('x');
  await flowOf(steps(), own).answer({ ok: true }, 'x');
  await expect(flowOf(steps(), own).answer({ ok: true }, 'x')).rejects.toThrow('was answered already');
  expect(took()).toEqual(['draft', 'draft', 'send']);
});

it('a run that began before the answer and ends after it does not put the old question back', async () => {
  const cache = new InMemoryStepCache();
  let work: Promise<void> | undefined;
  let atWork = () => {};
  // Not kept, as it fails, so every run does it.
  const slow = new Task({ name: 'slow', onError: 'skip', execute: async () => { atWork(); await work; throw new Error('no'); } });
  const flow = () => flowOf([new Parallel([new If('true', [pause({ name: 'one' }), pause({ name: 'two' })]), slow])], cache);
  await flow().run('x');
  let end!: () => void;
  const started = new Promise<void>((resolve) => { atWork = resolve; });
  work = new Promise((resolve) => { end = resolve; });
  const old = flow().run('x');
  await started;
  work = undefined;
  const { paused } = await flow().answer(1, 'x');
  end();
  expect((await old).paused!.step).toBe('one');
  expect((await flow().answer(2, 'x', { pauseId: paused!.id })).paused).toBeUndefined();
});

it.each([[undefined], [null], [''], [0], ['text'], [[1, { a: null }]]])('without `output` takes %p', async (data) => {
  const seen: unknown[] = [];
  const steps = () => [pause({ name: 'wait' }), step('next', (input) => { seen.push(input); return 'done'; })];
  await flowOf(steps()).run('x');
  await flowOf(steps()).answer(data, 'x');
  await flowOf([...steps(), step('later')]).run('x');
  expect(seen).toEqual([data]);
});

it('a JSON Schema is checked, and a schema that makes something else of the data does so in every run', async () => {
  const schema = { type: 'object', properties: { ok: { type: 'boolean' } }, required: ['ok'], additionalProperties: false };
  await flowOf([check({ output: schema })]).run('x');
  await expect(flowOf([check({ output: schema })]).answer({ ok: 1 }, 'x')).rejects.toThrow('does not fit');
  const seen: unknown[] = [];
  const steps = () => [pause({ name: 'when', output: z.object({ at: z.coerce.date(), tone: z.string().default('kind') }) }), (input: any) => { seen.push(input); if (seen.length === 1) throw new Error('no'); }];
  await flowOf(steps()).run('y');
  await flowOf(steps()).answer({ at: '2026-01-02T00:00:00.000Z' }, 'y');
  await flowOf(steps()).run('y');
  expect(seen).toEqual(Array(2).fill({ at: new Date(Date.UTC(2026, 0, 2)), tone: 'kind' }));
});

it('what the next step does to the answer does not change what is kept', async () => {
  const flow = flowOf([pause({ name: 'wait' }), step('next', (input) => { input.push(2); if (ran.length < 2) throw new Error('no'); return input; })], true);
  await flow.run('x');
  expect((await flow.answer([1], 'x')).output).toBeUndefined();
  expect((await flow.run('x')).output).toEqual([1, 2]);
});

describe('inside', () => {
  /** Answer until the flow has ended. Each message was asked once. */
  const through = async (steps: () => FlowStep[], data: (message: string, n: number) => unknown = () => ({ ok: true }), more: object = {}) => {
    const asked: string[] = [];
    let run = await flowOf(steps(), undefined, more).run('x');
    while (run.paused) {
      asked.push(run.paused.message);
      if (asked.length > 10) throw new Error('without an end');
      run = await flowOf(steps(), undefined, more).answer(data(run.paused.message, asked.length), 'x', { pauseId: run.paused.id });
    }
    return { asked, output: run.output, ran: took() };
  };

  it('a route and an if', async () => {
    const steps = () => [
      step('kind', () => 'refund'), new Route({ refund: [check(), step('pay')], other: [step('no')] }),
      new If('{{check.ok}} == true', [step('yes')], [step('never')]),
    ];
    expect(await through(steps)).toEqual({ asked: ['Send this?\nrefund'], output: 'yes(pay({"ok":true}))', ran: ['kind', 'pay', 'yes'] });
  });

  it.each([[false], [true]])('a loop, with parallel: %p: each round has its own answer', async (parallel) => {
    const steps = () => [
      new Loop([step('draft'), check(), step('send', (input, context) => `${context.metadata.item}: ${input.note}`)], { over: 'items', parallel }), step('end'),
    ];
    const { asked, output, ran } = await through(steps, (message, n) => ({ ok: true, note: `${message.at(-2)}${n}` }), { variables: { items: ['a', 'b', 'c'] } });
    expect(asked).toEqual(['a', 'b', 'c'].map((item) => `Send this?\ndraft(${item})`));
    expect(output).toBe('end(a: a1\n---\nb: b2\n---\nc: c3)');
    expect(ran.sort()).toEqual(['draft', 'draft', 'draft', 'end', 'send', 'send', 'send']);
  });

  it('a loop that goes on after errors still waits', async () => {
    const steps = () => [new Loop([check(), step('send', (input, context) => { if (context.metadata.item === 'a') throw new Error('no'); return 'sent'; })], { over: 'items', continueOnError: true })];
    const { asked, output } = await through(steps, undefined, { variables: { items: ['a', 'b'] } });
    expect(asked).toEqual(['Send this?\na', 'Send this?\nb']);
    expect(output).toBe('sent');
  });

  it.each([[false], [true]])('a loop in rounds that run at the same time, with an included flow: %p: the answer goes to the round that asked', async (included) => {
    let last!: () => void;
    const bobHasLoaded = new Promise<void>((resolve) => { last = resolve; });
    // The inner loop hides the customer, so both ask the same. The first time Bob asks first, later Ada.
    const load = new Task({ name: 'load', execute: async (customer) => { if (customer === 'Ada') await bobHasLoaded; else setImmediate(last); return 'loaded'; } });
    const checks = () => new Loop(pause({ name: 'check' }), { over: 'checks' });
    const steps = () => [new Loop([
      load, included ? new Include(null, new AgentFlow({ name: 'inner', steps: [checks()] })) : checks(), step('send', (input, context) => `${context.metadata.item}: ${input}`),
    ], { over: 'customers', parallel: true })];
    const { output } = await through(steps, (_message, n) => `answer ${n}`, { variables: { customers: ['Ada', 'Bob'], checks: ['legal'] } });
    expect(output).toBe('Ada: answer 1\n---\nBob: answer 2');
  });

  it('a repeat: each round asks anew', async () => {
    const steps = () => [new Repeat([step('draft', () => 'same'), check()], { until: ({ lastResult }) => String(lastResult).includes('true'), maxIterations: 5 })];
    const { asked, output, ran } = await through(steps, (_message, n) => ({ ok: n === 3 }));
    expect(asked).toHaveLength(3);
    expect(output).toEqual({ ok: true });
    expect(ran).toEqual(['draft', 'draft', 'draft']);
  });

  it('parallel branches: the others finish first, and two pauses are asked one after the other', async () => {
    const steps = () => [new Parallel([[pause({ name: 'one', message: 'One?' }), step('a')], step('b'), pause({ name: 'two', message: 'Two?' })].map((branch) => (
      Array.isArray(branch) ? new If('true', branch) : branch)) as FlowStep[]), step('end')];
    const first = await flowOf(steps()).run('x');
    expect(first.results.map(({ stepName }) => stepName)).toEqual(['b']);
    expect(took()).toEqual(['b']);
    expect(await through(steps, (message) => message)).toEqual({ asked: ['One?', 'Two?'], output: 'end(a(One?)\n---\nb(x)\n---\nTwo?)', ran: ['a', 'end'] });
  });

  it('a branch in which something was skipped before the pause', async () => {
    const skipped = new Task({ name: 'skipped', onError: 'skip', execute: () => { throw new Error('no'); } });
    const steps = () => [new Parallel([new If('true', [skipped, check(), step('send')]), step('b')]), step('end')];
    expect(await through(steps)).toEqual({ asked: ['Send this?\nx'], output: 'end(b(x))', ran: ['b', 'send', 'end'] });
  });

  it('parallel branches of which one fails: the flow fails', async () => {
    const steps = () => [new Parallel([check(), step('bad', () => { throw new Error('no'); })]), step('end')];
    const run = await flowOf(steps()).run('x');
    expect(run.paused).toBeUndefined();
    expect(run.results.map(({ status }) => status)).toEqual(['failed']);
  });

  it.each([['a flow without a cache of its own', undefined], ['a flow with one', true as const]])('%s that is included', async (_, own) => {
    const inner = () => new AgentFlow({ name: 'inner', cache: own, steps: [step('draft'), check(), step('send')] });
    const steps = () => [step('one'), new Include(null, inner()), step('end')];
    const { asked, output, ran } = await through(steps);
    expect(asked).toEqual(['Send this?\ndraft(one(x))']);
    expect(output).toBe('end(send({"ok":true}))');
    expect(ran.filter((name) => name !== 'draft')).toEqual(['one', 'send', 'end']);
  });

  it('an included flow with `cache: true` that is made anew: its steps before the pause are in the cache around it', async () => {
    let drafts = 0;
    const inner = () => new AgentFlow({ name: 'inner', cache: true, steps: [step('draft', () => `draft ${++drafts}`), check(), step('send')] });
    const steps = () => [new Repeat([new Include(null, inner())], { maxIterations: 2 })];
    expect(await through(steps)).toEqual({ asked: ['Send this?\ndraft 1', 'Send this?\ndraft 2'], output: 'send({"ok":true})', ran: ['draft', 'send', 'draft', 'send'] });
  });

  it('a recipe that is only known when the flow runs', async () => {
    setRecipeResolver(() => new AgentFlow({ name: 'inner', steps: [check(), step('send')] }));
    try {
      expect(await through(() => [new Include('review'), step('end')])).toMatchObject({ asked: ['Send this?\nx'], ran: ['send', 'end'] });
      await expect(new AgentFlow({ steps: [step('one'), new Include('review')] }).run('x')).rejects.toThrow('A flow with pause() needs a cache');
    } finally {
      setRecipeResolver(null);
    }
  });
});

it('says that a run in a `db` cannot wait, before a step runs when it can know', async () => {
  const runs = { db: db('sqlite::memory:'), runId: 'r1' };
  await expect(flowOf([step('one'), check()]).run('x', runs)).rejects.toThrow('keeps its run in its `cache`, not in a `db`');
  expect(took()).toEqual([]);
  await expect(flowOf([step('one'), check()]).answer({ ok: true }, undefined, { db: runs.db, resume: 'r1' })).rejects.toThrow('not in a `db`');
  // Only the flow that is included waits.
  setRecipeResolver(() => new AgentFlow({ name: 'inner', steps: [check()] }));
  await expect(flowOf([step('one'), new Include('inner')], new InMemoryStepCache()).run('x', { ...runs, runId: 'r2' })).rejects.toThrow('not in a `db`');
  setRecipeResolver(null);
  expect(took()).toEqual(['one']);
});

it('a variable that a step changed in place is what it was when the same flow goes on', async () => {
  const notes: string[] = [];
  const add = step('add', (_input, context) => { context.get('notes').push('one'); return 'added'; });
  const flow = flowOf([add, pause({ name: 'check' }), step('send', (_input, context) => context.get('notes'))], true, { variables: { notes } });
  expect((await flow.run('x')).context.metadata.notes).toEqual(['one']);
  expect((await flow.answer('yes', 'x')).output).toEqual(['one']);
  expect(took()).toEqual(['add', 'send']);
  expect(notes).toEqual([]);
});

it('a repeat does not wait again after a round that comes from the cache', async () => {
  const steps = () => [new Repeat(step('poll', () => 'none'), { maxIterations: 3, delayMs: 7 }), pause({ name: 'check' })];
  const waits = () => timer.mock.calls.filter(([, ms]) => ms === 7).length;
  const timer = jest.spyOn(globalThis, 'setTimeout');
  try {
    await flowOf(steps()).run('x');
    expect(waits()).toBe(2);
    await flowOf(steps()).answer('yes', 'x');
    expect(waits()).toBe(2);
  } finally {
    timer.mockRestore();
  }
});

it('an agent knows after the pause what it said before it', async () => {
  const asked: string[][] = [];
  const steps = () => {
    const writer = new Agent({ instructions: 'Write.', verbose: false, llm: mockModel(Array(3).fill(({ messages }: any) => {
      asked.push(messages.filter(({ role }: any) => role !== 'system').map(({ content }: any) => content));
      return `text ${asked.length}`;
    })) });
    return [writer, pause({ name: 'check' }), writer];
  };
  const { paused } = await flowOf(steps()).run('x');
  expect(paused!.message).toBe('text 1');
  await flowOf(steps()).answer('shorter', 'x');
  expect(asked.splice(0)).toEqual([['x'], ['x', 'text 1', 'shorter']]);
  // The same agent in the same program.
  const flow = flowOf(steps(), true);
  await flow.run('x');
  await flow.answer('shorter', 'x');
  expect(asked).toEqual([['x'], ['x', 'text 1', 'shorter']]);
});

it('streamEvents() ends with `paused`, hooks are told no end, and `answer` goes on', async () => {
  const told: string[] = [];
  const hooks = { onWorkflowStart: () => { told.push('start'); }, onWorkflowComplete: () => { told.push('complete'); }, onWorkflowError: () => { told.push('error'); } };
  const flow = flowOf([step('draft'), check(), step('send')], true, { hooks });
  const read = async (options?: object) => {
    const events: FlowEvent[] = [];
    for await (const event of flow.streamEvents('x', options)) events.push(event);
    return events;
  };
  const paused = { step: 'check', message: 'Send this?\ndraft(x)', id: expect.any(String) };
  const first = await read();
  expect(first.map(({ type }) => type)).toEqual(['step_start', 'step_finish', 'paused']);
  expect(first.at(-1)).toEqual({ type: 'paused', ...paused, result: { status: 'paused', output: undefined, results: [expect.anything()], paused } });
  expect(told).toEqual(['start']);
  expect((await read({ answer: { data: { ok: 1 } } })).at(-1)).toMatchObject({ type: 'error', result: { status: 'failed' } });
  const last = await read({ answer: { data: { ok: true } } });
  expect(last.filter(({ type }) => type === 'step_finish')).toMatchObject([{ step: 'draft', cached: true }, { step: 'check', output: { ok: true } }, { step: 'send' }]);
  expect(last.at(-1)).toMatchObject({ type: 'finish', text: 'send({"ok":true})' });
  expect(told).toEqual(['start', 'start', 'error', 'start', 'complete']);
});

it('a page with useChat is shown the question, and nothing of the results', async () => {
  const flow = flowOf([step('secret'), check({ message: 'Shall I send it?' })], true);
  const body = await toUIMessageStreamResponse(flow.streamEvents('x')).text();
  expect(body).toContain('"delta":"Shall I send it?"');
  expect(body).not.toContain('secret');
  expect(body).toMatch(/"type":"finish"\}\n\ndata: \[DONE\]/);
});

it('says what is missing', async () => {
  const run = (config: object) => new AgentFlow({ name: 'f', steps: [step('one'), check()], ...config }).run('x');
  await expect(run({})).rejects.toThrow('A flow with pause() needs a cache, or the steps before it run again');
  await expect(run({ steps: [step('one'), new If('true', [new Include(null, new AgentFlow({ steps: [check()] }))])] })).rejects.toThrow('needs a cache');
  expect(took()).toEqual([]);
  expect(() => pause({} as any)).toThrow('pause() needs a name.');
  expect(() => check({ output: { ok: z.boolean() } })).toThrow('The output of the pause "check" must be a zod schema');
  await expect(new AgentFlow({ name: 'f', cache: true, steps: [step('one')] }).answer(1, 'x')).rejects.toThrow('Flow f has no pause() to answer.');
});

it('variables that cannot be read stop only a flow that comes to a pause', async () => {
  const warned = jest.spyOn(Logger, 'warnAlways').mockResolvedValue(undefined);
  const variables = { client: { get secret() { throw new Error('locked'); } } };
  const inner = (...steps: FlowStep[]) => flowOf([new Include(null, new AgentFlow({ steps }))], true, { variables });
  expect((await inner(step('one')).run('x')).output).toBe('one(x)');
  const { paused, results } = await inner(check()).run('x');
  expect([paused, results[0].error!.message]).toEqual([undefined, 'its variable "client" cannot be read: locked']);
  await expect(inner(check()).answer(1, 'x')).rejects.toThrow('locked');
  warned.mockRestore();
});

it('a message that fails is a failed step', async () => {
  const { paused, results } = await flowOf([check({ message: () => { throw new Error('no text'); } })]).run('x');
  expect(paused).toBeUndefined();
  expect(results).toMatchObject([{ stepName: 'check', status: 'failed', error: { message: 'no text' } }]);
});

it('without a pause its file is not loaded, and toMermaid() draws a pause as a step', async () => {
  const loaded = jest.fn();
  await jest.isolateModulesAsync(async () => {
    jest.doMock('../../../src/workflows/pause', () => { loaded(); return {}; });
    const { AgentFlow: Flow } = await import('../../../src/workflows');
    await new Flow({ cache: true, steps: [() => 1] }).run('x');
  });
  jest.dontMock('../../../src/workflows/pause');
  expect(loaded).not.toHaveBeenCalled();
  expect(await flowOf([check()]).toMermaid()).toContain('["check"]');
});

describe('a YAML file', () => {
  const yaml = `
name: invoice
topic: 42
steps:
  - name: draft
    tool: draft
  - pause:
      name: check
      message: "Send this for {{input}}? {{previous_output}}"
      output: { ok: boolean }
  - if:
      condition: "{{check.ok}} == true"
      then:
        - name: send
          tool: send
`;
  const parse = (content: string, cache: StepCacheProtocol | undefined = new FileStepCache(file)) => {
    const parser = new YAMLWorkflowParser({ draft: () => { ran.push('draft'); return 'Dear Ada'; }, send: () => { ran.push('send'); return 'sent'; } });
    parser.cache = cache;
    return parser.parseString(content);
  };

  it('has a `pause:` step', async () => {
    const { paused } = await parse(yaml).run();
    expect(paused).toMatchObject({ step: 'check', message: 'Send this for 42? Dear Ada' });
    await expect(parse(yaml).answer({ ok: 'x' })).rejects.toThrow('does not fit');
    expect((await parse(yaml).answer({ ok: true })).output).toBe('sent');
    expect(took()).toEqual(['draft', 'send']);
  });

  it.each([['- pause: check', 'x'], ['- name: check\n    pause: { message: "Ok?" }', 'Ok?'], ['- name: check\n    pause:', 'x'], ['- name: check\n    pause: { name: check }', 'x']])('knows %j', async (written, message) => {
    expect((await parse(`steps:\n  ${written}\n`).run('x')).paused).toMatchObject({ step: 'check', message });
  });

  it('a pause without a name is refused', () => {
    expect(() => parse('steps:\n  - pause: { message: "Ok?" }\n')).toThrow('pause() needs a name.');
  });

  // Each of these would run without the question, or ask another one than is written.
  it.each([
    ['- agent: w\n    pause: check', 'agent'],
    ['- parallel:\n      - agent: w\n        pause: check', 'agent'],
    ['- loop: { over: items }\n    step: { agent: w, pause: check }', 'agent'],
    ['- repeat: { until: ok }\n    agent: w\n    pause: check', 'repeat'],
    ['- if: { condition: "1 == 1", then: [] }\n    pause: check', 'if'],
    ['- pause: { name: check, mesage: "Ok?" }', 'mesage'],
    ['- pause: { name: check }\n    output: { ok: boolean }', 'output'],
    ['- pause: check\n    condition: { a: 1 }', 'condition'],
    ['- name: check\n    pause: "Send this?"', 'name'],
    ['- name: check\n    pause: 30', '30'],
  ])('%j is refused, with the name of what is wrong', (written, wrong) => {
    const parser = new YAMLWorkflowParser();
    parser.registerAgent('w', { chat: async () => 'ran' } as any);
    expect(() => parser.parseString(`steps:\n  ${written}\n`)).toThrow(`'${wrong}'`);
  });

  it('a `condition:` decides whether it asks', async () => {
    expect((await parse('steps:\n  - pause: check\n    condition: "{{input}} == y"\n').run('x')).paused).toBeUndefined();
    expect((await parse('steps:\n  - pause: check\n    condition: "{{input}} == x"\n').run('x')).paused).toMatchObject({ step: 'check' });
  });

  it('praisonai-ts workflow asks, and goes on with --answer', async () => {
    const cwd = process.cwd();
    process.chdir(folder);
    try {
      fs.writeFileSync('flow.yaml', 'name: f\nsteps:\n  - pause: { name: check, message: "Send {{input}}?", output: { ok: boolean } }\n  - pause: { name: sure }\n');
      const without = await runCli('workflow', 'flow.yaml', 'tea');
      expect(without.code).not.toBe(0);
      expect(without.err + without.out).toContain('needs a cache');
      const first = await runCli('workflow', 'flow.yaml', 'tea', '--cache', 'run.json');
      expect(first.code).toBe(0);
      expect(first.out).toContain('Send tea?');
      expect(first.out).not.toContain('Workflow completed');
      const refused = await runCli('workflow', 'flow.yaml', 'tea', '--cache', 'run.json', '--answer', '{"ok":');
      expect(refused.err + refused.out).toContain('--answer is not valid JSON');
      const { json } = await runCli('workflow', 'flow.yaml', 'tea', '--cache', 'run.json', '--answer', '{"ok":true}', '--json');
      expect(json.data.results).toEqual({ check: { status: 'completed', output: { ok: true } }, sure: { status: 'paused', message: '{"ok":true}' } });
      // A program need not look for it among the steps.
      expect(json.data.paused).toEqual({ step: 'sure', message: '{"ok":true}', id: expect.any(String) });
      const done = await runCli('workflow', 'flow.yaml', 'tea', '--cache', 'run.json', '--answer', 'yes');
      expect(done.out).toContain('Workflow completed');
      expect((await runCli('workflow', 'flow.yaml', 'tea', '--cache', 'run.json', '--json')).json.data).not.toHaveProperty('paused');
      fs.writeFileSync('none.yaml', 'name: none\nsteps:\n  - if: { condition: "1 == 2", then: [] }\n');
      const nothing = await runCli('workflow', 'none.yaml', '--answer', 'yes');
      expect(nothing.err + nothing.out).toContain('Flow none has no pause() to answer.');
    } finally {
      process.chdir(cwd);
    }
  });

  it('praisonai-ts workflow keeps files with one name apart, and takes an answer for its pause only', async () => {
    const home = process.env.PRAISONAI_HOME;
    process.env.PRAISONAI_HOME = folder;
    try {
      const [one, two] = ['one.yaml', 'two.yaml'].map((name) => path.join(folder, name));
      for (const name of [one, two]) fs.writeFileSync(name, 'steps:\n  - pause: { name: check }\n  - pause: { name: sure }\n');
      const run = async (name: string, ...more: string[]) => (await runCli('workflow', name, 'tea', '--cache', '--json', ...more)).json;
      expect(JSON.stringify(await run(one, '--pause-id', 'x'))).toContain('--pause-id goes with --answer');
      expect(fs.existsSync(path.join(folder, 'runs'))).toBe(false); // nothing ran
      const { id } = (await run(one)).data.paused;
      expect(fs.existsSync(path.join(folder, 'runs'))).toBe(true);
      const next = await run(one, '--answer', 'null', '--pause-id', id);
      expect(next.data).toMatchObject({ results: { check: { status: 'completed', output: null } }, paused: { step: 'sure' } });
      expect(JSON.stringify(await run(one, '--answer', 'null', '--pause-id', id))).toContain('was answered already');
      expect((await run(two)).data.paused).toMatchObject({ step: 'check' });
    } finally {
      if (home === undefined) delete process.env.PRAISONAI_HOME;
      else process.env.PRAISONAI_HOME = home;
    }
  });
});
