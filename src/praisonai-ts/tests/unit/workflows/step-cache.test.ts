/** `new AgentFlow({ cache })`: a repeated run takes the steps that are done from the cache. */
import { z } from 'zod';
import { Agent, AgentFlow, If, Include, Loop, Parallel, Repeat, Route, Task, type FlowEvent } from '../../../src';
import { InMemoryStepCache, type StepCacheEntry, type StepCacheProtocol } from '../../../src/workflows/step-cache';
import { separateRun } from '../../../src/workflows/loop-scope';
import { createWorkflowFromYAML, YAMLWorkflowParser } from '../../../src/workflows/yaml-parser';
import { mockModel, toolCall } from '../../../src/testing';
import { MemoryDbAdapter } from '../../../src/db/memory-adapter';
import { Logger } from '../../../src/utils/logger';

let ran: string[];
let warned: jest.SpyInstance;
beforeEach(() => {
  ran = [];
  warned = jest.spyOn(Logger, 'warnAlways').mockResolvedValue(undefined);
});
afterEach(() => warned.mockRestore());

/** A step that notes that it ran. */
const step = (name: string, execute: (input: any, context: any) => any = (input) => `${name}(${input})`, more: object = {}) =>
  new Task({ name, execute: (input, context) => { ran.push(name); return execute(input, context); }, ...more });
/** What ran since the last call. */
const took = () => ran.splice(0);
const messages = () => warned.mock.calls.map(([message]) => message);

/** An agent whose model says `<name> <n>: <question>`, with the questions it was asked. */
function agent(name: string | undefined, more: object = {}, config: object = {}) {
  const asked: string[][] = [];
  const llm = mockModel(Array(20).fill((request: any) => {
    asked.push(request.messages.filter(({ role }: any) => role !== 'system').map(({ content }: any) => content));
    return `${name ?? 'unnamed'} ${asked.length}`;
  }), config);
  return Object.assign(new Agent({ name, instructions: 'Help.', llm, verbose: false, ...more } as any), { asked });
}

it('runs again only from the step that failed', async () => {
  let broken = true;
  const flow = new AgentFlow({
    cache: true,
    steps: [step('one'), step('two'), step('three', (input) => { if (broken) throw new Error('no'); return `three(${input})`; })],
  });
  expect((await flow.run('x')).output).toBeUndefined();
  broken = false;
  const { output, results } = await flow.run('x');
  expect(took()).toEqual(['one', 'two', 'three', 'three']);
  expect(output).toBe('three(two(one(x)))');
  expect(results.map(({ stepName, status, cached }) => [stepName, status, cached])).toEqual([
    ['one', 'completed', true], ['two', 'completed', true], ['three', 'completed', undefined],
  ]);
});

it('without `cache` every step runs, and the file of the cache is not loaded', async () => {
  const loaded = jest.fn();
  await jest.isolateModulesAsync(async () => {
    jest.doMock('../../../src/workflows/step-cache', () => { loaded(); return {}; });
    const { AgentFlow: Flow } = await import('../../../src/workflows');
    for (const cache of [undefined, false]) {
      const flow = new Flow({ cache, steps: [() => { ran.push('one'); return 1; }] });
      await flow.run('x');
      await flow.run('x');
      expect(took()).toEqual(['one', 'one']);
    }
  });
  jest.dontMock('../../../src/workflows/step-cache');
  expect(loaded).not.toHaveBeenCalled();
});

it.each([['a text'], [7], [{ get() {} }], [new Map().get]])('refuses %p', (cache) => {
  expect(() => new AgentFlow({ cache: cache as any })).toThrow('cache must be true, or an object with get() and set().');
});

describe('a step is another one with', () => {
  const store = () => new InMemoryStepCache();

  it('another input, or another variable', async () => {
    const flow = new AgentFlow({ cache: true, steps: [step('one'), step('two')] });
    await flow.run('x');
    await flow.run('y');
    await flow.run('x', { variables: { tone: 1 } });
    await flow.run('x', { variables: { tone: '1' } });
    expect(took()).toHaveLength(8);
    await flow.run('x', { variables: { tone: '1' } });
    expect(took()).toEqual([]);
  });

  it('another text, from that step on', async () => {
    const cache = store();
    const flow = (second: (input: string) => string) => new AgentFlow({
      cache, steps: [function one(input: string) { ran.push('one'); return input; }, second, function three(input: string) { ran.push('three'); return input; }],
    });
    await flow(function two(input) { ran.push('two'); return `${input}!`; }).run('x');
    await flow(function two(input) { ran.push('two'); return `${input}?`; }).run('x');
    expect(took()).toEqual(['one', 'two', 'three', 'two', 'three']);
  });

  it('another agent or task, but not with another generated name', async () => {
    const cache = store();
    const tool = (name: string) => ({ name, description: name, parameters: { type: 'object', properties: {} }, execute: () => 1 });
    const run = async (task: string, more: object = {}, config: object = {}) => {
      const writer = agent(undefined, more, config);
      await new AgentFlow({ cache, name: 'f' }).agent(writer as any, task).step('end', function end(input: any) { ran.push('end'); return input; }).run('x');
      return [writer.asked.length, took().length];
    };
    const task = 'Write a text of thirty letters and more about ';
    expect(await run(`${task}tea`)).toEqual([1, 1]);
    expect(await run(`${task}tea`)).toEqual([0, 0]);
    expect(await run(`${task}milk`)).toEqual([1, expect.any(Number)]);
    expect(await run(`${task}tea`, { instructions: 'Be brief.' })).toEqual([1, expect.any(Number)]);
    expect(await run(`${task}tea`, { tools: [tool('a')] })).toEqual([1, expect.any(Number)]);
    expect(await run(`${task}tea`, { tools: [tool('a'), tool('b')] })).toEqual([1, expect.any(Number)]);
    expect(await run(`${task}tea`, { tools: [tool('b'), tool('a')] })).toEqual([0, 0]);
    expect(await run(`${task}tea`, {}, { model: 'scripted/other' })).toEqual([1, expect.any(Number)]);
    const [short, long] = [(text: string) => text.length < 1e6, (text: string) => text.length > 0];
    expect(await run(`${task}tea`, { guardrails: short })).toEqual([1, expect.any(Number)]);
    expect(await run(`${task}tea`, { guardrails: short })).toEqual([0, 0]);
    expect(await run(`${task}tea`, { guardrails: long })).toEqual([1, expect.any(Number)]);
    expect(await run(`${task}tea`)).toEqual([0, 0]);
  });

  it('another agent to hand off to', async () => {
    const cache = store();
    const run = async (instructions: string) => {
      const writer = agent(undefined, { handoffs: [agent(undefined, { instructions })] });
      await new AgentFlow({ cache, steps: [writer] }).run('x');
      return writer.asked.length;
    };
    expect([await run('a'), await run('a'), await run('b')]).toEqual([1, 0, 1]);
  });

  it('values that JSON writes the same way', async () => {
    const flow = new AgentFlow({ cache: true, steps: [step('one')] });
    const values = [
      new Map([['a', 1]]), new Map([['a', 2]]), new Map([[1, 'a']]), new Map([['1', 'a']]), {}, [], null, NaN, new Set([1]), new Set(['1']),
      new Date(5), new Date(5).toISOString(), 5n, 5, '5', [undefined], [null], new Error('a'), new Error('b'), /a/, /b/, new URL('http://a'), new URL('http://b'),
      () => 1, () => 2, new Uint8Array([1]), [1],
    ];
    for (const value of values) await flow.run('x', { variables: { value } });
    expect(took()).toHaveLength(values.length);
    for (const value of values) await flow.run('x', { variables: { value } });
    expect(took()).toEqual([]);
  });

  it('not with another order of keys, nor with a value that refers to itself', async () => {
    const flow = new AgentFlow({ cache: true, steps: [step('one', () => 1)] });
    const loop = (): any => { const value: any = { a: 1 }; value.self = value; return value; };
    await flow.run({ a: 1, b: { c: 2, d: 3 } }, { variables: { m: new Map([['x', 1], ['y', 2]]), s: new Set(['p', 'q']), loop: loop(), u: undefined } });
    await flow.run({ b: { d: 3, c: 2 }, a: 1 }, { variables: { loop: loop(), s: new Set(['q', 'p']), m: new Map([['y', 2], ['x', 1]]) } });
    expect(took()).toEqual(['one']);
  });

  it('another place in the flow, also when name and text are the same', async () => {
    const times = (n: number) => new Task({ name: 'times', execute: (input: any) => { ran.push('times'); return input * n; } });
    const flow = new AgentFlow({ cache: true, steps: [new Parallel([times(2), times(3)])] });
    expect((await flow.run(5)).output).toBe('10\n---\n15');
    expect((await flow.run(5)).output).toBe('10\n---\n15');
    expect(took()).toHaveLength(2);
  });

  it('another turn: the same step, twice in one run, gives two answers, and the same two later', async () => {
    let n = 0;
    const draft = step('draft', () => `draft ${++n}`);
    const flow = new AgentFlow({ cache: true, steps: [new Parallel([draft, draft, draft])] });
    const { output } = await flow.run('x');
    expect(String(output).split('\n---\n').sort()).toEqual(['draft 1', 'draft 2', 'draft 3']);
    expect((await flow.run('x')).output).toBe(output);
    expect(took()).toHaveLength(3);
  });
});

it('a step that waits for something by going back to itself is not answered from this run', async () => {
  let n = 0;
  const poll = step('poll', () => (++n < 4 ? 'pending' : 'ready'), { routing: { branchCondition: (output: string) => (output === 'pending' ? 'poll' : null) } });
  const flow = new AgentFlow({ cache: true, steps: [poll, step('end')] });
  expect((await flow.run('x')).output).toBe('end(ready)');
  expect(took()).toHaveLength(5);
  expect((await flow.run('x')).output).toBe('end(ready)');
  expect(took()).toEqual([]);
});

describe('patterns', () => {
  it.each<[string, () => any[], number]>([
    ['route', () => [step('kind', () => 'billing'), new Route({ billing: [step('bill')], other: [step('other')] })], 2],
    ['if', () => [new If('{{n}} > 1', [step('high')], [step('low')])], 1],
    ['parallel', () => [new Parallel([step('a'), step('b'), step('c')]), step('d')], 4],
    ['loop', () => [new Loop(step('item'), { over: 'items' }), step('d')], 4],
    ['parallel loop', () => [new Loop(step('item'), { over: 'items', parallel: true }), step('d')], 4],
    ['repeat', () => [new Repeat(step('again'), { maxIterations: 3 }), step('d')], 4],
    ['include', () => [new Include(null, new AgentFlow({ name: 'inner', steps: [step('in'), new Include(null, new AgentFlow({ steps: [step('deep')] }))] })), step('d')], 3],
  ])('%s: the steps inside are kept, and the output is the same', async (_name, steps, count) => {
    const flow = new AgentFlow({ cache: true, steps: steps() });
    const variables = { items: ['p', 'q', 'r'], n: 2 };
    const first = await flow.run('x', { variables });
    expect(took()).toHaveLength(count);
    const again = await flow.run('x', { variables });
    expect(took()).toEqual([]);
    expect(again.output).toEqual(first.output);
    expect(again.context.metadata).toEqual(first.context.metadata);
    expect(again.results.map(({ stepName, output }) => [stepName, output])).toEqual(first.results.map(({ stepName, output }) => [stepName, output]));
  });

  it('a loop runs only the item that failed, and those after it', async () => {
    let broken = true;
    const item = step('item', (input) => { if (broken && input === 'q') throw new Error('no'); return input; });
    const flow = new AgentFlow({ cache: true, steps: [new Loop(item, { over: 'items' })] });
    const variables = { items: ['p', 'q', 'r'] };
    await flow.run('x', { variables });
    broken = false;
    took();
    expect((await flow.run('x', { variables })).output).toBe('p\n---\nq\n---\nr');
    expect(took()).toHaveLength(2);
  });

  it('two included flows with steps of the same name do not take each other\'s answers', async () => {
    const inner = (n: number) => new Include(null, new AgentFlow({ steps: [new Task({ name: 'add', execute: () => { ran.push('add'); return n; } })] }));
    const flow = new AgentFlow({ cache: true, steps: [new Parallel([inner(1), inner(2)])] });
    for (const _ of [1, 2]) expect((await flow.run('x')).output).toBe('1\n---\n2');
    expect(took()).toHaveLength(2);
  });

  it('an included flow with a cache of its own uses that one', async () => {
    const own = new InMemoryStepCache();
    const inner = new AgentFlow({ cache: own, steps: [step('in')] });
    await new AgentFlow({ cache: true, steps: [new Include(null, inner)] }).run('x');
    expect(own.size).toBe(1);
  });
});

describe('what a step did comes back with its answer', () => {
  it('variables it set, changed in place or deleted', async () => {
    let broken = true;
    const flow = new AgentFlow({
      cache: true,
      steps: [
        step('write', (_input, context) => {
          context.set('a', { deep: [1] });
          context.metadata.list.push('new');
          delete context.metadata.old;
          return 'done';
        }, { output: { outputVariable: 'answer', transform: (text: string) => text.toUpperCase() } }),
        step('read', (_input, { metadata }) => { if (broken) throw new Error('no'); return { ...metadata }; }),
      ],
    });
    const variables = () => ({ list: ['first'], old: 1, same: 's' });
    await flow.run('x', { variables: variables() });
    broken = false;
    took();
    const { output } = await flow.run('x', { variables: variables() });
    expect(took()).toEqual(['read']);
    expect(output).toEqual({ a: { deep: [1] }, list: ['first', 'new'], same: 's', answer: 'DONE' });
    (output as any).a.deep.push(2);
    expect((await flow.run('x', { variables: variables() })).output).toEqual({ a: { deep: [1] }, list: ['first', 'new'], same: 's', answer: 'DONE' });
  });

  it('a variable that a branch set to the value it had still wins', async () => {
    const flow = new AgentFlow({
      cache: true,
      steps: [new Parallel([step('a', (_i, c) => { c.set('v', 'changed'); }), step('b', (_i, c) => { c.set('v', 'old'); })]), step('end', (_i, c) => c.get('v'))],
    });
    for (const _ of [1, 2]) expect((await flow.run('x', { variables: { v: 'old' } })).output).toBe('old');
    expect(took()).toHaveLength(3);
  });

  it('the condition of a step is asked every time', async () => {
    let wanted = true;
    const flow = new AgentFlow({ cache: true, steps: [step('one', () => 1, { condition: () => wanted }), step('two', (input) => input)] });
    await flow.run('x');
    wanted = false;
    const { results } = await flow.run('x');
    expect(results.map(({ status }) => status)).toEqual(['skipped', 'completed']);
    wanted = true;
    took();
    expect((await flow.run('x')).output).toBe(1);
    expect(took()).toEqual([]);
  });

  it('a step that ends the flow ends it again', async () => {
    const flow = new AgentFlow({ cache: true, steps: [step('one', () => 'stop', { routing: { exitIf: (output: any) => output === 'stop' } }), step('two')] });
    for (const _ of [1, 2]) expect((await flow.run('x')).output).toBe('stop');
    expect(took()).toEqual(['one']);
  });

  it('no output is an output too', async () => {
    const flow = new AgentFlow({ cache: true, steps: [step('one', () => undefined), step('two', () => null)] });
    await flow.run('x');
    const { output, results } = await flow.run('x');
    expect(took()).toEqual(['one', 'two']);
    expect([output, results[0].output]).toEqual([null, undefined]);
  });

  it('an answer that the quality check does not want any more is asked for again', async () => {
    let good = 1;
    let n = 0;
    const flow = new AgentFlow({
      cache: true,
      steps: [step('one', () => ++n, { maxRetries: 3, execution: { rerun: true, qualityCheck: (output: any) => output >= good } })],
    });
    expect((await flow.run('x')).output).toBe(1);
    good = 2;
    expect((await flow.run('x')).output).toBe(2);
    expect((await flow.run('x')).output).toBe(2);
    expect(took()).toHaveLength(2);
  });
});

describe('what is not kept', () => {
  it('a step that failed, was skipped after a failure, or was cancelled', async () => {
    const stop = new AbortController();
    const flow = new AgentFlow({
      cache: true,
      steps: [
        step('skipped', () => { throw new Error('no'); }, { onError: 'skip' }),
        step('cancelled', () => { stop.abort(); return 'half'; }),
      ],
    });
    await expect(flow.run('x', { signal: stop.signal })).rejects.toMatchObject({ code: 'CANCELLED' });
    await flow.run('x');
    expect(took()).toEqual(['skipped', 'cancelled', 'skipped', 'cancelled']);
  });

  it.each<[any, string]>([
    [new Date(0), 'it is a Date'], [{ a: [new Map()] }, 'a.0 is a Map'], [[1, undefined], '1 is undefined'], [NaN, 'it is NaN'],
    [{ f() {} }, 'f is a function'], [new (class Money {})(), 'it is a Money'], [5n, 'it is a bigint'],
  ])('%p, and the user is told once', async (value, why) => {
    const flow = new AgentFlow({ name: 'f', cache: true, steps: [step('odd', () => value), step('next', () => 'ok')] });
    expect((await flow.run('x')).output).toBe('ok');
    expect((await flow.run('x')).output).toBe('ok');
    expect(took()).toEqual(['odd', 'next', 'odd']);
    expect(messages()).toEqual([`Flow f: the result of step "odd" is not kept, because it is no plain data (${why}).`]);
  });

  it('a variable that is no plain data, with its name', async () => {
    const flow = new AgentFlow({ name: 'f', cache: true, steps: [step('odd', (_i, context) => { context.set('when', new Date(0)); return 1; })] });
    await flow.run('x');
    expect(messages()).toEqual(['Flow f: the result of step "odd" is not kept, because it is no plain data (its variable "when" is a Date).']);
  });
});

describe('objects that a step and those before it share', () => {
  const twice = async (steps: (broken: boolean) => any[]) => {
    const cache = new InMemoryStepCache();
    const run = async (broken: boolean) => (await new AgentFlow({ name: 'f', cache, steps: steps(broken) }).run('x')).context.metadata;
    await run(true);
    took();
    return run(false);
  };
  const stop = (broken: boolean) => () => { if (broken) throw new Error('no'); };

  it('an output that is a variable stays that variable', async () => {
    const { list } = await twice((broken) => [
      step('make', (_i, context) => { const made: string[] = []; context.set('list', made); return made; }),
      step('add', (input) => { stop(broken)(); input.push('b'); return 'ok'; }),
    ]);
    expect([list, took()]).toEqual([['b'], ['add']]);
  });

  it('an output with a part of a variable is not kept', async () => {
    const { list } = await twice((broken) => [
      step('make', (_i, context) => { const made: string[] = []; context.set('list', made); return { made }; }),
      step('add', (input) => { stop(broken)(); input.made.push('b'); return 'ok'; }),
    ]);
    expect([list, took()]).toEqual([['b'], ['make', 'add']]);
    expect(messages()[0]).toContain('is not kept, because its output and its variable "list" hold the same object');
  });

  it('a step that changes an earlier result is not kept', async () => {
    const seen: unknown[] = [];
    await twice((broken) => [
      step('draft', () => ({ approved: false })),
      step('approve', (input) => { input.approved = true; return 'ok'; }),
      step('send', (_i, context) => { stop(broken)(); seen.push(context.stepResults.get('draft').output); return 'sent'; }),
    ]);
    expect([seen, took()]).toEqual([[{ approved: true }], ['approve', 'send']]);
    expect(messages()[0]).toContain('the result of step "approve" is not kept, because it changed');
  });
});

describe('InMemoryStepCache', () => {
  const entry = (output: unknown): StepCacheEntry => ({ output, variables: {} });

  it('a list that several branches add to, which loses nothing', async () => {
    const cache = new InMemoryStepCache();
    const add = (name: string, wait: Promise<void>, then: () => void) => step(name, async (_i, context) => { await wait; context.get('list').push(name); then(); return name; });
    const run = async (list: string[]) => {
      let next!: () => void;
      const second = new Promise<void>((resolve) => { next = resolve; });
      const branches = new Parallel([add('late', second, () => undefined), add('early', Promise.resolve(), next)]);
      const { context } = await new AgentFlow({ name: 'f', cache, steps: [branches] }).run('x', { variables: { list } });
      return context.metadata.list;
    };
    expect([await run([]), await run([])]).toEqual([['early', 'late'], ['early', 'late']]);
    expect(messages()[0]).toContain('is not kept, because its variable "list" is one object for several branches or items');
  });

  it('but a list that a branch made itself, or a step after the branches changes', async () => {
    const cache = new InMemoryStepCache();
    const run = async () => {
      const own = [step('make', (_i, context) => { context.set('own', []); }), step('add', (_i, context) => { context.get('own').push(1); })];
      const after = step('after', (_i, context) => { context.get('list').push(2); });
      const { context } = await new AgentFlow({ name: 'f', cache, steps: [new Loop(own as any, { over: 'list', parallel: true }), after] }).run('x', { variables: { list: [1, 1] } });
      return [context.metadata.own, context.metadata.list];
    };
    expect([await run(), took().length, await run(), took().length]).toEqual([[[1], [1, 1, 2]], 5, [[1], [1, 1, 2]], 0]);
    expect(messages()).toEqual([]);
  });

  it('a variable that cannot be read, which does not fail the step', async () => {
    const steps = [step('one', (_i, context) => { context.set('v', { get x() { throw new Error('closed'); } }); return 1; }), step('two', () => 2)];
    const { output, results } = await new AgentFlow({ name: 'f', cache: true, steps }).run('x');
    expect([output, results.map(({ status }) => status), took()]).toEqual([2, ['completed', 'completed'], ['one', 'two']]);
    expect(messages()[0]).toContain('its variable "v" cannot be read: closed');
  });

  it('a variable that leads to very many objects, without a long wait', async () => {
    let v: object = {};
    for (let i = 0; i < 40; i++) v = { a: v, b: v };
    const { output } = await new AgentFlow({ name: 'f', cache: true, steps: [step('one')] }).run('x', { variables: { v } });
    expect(output).toBe('one(x)');
    expect(messages()).toEqual([expect.stringContaining('its variable "v" cannot be read: it holds more than')]);
  });

  it('keeps 128 entries, and drops the one that was not used the longest', () => {
    const cache = new InMemoryStepCache();
    for (let i = 0; i < 128; i++) cache.set(`${i}`, entry(i));
    cache.get('0');
    cache.set('128', entry(128));
    expect([cache.size, cache.get('0')?.output, cache.get('1'), cache.get('128')?.output]).toEqual([128, 0, undefined, 128]);
    cache.clear();
    expect(cache.size).toBe(0);
  });

  it.each([0, -1, 1.5, NaN])('refuses a size of %p', (size) => {
    expect(() => new InMemoryStepCache(size)).toThrow('maxEntries must be a whole number above 0');
  });
});

describe('a cache of one\'s own', () => {
  it('may be async, and is given plain data', async () => {
    const saved = new Map<string, string>();
    const cache: StepCacheProtocol = {
      get: async (key) => (saved.has(key) ? JSON.parse(saved.get(key)!) : undefined),
      set: async (key, value) => { saved.set(key, JSON.stringify(value)); },
    };
    const flow = () => new AgentFlow({ cache, steps: [step('one', () => ({ a: 1 })), step('two', (input) => input)] });
    await flow().run('x');
    expect([...saved.keys()].every((key) => /^[0-9a-f]{32}$/.test(key))).toBe(true);
    expect((await flow().run('x')).output).toEqual({ a: 1 });
    expect(took()).toEqual(['one', 'two']);
  });

  it('that fails does not fail the flow, and the user is told once', async () => {
    const cache = { get: () => { throw new Error('offline'); }, set: async () => { throw new Error('full'); } };
    const flow = new AgentFlow({ name: 'f', cache, steps: [step('one'), step('two')] });
    expect((await flow.run('x')).output).toBe('two(one(x))');
    expect(messages()).toEqual(['Flow f: the step cache could not be read: offline', 'Flow f: the step cache could not be written: full']);
  });

  it('that answers after the step ran out of time changes nothing any more', async () => {
    let answer!: (entry: StepCacheEntry) => void;
    const get = jest.fn(() => new Promise<StepCacheEntry>((resolve) => { answer = resolve; }));
    const flow = new AgentFlow({ cache: { get, set: jest.fn() }, steps: [step('one', () => 'ran', { timeout: 20, onError: 'retry', maxRetries: 1 })] });
    const { output, context, results } = await flow.run('x');
    answer({ output: 'late', variables: { late: true } });
    await new Promise(setImmediate);
    expect([output, results[0].cached, context.metadata]).toEqual(['ran', undefined, {}]);
  });

  it.each([['nonsense'], [{ variables: 'a' }], [{ variables: {}, deleted: 5 }], [{ variables: {}, conversation: {} }]])(
    'that holds something else is not believed: %j', async (entry) => {
      const cache = { get: () => entry as any, set: () => undefined };
      expect((await new AgentFlow({ cache, steps: [step('one')] }).run('x')).output).toBe('one(x)');
      expect((await new AgentFlow({ cache, steps: [agent('W')] }).run('x')).output).toBe('W 1');
    });
});

describe('an agent', () => {
  it('knows the turn that came from the cache, with its tool calls, and is not told it twice', async () => {
    const cache = new InMemoryStepCache();
    let broken = true;
    const make = (...script: any[]) => {
      const send = { name: 'send', description: 's', parameters: { type: 'object', properties: {} }, execute: jest.fn(() => 'sent') };
      const model = mockModel(script);
      const writer = new Agent({ name: 'W', instructions: 'x', llm: model, tools: [send] as any, verbose: false });
      const check = new Task({ name: 'check', execute: () => { if (broken) throw new Error('no'); return 'fine'; } });
      return { flow: new AgentFlow({ cache, steps: [writer, check] }).agent(writer, 'What did I ask?'), writer, model, sent: send.execute };
    };
    const one = make(toolCall('send', {}), 'I sent it.', 'To send it.');
    await one.flow.run('Send it');
    const said = one.writer.getHistory();
    expect(said.map(({ role }) => role)).toEqual(['user', 'assistant', 'tool', 'assistant']);
    broken = false;

    // In a new program the agent has said nothing yet.
    const two = make('To send it.');
    expect((await two.flow.run('Send it')).output).toBe('To send it.');
    expect(two.sent).not.toHaveBeenCalled();
    expect(two.model.requests[0].messages.slice(1, 5)).toMatchObject(said);
    expect(two.writer.getHistory().slice(0, 4)).toEqual(said);

    // In the same one it still knows.
    await one.flow.run('Send it');
    expect(one.sent).toHaveBeenCalledTimes(1);
    expect(one.writer.getHistory()).toEqual(two.writer.getHistory());
  });

  it('that talked to somebody else before is asked again', async () => {
    const cache = new InMemoryStepCache();
    const run = async (said?: string) => {
      const writer = agent('W');
      if (said) writer.setHistory([{ role: 'user', content: said }, { role: 'assistant', content: 'ok' }]);
      await new AgentFlow({ cache, steps: [writer] }).run('Who am I?');
      return writer.asked.length;
    };
    expect([await run('I am Ada'), await run('I am Bob'), await run('I am Bob'), await run()]).toEqual([1, 1, 0, 1]);
  });

  it('with a saved session is not asked again in the next process, and knows its earlier turns once', async () => {
    const cache = new InMemoryStepCache();
    const db = new MemoryDbAdapter();
    let broken = true;
    const make = () => {
      const writer = agent('W', { db, sessionId: 's' });
      const mend = new Task({ name: 'mend', execute: () => { if (broken) throw new Error('no'); return 'mended'; } });
      return { writer, flow: new AgentFlow({ cache, steps: [writer, step('mid'), writer, mend, writer] }) };
    };
    await make().flow.run('x');
    broken = false;
    const { writer, flow } = make();
    await flow.run('x');
    expect(writer.asked).toEqual([['x', 'W 1', 'mid(W 1)', 'W 2', 'mended']]);
    expect(took()).toEqual(['mid']);
  });

  it('goes on after several runs with other inputs, in the order they had', async () => {
    const cache = new InMemoryStepCache();
    const run = async (...inputs: string[]) => {
      const writer = agent('W');
      const flow = new AgentFlow({ cache, steps: [writer] });
      for (const input of inputs) await flow.run(input);
      return writer.asked;
    };
    expect(await run('a', 'b')).toHaveLength(2);
    expect(await run('a', 'b', 'c')).toEqual([['a', 'W 1', 'b', 'W 2', 'c']]);
  });

  it.each([[1], [4], [6]])('goes on when its saved session is longer than its `historyLimit` of %i', async (historyLimit) => {
    const cache = new InMemoryStepCache();
    const db = new MemoryDbAdapter();
    let broken = true;
    const run = async () => {
      const writer = agent('W', { db, sessionId: 's', historyLimit });
      const mend = new Task({ name: 'mend', execute: () => { if (broken) throw new Error('no'); return 'mended'; } });
      await new AgentFlow({ cache, steps: [writer, step('two'), writer, step('three'), writer, mend, writer] }).run('x');
      return writer.asked.length;
    };
    // It had talked before, so that the first run does not see all of it either.
    await agent('W', { db, sessionId: 's' }).chat('hello');
    await agent('W', { db, sessionId: 's' }).chat('hello again');
    expect(await run()).toBe(3);
    broken = false;
    expect(await run()).toBe(1);
    expect(await run()).toBe(0);
  });

  it.each([
    ['session', (who: string) => ({ sessionId: who, db: new MemoryDbAdapter() })],
    ['memory', (who: string) => ({ memory: { userId: who, backend: 'memory' } })],
  ])('with the %s of somebody else is asked again', async (_what, options) => {
    const cache = new InMemoryStepCache();
    const run = async (who: string) => {
      const writer = agent('W', options(who));
      await new AgentFlow({ cache, steps: [writer] }).run('What did I buy?');
      return writer.asked.length;
    };
    expect([await run('ana'), await run('bob'), await run('bob'), await run('ana')]).toEqual([1, 1, 0, 0]);
  });

  it('that branches share knows in each branch what was said in it', async () => {
    const cache = new InMemoryStepCache();
    const make = () => {
      const writer = agent('W');
      const flow = new AgentFlow({ cache, steps: [new Loop([writer, new Task({ name: 'mid', execute: (i: any) => i })] as any, { over: 'items', parallel: true })] });
      const longer = new AgentFlow({ cache, steps: [new Loop([writer, new Task({ name: 'mid', execute: (i: any) => i }), writer] as any, { over: 'items', parallel: true })] });
      return { writer, flow, longer };
    };
    const variables = { items: ['p', 'q'] };
    await make().flow.run('x', { variables });
    const { writer, longer } = make();
    await longer.run('x', { variables });
    expect(writer.asked.map((texts) => texts[0]).sort()).toEqual(['p', 'q']);
    expect(writer.asked.map((texts) => texts.length)).toEqual([3, 3]);
    expect(writer.getHistory()).toEqual([]);
  });

  it('answers the callers of a server without telling one what the other said', async () => {
    const writer = agent('W');
    const flow = new AgentFlow({ cache: true, steps: [writer] });
    await flow.run('hi', separateRun({}));
    expect((await flow.run('hi', separateRun({}))).output).toBe('W 1');
    expect(writer.getHistory()).toEqual([]);
  });

  it('is heard by the reader of the run', async () => {
    const flow = new AgentFlow({ cache: true, history: true, steps: [agent('W'), step('end')] });
    const read = async () => {
      const seen: FlowEvent[] = [];
      for await (const event of flow.streamEvents('x')) seen.push(event);
      return seen;
    };
    await read();
    const seen = await read();
    expect(seen.map(({ type }) => type)).toEqual(['step_start', 'text', 'step_finish', 'step_start', 'step_finish', 'finish']);
    expect(seen[1]).toEqual({ type: 'text', delta: 'W 1', step: 'W', stepId: 0, agent: 'W' });
    expect(seen[2]).toMatchObject({ status: 'completed', text: 'W 1', cached: true });
    expect(flow.getHistory().map(({ step: name, output }) => [name, output])).toEqual([['W', 'W 1'], ['end', 'end(W 1)']]);
  });

  it('may be any object with chat(), which may note things while it works', async () => {
    const own = { name: 'own', seen: [] as string[], async chat(prompt: string) { this.seen.push(prompt); return `re ${prompt}`; } };
    const flow = new AgentFlow({ cache: true, steps: [own] });
    for (const _ of [1, 2]) expect((await flow.run('x')).output).toBe('re x');
    expect(own.seen).toEqual(['x']);
  });
});

describe('a Task of a team', () => {
  const Person = z.object({ name: z.string(), born: z.string().transform((text) => new Date(text)) });

  it('has its checked value again', async () => {
    const cache = new InMemoryStepCache();
    const make = () => {
      const model = mockModel(['{"name":"Ada","born":"1815-12-10"}']);
      const writer = new Agent({ name: 'W', instructions: 'x', llm: model, verbose: false });
      const who = new (Task as any)({ name: 'who', description: 'Who is it?', agent: writer, output: Person, outputVariable: 'person' });
      return { model, who, flow: new AgentFlow({ cache, steps: [who] }) };
    };
    await make().flow.run('x');
    const { model, who, flow } = make();
    const { results, context } = await flow.run('x');
    expect(model.requests).toHaveLength(0);
    expect(who.value).toEqual({ name: 'Ada', born: new Date('1815-12-10') });
    expect(who.valueIn({ results })).toEqual(who.value);
    expect(who.status).toBe('completed');
    expect(context.metadata.person).toBe('{"name":"Ada","born":"1815-12-10"}');
    expect(results[0]).toMatchObject({ cached: true, value: who.value });
  });

  it('is asked every time whether it should run', async () => {
    let wanted = false;
    const writer = agent('W');
    const flow = new AgentFlow({ cache: true, steps: [new (Task as any)({ name: 't', description: 'Do it', agent: writer, shouldRun: () => wanted })] });
    expect((await flow.run('x')).output).toBe('');
    wanted = true;
    expect((await flow.run('x')).output).toBe('W 1');
    expect((await flow.run('x')).output).toBe('W 1');
    wanted = false;
    expect((await flow.run('x')).output).toBe('');
    expect(writer.asked).toHaveLength(1);
  });

  it('with another description, schema or handler runs again', async () => {
    const cache = new InMemoryStepCache();
    const run = async (more: object) => {
      const writer = agent('W');
      const failed = (await new AgentFlow({ cache, steps: [new (Task as any)({ name: 't', description: 'Do it', agent: writer, ...more })] }).run('x')).results;
      return failed[0].cached ?? false;
    };
    expect([await run({}), await run({}), await run({ description: 'Do that' }), await run({ expected_output: 'short' })]).toEqual([false, true, false, false]);
    expect([await run({ handler: () => 'a' }), await run({ handler: () => 'a' }), await run({ handler: () => 'b' })]).toEqual([false, true, false]);
  });
});

it('a step of a YAML file is another one with another action, tool choice or tool', async () => {
  const cache = new InMemoryStepCache();
  const run = async (action: string, more = '') => {
    const parser = new YAMLWorkflowParser({ look: (text: string) => { ran.push('look'); return text; } });
    const writer = agent('W');
    parser.registerAgent('W', writer as any);
    const flow = parser.parseString(`name: f\nsteps:\n  - agent: W\n    action: ${action}\n${more}  - name: look\n    tool: look\n    action: "see {{input}}"\n`);
    (flow as any).cache = cache;
    await flow.run('x');
    return writer.asked.length;
  };
  expect([await run('Write a'), await run('Write a'), await run('Write b'), await run('Write a', '    expected_output: a list\n')]).toEqual([1, 0, 1, 1]);
});

it('a step of createWorkflowFromYAML() too, and its agent knows what it answered', async () => {
  const cache = new InMemoryStepCache();
  const run = async (input: string, steps = 1) => {
    const writer = agent('W');
    const { workflow } = createWorkflowFromYAML({
      name: 'f', steps: ['a', 'b'].slice(0, steps).map((name) => ({ name, type: 'agent', agent: 'W', input: `${input} {{previous_output}}` })),
    } as any, { W: writer });
    (workflow as any).cache = cache;
    await workflow.run('x');
    return writer.asked;
  };
  expect(await run('Do')).toHaveLength(1);
  expect(await run('Do', 2)).toEqual([[expect.stringMatching(/^Do/), 'W 1', 'Do W 1']]);
  expect(await run('Say')).toHaveLength(1);
});
