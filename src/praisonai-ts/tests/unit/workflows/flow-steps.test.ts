/** Route, loop, repeat and parallel in a flow, and what a step can read and write. */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { processorTime } from '../../helpers/wait';
import { Agent, AgentFlow, Loop, Parallel, Repeat, Route, Task, WorkflowStepError, loop, parallel, repeat, route } from '../../../src';

let server: ModelServer;
const asked = () => server.requests.map(({ messages }) => messages[messages.length - 1].content);
beforeEach(async () => { server = await startModelServer(() => ({ text: 'ok' })); });
afterEach(() => server.close());
const agent = (name: string) =>
  new Agent({ name, instructions: name, llm: 'gpt-4o-mini', apiKey: 'dummy', baseURL: server.url, verbose: false, stream: false });
const run = async (steps: any[], variables: object = {}, input = 'x') => (await new AgentFlow({ steps, variables }).run(input)).output;

describe('Route', () => {
  it.each([
    ['approve', 'approve'], ['Reject.', 'reject'], ['**reject**', 'reject'], ['`reject`!', 'reject'],
    ['reject: because approve is wrong', 'reject'], ['reject\nIt would be wrong to approve.', 'reject'],
    // No label: the first route named as a word, in the order they are declared.
    ['I would reject, not approve', 'approve'], ['disapproved', 'default'], ['', 'default'],
  ])('%j goes to %s', async (answer, chosen) => {
    const routes = Object.fromEntries(['approve', 'reject'].map((key) => [key, [() => key]]));
    expect(await run([() => answer, new Route(routes, [() => 'default'])])).toBe(chosen);
  });
});

describe('Loop', () => {
  it.each([
    ['Topics: ["a", "b"] as asked'], ["['a', 'b']"], ['```json\n["a", "b"]\n```'], ['[draft] ["a", "b"]'], ['a, b'], ['a\nb'],
  ])('reads the list in %j', async (items) => {
    expect(await run([new Loop((item: string) => `<${item}>`, { over: 'items' })], { items })).toBe('<a>\n---\n<b>');
  });

  it('goes over the list a step before it answered', async () => {
    const list = new Task({ name: 'topics', execute: () => '["a","b"]' });
    expect(await run([list, new Loop((item: string) => `<${item}>`, { over: 'topics' })])).toBe('<a>\n---\n<b>');
  });

  it('text full of brackets is searched in little time', async () => {
    expect(await processorTime(() => run([new Loop(() => 1, { over: 'items', maxIterations: 1 })], { items: '['.repeat(400_000) }))).toBeLessThan(5000);
  });

  it('says so when `over` names nothing', async () => {
    const flow = run([new Loop(() => 1, { over: 'itmes' })], { items: ['a'] });
    await expect(flow).rejects.toThrow(WorkflowStepError);
    await expect(flow).rejects.toThrow("loop over 'itmes': no such workflow variable. Known: input, items");
  });

  it('fills in the fields of the item, and a loop inside a loop gives the outer item back', async () => {
    const greet = new Task({ name: 'greet', description: 'Greet {{item.name}} #{{loop_index}}', agent: agent('G') } as any);
    await run([new Loop(greet, { over: 'people' })], { people: [{ name: 'Ada' }, { name: 'Bob' }] });
    expect(asked()).toEqual([expect.stringContaining('Greet Ada #0'), expect.stringContaining('Greet Bob #1')]);

    const read = (_: any, context: any) => context.metadata.item;
    expect(await run([new Loop([new Loop(() => 1, { over: 'inner' }), read], { over: 'outer' })], { outer: ['a', 'b'], inner: [1, 2] }))
      .toBe('a\n---\nb');
  });

  it('runs several steps for each item without a flow, and takes the limit as an object', async () => {
    const steps = [(x: string) => `${x}1`, (x: string) => `${x}2`];
    expect((await loop(steps, { over: 'items' }).run({ items: ['a', 'b'] })).results).toEqual(['a12', 'b12']);
    expect(await loop(async (i: number) => i, () => true, { maxIterations: 3 })).toEqual([0, 1, 2]);
  });

  it('writes objects as JSON for the next step', async () => {
    expect(await run([new Loop((n: number) => ({ n }), { over: 'items' })], { items: [1, 2] })).toBe('{"n":1}\n---\n{"n":2}');
  });
});

describe('Repeat', () => {
  const add = (letter: string) => (text: string) => text + letter;

  it('runs a list in order in every round, in a flow and alone', async () => {
    const pattern = new Repeat([add('a'), add('b')], { maxIterations: 2 });
    expect(await run([pattern, (text: string, context: any) => `${text} ${context.get('repeat_iterations')}`])).toBe('xabab 2');
    expect((await repeat([add('a'), add('b')], { maxIterations: 1 }).run('x')).result).toBe('xab');
  });

  it('lets a task name the answer of an earlier task, also outside a flow', async () => {
    const seen: string[] = [];
    const answer = async (prompt: string) => { seen.push(prompt); return `answer ${seen.length}`; };
    const agent = { name: 'a', chat: answer, start: answer } as any;
    await repeat([
      new Task({ name: 'one', description: 'Write', agent, outputVariable: 'draft' } as any), new Task({ name: 'two', description: 'Check {{draft}}', agent } as any),
    ] as any, { maxIterations: 1 }).run('x');
    expect(seen[1]).toContain('Check answer 1');
  });

  it('shows `until` what the tasks stored, also outside a flow', async () => {
    let round = 0;
    const answer = async () => (++round === 2 ? 'yes' : 'no');
    const agent = { name: 'a', chat: answer, start: answer } as any;
    const ran = await repeat(new Task({ name: 'check', description: 'Check', agent, outputVariable: 'done' } as any) as any, {
      maxIterations: 5, until: ({ workflowContext }) => workflowContext?.get('done') === 'yes',
    }).run('x');
    expect(ran).toMatchObject({ count: 2, conditionMet: true });
  });

  it('waits `delayMs` between rounds in a flow, not after the last', async () => {
    const at: number[] = [];
    const timers = jest.spyOn(globalThis, 'setTimeout');
    await run([new Repeat(() => { at.push(Date.now()); return ''; }, { maxIterations: 2, delayMs: 60 })]);
    const waits = timers.mock.calls.filter(([, ms]) => ms === 60);
    timers.mockRestore();
    expect(at[1] - at[0]).toBeGreaterThanOrEqual(55);
    expect(waits).toHaveLength(1);
  });
});

describe('Parallel', () => {
  it('gives up after `timeout` and stops the agents at work', async () => {
    server.setScript(() => ({ hang: true }));
    const flow = run([new Parallel([agent('A'), () => 'quick'], null, 'partial_ok', 50)]);
    await expect(flow).rejects.toMatchObject({ message: '1 parallel branch(es) timed out after 50ms', errors: [{ step: 0 }] });
    await server.waitForAborts(1);
    expect(() => new Parallel([], null, 'partial_ok', 0)).toThrow('Invalid timeout=0');
  });

  it('fail_fast stops the other branches at work', async () => {
    server.setScript(() => ({ hang: true }));
    const flow = run([new Parallel([agent('A'), async () => { await server.waitForRequests(1); throw new Error('no'); }], null, 'fail_fast')]);
    await expect(flow).rejects.toThrow('Parallel branch 1 failed');
    await server.waitForAborts(1);
  });
});

describe('routing of a step', () => {
  const step = (name: string, routing?: object) => ({ name, execute: (text: string) => `${text} ${name}`, ...(routing && { routing }) });
  const go = async (...steps: any[]) => (await steps.reduce((flow, one) => flow.addStep(one), new AgentFlow('f')).run('x')).output;

  it('ends the flow, goes to a named step, or carries on', async () => {
    expect(await go(step('a', { exitIf: () => true }), step('b'))).toBe('x a');
    expect(await go(step('a', { nextSteps: 'c' }), step('b'), step('c'), step('d'))).toBe('x a c d');
    expect(await go(step('a', { branchCondition: (text: string) => (text.length > 99 ? 'c' : null) }), step('b'), step('c'))).toBe('x a b c');
    expect(await go(step('a', { branchCondition: (text: string) => (text.length < 9 ? 'a' : null) }), step('b'))).toBe('x a a a a b');
  });

  it('says when a name is not a step, or when the steps go round for ever', async () => {
    await expect(go(step('a', { nextSteps: 'z' }))).rejects.toThrow("Step 'a' leads to 'z', which is not a step");
    await expect(go(step('a', { nextSteps: 'a' }))).rejects.toThrow('without an end');
  });
});

describe('what a step reads and writes', () => {
  it('`context.get()` finds what `context.set()` wrote, also in a parallel loop', async () => {
    const steps = [
      (_: any, context: any) => { context.set('insight', 'I'); return 1; },
      new Loop((item: any, context: any) => `${context.get('insight')}${item}`, { over: 'items', parallel: true }),
    ];
    expect(await run(steps, { items: [1, 2] })).toBe('I1\n---\nI2');
  });

  it('`run()` takes `metadata` as another name for `variables`, and `defaultInput` when it gets no input', async () => {
    const flow = new AgentFlow({ defaultInput: 'tea', steps: [(input: any, context: any) => `${input} ${context.metadata.lang}`] });
    expect((await flow.run(undefined, { metadata: { lang: 'en' } })).output).toBe('tea en');
    expect((await flow.run('milk', { metadata: { lang: 'en' }, variables: { lang: 'fr' } })).output).toBe('milk fr');
  });

  it('`{{step_output}}` is the output of that step, and an item that is named is not repeated', async () => {
    const flow = new AgentFlow('f').addStep(new Task({ name: 'fact', execute: () => 'F1' })).agent(agent('A'), 'Use {{fact_output}} of {{previous_output}}');
    await flow.run('x');
    expect(asked()).toEqual(['Use F1 of F1']);
  });

  it('a team `Task` runs as a step', async () => {
    const one = new Task({ name: 'one', description: 'Research {{topic}} for {{input}}', agent: agent('A') } as any);
    const two = new Task({ name: 'two', description: 'Write', agent: agent('B'), outputVariable: 'text' } as any);
    const { results, context } = await new AgentFlow({ steps: [one, two], variables: { topic: 'tea' } }).run('us');
    expect(asked()[0]).toContain('Research tea for us');
    expect(asked()[1]).toContain('Context from previous step:\nok');
    expect(results.map(({ stepName, status, output }) => [stepName, status, output])).toEqual([['one', 'completed', 'ok'], ['two', 'completed', 'ok']]);
    expect(context.get('text')).toBe('ok');
  });

  it('a Task with an agent runs in a loop outside a flow too', async () => {
    const greet = new Task({ description: 'Greet {{item}}', agent: agent('G') } as any);
    const result = await loop(greet, { over: 'names' }).run({ names: ['Ann', 'Bo'] });
    expect(result).toMatchObject({ success: true, results: ['ok', 'ok'] });
    expect(asked().map((text) => text.split('\n')[0])).toEqual(['Greet Ann', 'Greet Bo']);
  });

  it('one team `Task` serves the items of a parallel loop', async () => {
    const task = new Task({ name: 'greet', description: 'Greet {{item}}', agent: agent('G') } as any);
    expect(await run([new Loop(task, { over: 'items', parallel: true })], { items: ['a', 'b', 'c'] })).toBe('ok\n---\nok\n---\nok');
    expect(asked().map((text) => /Greet (\w)/.exec(text)![1]).sort()).toEqual(['a', 'b', 'c']);
  });

  it('a team `Task` that fails stops the flow unless it says to go on', async () => {
    const said = jest.spyOn(console, 'error').mockImplementation(() => undefined);
    server.setScript(() => ({ status: 400, error: { message: 'bad request' } }));
    const task = (more: object) => new Task({ name: 't', description: 'Do', agent: agent('A'), maxRetries: 0, ...more } as any);
    const after = () => 'after';
    expect((await new AgentFlow({ steps: [task({}), after] }).run('x')).results.map((r) => r.status)).toEqual(['failed']);
    expect((await new AgentFlow({ steps: [task({ onError: 'continue' }), after] }).run('x')).output).toBe('after');
    said.mockRestore();
  });
});

describe('output.outputFile', () => {
  let folder: string;
  const before = process.env.PRAISONAI_PROJECT_ROOT;
  beforeEach(() => { process.env.PRAISONAI_PROJECT_ROOT = folder = fs.mkdtempSync(path.join(os.tmpdir(), 'flow-')); });
  afterEach(() => {
    if (before === undefined) delete process.env.PRAISONAI_PROJECT_ROOT; else process.env.PRAISONAI_PROJECT_ROOT = before;
    fs.rmSync(folder, { recursive: true });
  });

  it('saves the output, and an object as JSON', async () => {
    const step = (name: string, result: any) => ({ name, execute: () => result, output: { outputFile: `out/{{topic}}-${name}`, createDirectory: true } });
    await new AgentFlow({ variables: { topic: 'tea' } }).addStep(step('a.txt', 'hello')).addStep(step('b.json', { n: 1 })).run('x');
    expect(fs.readFileSync(path.join(folder, 'out/tea-a.txt'), 'utf8')).toBe('hello');
    expect(JSON.parse(fs.readFileSync(path.join(folder, 'out/tea-b.json'), 'utf8'))).toEqual({ n: 1 });
  });

  it('does not write outside the project folder', async () => {
    const said = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
    const { output } = await new AgentFlow('f').addStep({ name: 'a', execute: () => 'hello', output: { outputFile: '../flow-escape.txt' } }).run('x');
    expect(output).toBe('hello');
    expect(fs.existsSync(path.join(folder, '../flow-escape.txt'))).toBe(false);
    said.mockRestore();
  });
});

describe('route() and parallel()', () => {
  it('make steps from agents, as in Python', async () => {
    const steps = [() => 'billing', route({ billing: [agent('Bill')], technical: [agent('Tess')] }, [agent('Gus')]), parallel([agent('Ann'), agent('Bob')], 1)];
    expect(steps[1]).toBeInstanceOf(Route);
    expect(steps[2]).toEqual(expect.objectContaining({ maxWorkers: 1 }));
    await run(steps);
    expect(server.requests.map(({ messages }) => messages[0].content).join('|')).toMatch(/^Bill.*\|Ann.*\|Bob/s);
  });

  it('still call plain functions at once', async () => {
    expect(() => new AgentFlow({ steps: [parallel([async () => 1])] as any })).toThrow('use new Parallel([...])');
    expect(await parallel([async () => 1, async () => 2])).toEqual([1, 2]);
    expect(await route([{ condition: () => false, execute: async () => 1 }], async () => 2)).toBe(2);
    await expect(route([{ condition: () => { throw new Error('no'); }, execute: async () => 1 }])).rejects.toThrow('no');
  });
});
