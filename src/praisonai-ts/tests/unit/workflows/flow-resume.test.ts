/** Saving a flow with `db` and `runId`, and going on with it by `resume()`. Each resume uses a new flow object. */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { Agent, YAMLWorkflowParser } from '../../../src';
import { Task as TeamTask } from '../../../src/agent/types';
import { MemoryDbAdapter } from '../../../src/db/memory-adapter';
import { SqliteDbAdapter } from '../../../src/db/sqlite-adapter';
import type { DbAdapter } from '../../../src/db/types';
import { mockModel } from '../../../src/testing';
import { AgentFlow, Parallel, Task, include } from '../../../src/workflows';

function hasSqlite(): boolean {
  try {
    const Database = require('better-sqlite3');
    // A binding for another version of Node fails here, not at require().
    new Database(':memory:').close();
    return true;
  } catch { /* the next driver */ }
  try {
    const { DatabaseSync } = require('node:sqlite');
    new DatabaseSync(':memory:').close();
    return true;
  } catch {
    return false;
  }
}
const sqlite = hasSqlite();
if (!sqlite && process.env.PRAISONAI_REQUIRE_SQLITE === '1') throw new Error('PRAISONAI_REQUIRE_SQLITE=1 but no SQLite driver is usable');
const itSqlite = sqlite ? it : it.skip;

let db: MemoryDbAdapter;
let ran: string[];
beforeEach(() => { db = new MemoryDbAdapter(); ran = []; });

type Execute = (input: any, context: any) => any;
/** A step that adds its name to the text, and notes that it ran. */
const step = (name: string, execute: Execute = (input) => `${input}${name}`, more: object = {}) =>
  new Task({ name, ...more, execute: (input: any, context: any) => { ran.push(name); return execute(input, context); } });
const fails = () => { throw new Error('no'); };
const five = (third?: Execute) => new AgentFlow({ name: 'five', steps: [step('a'), step('b'), step('c', third), step('d'), step('e')] });

async function stopsAndGoesOn(first: DbAdapter, second: DbAdapter) {
  const stopped = await five(fails).run('>', { db: first, runId: 'r' });
  expect(stopped.output).toBeUndefined();
  expect(await first.getRun('r')).toMatchObject({ status: 'failed', error: 'no', sessionId: 'workflow:five' });
  await first.disconnect();
  expect(ran).toEqual(['a', 'b', 'c']);

  ran = [];
  const { output, results, context } = await five().resume('r', { db: second });
  expect(ran).toEqual(['c', 'd', 'e']);
  expect(output).toBe('>abcde');
  expect(results.map(({ stepName, status, output: said }) => [stepName, status, said])).toEqual([
    ['a', 'completed', '>a'], ['b', 'completed', '>ab'], ['c', 'completed', '>abc'], ['d', 'completed', '>abcd'], ['e', 'completed', '>abcde'],
  ]);
  expect([context.input, context.get('a')]).toEqual(['>', '>a']);
  const run = await second.getRun('r');
  expect(run?.status).toBe('completed');
  expect(run?.error).toBeFalsy();
  expect(run?.completedAt).toEqual(expect.any(Number));
}

it('goes on with the step that failed, and does not run the finished ones again', () => stopsAndGoesOn(db, db));

itSqlite('goes on from a SQLite file with a new adapter', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'praisonai-flow-resume-'));
  const [first, second] = [1, 2].map(() => new SqliteDbAdapter({ filename: path.join(dir, 'runs.db') }));
  try {
    await stopsAndGoesOn(first, second);
  } finally {
    await first.disconnect();
    await second.disconnect();
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

it('takes the answer of a step that waits from `variables`, which win over the saved ones and those of the flow', async () => {
  const flow = () => new AgentFlow({
    variables: { approved: false, tone: 'flow' },
    steps: [
      step('draft', (_input, context) => { context.set('tone', 'saved'); return 'text'; }),
      step('approve', (input, { metadata }) => {
        if (!metadata.approved) throw new Error('waiting for approval');
        return `${input} ${metadata.tone}`;
      }),
      step('publish', fails),
    ],
  });
  await flow().run('x', { db, runId: 'r' });
  await flow().resume('r', { db });
  expect(ran).toEqual(['draft', 'approve', 'approve']);
  const { context } = await flow().resume('r', { db, variables: { approved: true } });
  expect(context.get('approve')).toBe('text saved');
  // The answer is saved as well.
  expect((await db.getRun('r'))?.metadata?.flow).toMatchObject({ next: 2, variables: { approved: true } });
});

it('goes on where a jump by `routing` led', async () => {
  const flow = (third?: Execute) => new AgentFlow({
    steps: [step('a', undefined, { routing: { nextSteps: 'c' } }), step('b'), step('c', third)],
  });
  await flow(fails).run('>', { db, runId: 'r' });
  ran = [];
  expect((await flow().resume('r', { db })).output).toBe('>ac');
  expect(ran).toEqual(['c']);
});

it('keeps a run that throws: `context.get()`, and a skipped step with its error, without the key in it', async () => {
  const flow = (stop: boolean) => new AgentFlow({
    steps: [
      step('a', undefined, { routing: { nextSteps: 'c' } }),
      step('b'),
      step('c', () => { throw new TypeError(`busy sk-${'x'.repeat(20)}`); }, { onError: 'skip' }),
      new Parallel([step('d', () => { if (stop) fails(); return 'done'; })], null, 'fail_fast'),
      step('e', (input, context) => `${input} ${context.get('a')}`, { routing: { exitIf: () => true } }),
      step('f'),
    ],
  });
  await expect(flow(true).run('x', { db, runId: 'r' })).rejects.toThrow('Parallel branch 0 failed');
  expect((await db.getRun('r'))?.status).toBe('failed');
  ran = [];
  const { output, results } = await flow(false).resume('r', { db });
  expect(ran).toEqual(['d', 'e']);
  expect(output).toBe('done xa');
  expect(results.map(({ stepName }) => stepName)).toEqual(['a', 'c', 'd', 'e']);
  expect(results[1].error).toBeInstanceOf(Error);
  expect(results[1].error).toMatchObject({ name: 'TypeError', message: 'busy [REDACTED]' });
});

it('streamEvents({ resume }) shows only the steps that run, and ends with all results', async () => {
  await five(fails).run('>', { db, runId: 'r' });
  const events: any[] = [];
  for await (const event of five().streamEvents(undefined, { db, resume: 'r' })) events.push(event);
  expect(events.filter(({ type }) => type === 'step_start').map((event) => event.step)).toEqual(['c', 'd', 'e']);
  const last = events[events.length - 1];
  expect(last).toMatchObject({ type: 'finish', text: '>abcde', result: { status: 'completed' } });
  expect(last.result.results).toHaveLength(5);
});

it('a cancelled run can be resumed, and what it still finishes changes nothing', async () => {
  const stop = new AbortController();
  let finish = () => {};
  const slow = five(() => { stop.abort(); return new Promise((resolve) => { finish = () => resolve('late'); }); });
  await expect(slow.run('>', { db, runId: 'r', signal: stop.signal })).rejects.toMatchObject({ code: 'CANCELLED' });
  expect((await db.getRun('r'))?.status).toBe('failed');
  ran = [];
  expect((await five().resume('r', { db })).output).toBe('>abcde');
  expect(ran).toEqual(['c', 'd', 'e']);
  finish();
  await new Promise((resolve) => setTimeout(resolve, 10));
  expect(await db.getRun('r')).toMatchObject({ status: 'completed', metadata: { flow: { next: 5, lastOutput: '>abcde' } } });
});

it('a run that is cancelled while it is first saved can be resumed too', async () => {
  const stop = new AbortController();
  const create = db.createRun.bind(db);
  db.createRun = async (run) => { stop.abort(); await create(run); };
  await expect(five().run('>', { db, runId: 'r', signal: stop.signal })).rejects.toMatchObject({ code: 'CANCELLED' });
  expect((await db.getRun('r'))?.status).toBe('failed');
  expect(ran).toEqual([]);
  expect((await five().resume('r', { db })).output).toBe('>abcde');
});

it('an included flow is saved with its step, and runs again as a whole', async () => {
  const flow = (stop: boolean) => new AgentFlow({
    name: 'outer',
    steps: [step('z'), include(null, new AgentFlow({ name: 'inner', steps: [step('a'), step('b', stop ? fails : undefined)] })), step('c')],
  });
  await flow(true).run('>', { db, runId: 'r' });
  expect(await db.listRuns('workflow:inner')).toEqual([]);
  ran = [];
  expect((await flow(false).resume('r', { db })).output).toBe('>zabc');
  expect(ran).toEqual(['a', 'b', 'c']);
});

it('gives an agent the same prompt as an uninterrupted run, also for an object', async () => {
  const flow = (llm: any, stop: boolean) => new AgentFlow({
    steps: [
      step('facts', () => ({ topic: 'tea' })),
      step('gate', (input) => { if (stop) fails(); return input; }, { condition: () => stop }),
      new AgentFlow().agent(new Agent({ instructions: 'Write', llm, verbose: false }), 'Use {{facts}}')['steps'][0],
    ],
  });
  await flow(mockModel(['never']), true).run('x', { db, runId: 'r' });
  const model = mockModel(['written']);
  ran = [];
  // The agent has no name, so its generated one differs between the two flows.
  expect((await flow(model, false).resume('r', { db })).output).toBe('written');
  expect(ran).toEqual([]);
  const { messages } = model.requests[0];
  expect(messages[messages.length - 1].content).toBe('Use {"topic":"tea"}');
});

it.each(['a step', 'a branch'])('restores the answer of a `Task({ description, agent })` that is %s, for who reads it', async (place) => {
  const flow = (stop: boolean) => {
    // On the resume, the model has no answer to give.
    const agent = new Agent({ name: 'W', instructions: 'Write', llm: mockModel(stop ? ['the facts'] : []), verbose: false });
    const task = new TeamTask({ name: 'facts', description: 'Find facts', agent });
    const first = place === 'a step' ? task : new Parallel([task]);
    return { task, flow: new AgentFlow({ steps: [first, step('end', stop ? fails : undefined)] }) };
  };
  await flow(true).flow.run('x', { db, runId: 'r' });
  const again = flow(false);
  const run = await again.flow.resume('r', { db });
  expect(run.output).toBe('the factsend');
  expect(again.task.valueIn(run)).toBe('the facts');
  expect(again.task.result).toMatchObject({ raw: 'the facts', agent: 'W' });
});

it('knows the last answer of an agent by its name after a resume of a YAML file', async () => {
  const yaml = `
agents: { w: { role: W } }
steps:
  - { agent: w, action: Draft }
  - { agent: w, action: Final }
`;
  const flow = (stop: boolean) => {
    const made = new YAMLWorkflowParser().parseString(yaml);
    const [draft, final] = made['steps'] as any[];
    const answers = [draft, final].map((one, i) => { one.execute = () => (stop ? `answer ${i + 1}` : fails()); return one; });
    return new AgentFlow({ steps: [...answers, step('end', stop ? fails : (_input, context) => context.get('w'))] });
  };
  await flow(true).run('x', { db, runId: 'r' });
  expect((await flow(false).resume('r', { db })).output).toBe('answer 2');
});

describe('refuses', () => {
  const options = () => ({ db, runId: 'r' });

  it.each<[string, () => Promise<unknown>, RegExp]>([
    ['a `db` without an id', () => five().run('x', { db }), /needs a `runId`/],
    ['an id without a `db`', () => five().run('x', { runId: 'r' }), /need a `db`/],
    ['resume() without a `db`', () => five().resume('r'), /need a `db`/],
    ['an id that is taken', () => five().run('x', options()), /There is a run 'r' already/],
    ['an unknown id', () => five().resume('other', { db }), /There is no run 'other'/],
    ['an input for a saved run', () => five().run('x', { db, resume: 'r' }), /leave out the input/],
    ['another `runId`', () => five().resume('r', { db, runId: 'other' }), /leave out `runId`/],
    ['other steps', () => new AgentFlow({ steps: [step('a'), step('z')] }).resume('r', { db }), /saved with the steps a, b, c, d, e, and the workflow has a, z/],
  ])('%s', async (_, start, message) => {
    await five(fails).run('x', options());
    const before = await db.getRun('r');
    ran = [];
    await expect(start()).rejects.toThrow(message);
    expect(ran).toEqual([]);
    expect(await db.getRun('r')).toEqual(before);
  });

  it('a completed run, and a run that is not one of a workflow', async () => {
    await five().run('x', options());
    await expect(five().resume('r', { db })).rejects.toThrow(/is completed/);
    await db.createRun({ id: 'agent', sessionId: 's', status: 'failed', startedAt: 1, metadata: { model: 'm' } });
    await expect(five().resume('agent', { db })).rejects.toThrow(/not a workflow run/);
  });
});

it('ends when an output cannot be saved, and names the step', async () => {
  const flow = (output: unknown) => new AgentFlow({ steps: [step('a'), step('b', () => output), step('c')] });
  await expect(flow(new Map([['k', 1]])).run('x', { db, runId: 'r' })).rejects.toThrow(/after step 'b'.*holds a Map/);
  expect(ran).toEqual(['a', 'b']);
  expect(await db.getRun('r')).toMatchObject({ status: 'failed', metadata: { flow: { next: 1 } } });
  expect((await flow('ok').resume('r', { db })).output).toBe('okc');
});

it('ends when a write fails, and names the step', async () => {
  const update = db.updateRun.bind(db);
  let writes = 0;
  db.updateRun = async (id, updates) => { if (++writes === 2) throw new Error('disk full'); return update(id, updates); };
  await expect(five().run('x', { db, runId: 'r' })).rejects.toThrow("could not be saved after step 'b': disk full");
  expect(ran).toEqual(['a', 'b']);
});

it('without a `db` nothing has to be JSON', async () => {
  const value = new Map([['k', 1]]);
  const { output, context } = await new AgentFlow({ steps: [step('a', () => value)] }).run('x', { variables: { value } });
  expect(output).toBe(value);
  expect(context.metadata.value).toBe(value);
});
