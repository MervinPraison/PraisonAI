/** `durable` on an AgentTeam: a program that is killed at any point is started again, and the team carries on. */
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'fs';
import { tmpdir } from 'os';
import { join } from 'path';
import { Agent } from '../../../src/agent/simple';
import { AgentTeam, type AgentTeamConfig } from '../../../src/agent/team';
import { Task } from '../../../src/agent/types';
import { RunJournal } from '../../../src/runtime';
import { mockModel, modelError, toolCall } from '../../../src/testing';
import { tool } from '../../../src/tools/decorator';
import { childPrograms } from '../../helpers/child-program';
import { TEAM_PROGRAM } from '../../helpers/durable-team-program';

const programs = childPrograms();
afterAll(() => programs.close());

let dir: string;
let journal: RunJournal;
const fresh = () => {
  dir = mkdtempSync(join(tmpdir(), 'team-'));
  journal = new RunJournal(join(dir, 'journal.db'));
};
const clear = async () => {
  await journal.close();
  rmSync(dir, { recursive: true, force: true });
};
beforeEach(() => {
  fresh();
  // The errors that a test asks for.
  jest.spyOn(console, 'error').mockImplementation(() => undefined);
});
afterEach(async () => {
  jest.restoreAllMocks();
  await clear();
});

/** What the run did to the world: the lines of each word, in order. */
const world = (word: string) => (existsSync(join(dir, 'world')) ? readFileSync(join(dir, 'world'), 'utf8').split('\n') : [])
  .filter((line) => line.split(' ')[0] === word).map((line) => line.slice(word.length + 1));
const unique = (lines: string[]) => [...new Set(lines)];

async function run(kind: string, env: Record<string, string> = {}) {
  const { out, err, signal, code } = await programs.start(TEAM_PROGRAM, { KIND: kind, DIR: dir, ...env }).ended;
  if (signal) return { killed: true as const };
  const said = (word: string) => out.split('\n').find((line) => line.startsWith(`${word} `))?.slice(word.length + 1);
  expect({ code, err, failed: said('failed') }).toEqual({ code: 0, err: '', failed: undefined });
  return { killed: false as const, points: Number(said('points')), ...JSON.parse(said('result')!), state: JSON.parse(said('state')!), memory: said('memory'), problem: said('problem') };
}

describe('killed at any point', () => {
  jest.setTimeout(600_000);
  /** All of them: DURABLE_TEAM_POINTS=all. Otherwise a few that are spread over the run, others each time. */
  const pointsOf = (count: number) => (process.env.DURABLE_TEAM_POINTS === 'all'
    ? Array.from({ length: count }, (_, i) => i + 1)
    : [0, 1, 2, 3].map((part) => 1 + Math.floor(((part + Math.random()) * count) / 4)));

  it.each([
    // How many tasks are at work at the same time.
    ['sequential', 1], ['shared', 1], ['parallel', 3], ['async', 2], ['workflow', 1], ['hierarchical', 1], ['planning', 1],
  ])('%s', async (kind, together) => {
    const whole = await run(kind);
    if (whole.killed) throw new Error('nobody killed it');
    expect(whole.status).toBe('completed');
    const once = { asked: world('asked').length, pay: world('pay').length, prompts: world('prompt').sort(), done: world('done').sort(), handler: world('handler').length };
    expect(once.pay).toBeGreaterThan(0);
    await clear();

    for (const crash of pointsOf(whole.points)) {
      fresh();
      let id: string | undefined;
      let kills = 0;
      let left: Awaited<ReturnType<typeof run>> = await run(kind, { CRASH: `${crash}` });
      const at = [crash];
      while (left.killed) {
        kills++;
        const [found, ...more] = await journal.interruptedRuns();
        // One run, not one for each member. None: it was killed before it began, or after it ended.
        expect(more).toEqual([]);
        if (!found) break;
        expect(id ?? found).toBe(found);
        id = found;
        expect(await journal.runMeta(found)).toMatchObject({ agent: 'Shop', task: 'Go' });
        // It is killed a second time, somewhere in what is left.
        if (kills === 1) at.push(1 + Math.floor(Math.random() * whole.points));
        left = await run(kind, { RESUME: found, ...(kills === 1 && { CRASH: `${at[1]}` }) });
      }
      const where = { kind, at };
      // Nothing is paid twice, and what was not paid is known to be uncertain.
      expect({ where, twice: world('pay').length - unique(world('pay')).length }).toEqual({ where, twice: 0 });
      if (!left.killed) {
        const refused = unique(world('refused'));
        expect({ where, refused: refused.length <= kills * together }).toEqual({ where, refused: true });
        expect({ where, unknown: Math.max(0, once.pay - world('pay').length - refused.length) }).toEqual({ where, unknown: 0 });
        expect({ where, ...left, points: 0, state: 0 }).toEqual({ where, ...whole, points: 0, state: 0 });
        // Each agent was asked the same, and at most the question under way is asked again.
        expect({ where, prompts: unique(world('prompt')).sort() }).toEqual({ where, prompts: unique(once.prompts) });
        // With a schema that is two requests: for the answer, and for the answer in that form.
        expect({ where, again: Math.max(0, world('asked').length - once.asked - kills * Math.max(together, 2)) }).toEqual({ where, again: 0 });
        expect({ where, handler: world('handler').length - once.handler <= kills }).toEqual({ where, handler: true });
        // Each callback was called, and only one that was cut off is called again.
        expect({ where, done: unique(world('done')).sort() }).toEqual({ where, done: unique(once.done) });
        expect({ where, done: world('done').length - once.done.length <= kills * together }).toEqual({ where, done: true });
        const count = (state: any) => [unique(state.done).sort(), (state.paid ?? []).length >= once.pay - refused.length];
        expect({ where, state: count(left.state) }).toEqual({ where, state: [unique(once.done), true] });
      }
      expect({ where, open: await journal.interruptedRuns() }).toEqual({ where, open: [] });
      await clear();
    }
    fresh();
  });

  it('and started twice at once: one goes on, the other says why not', async () => {
    await run('parallel', { CRASH: '40' });
    const [id] = await journal.interruptedRuns();
    const ended = await Promise.all([1, 2, 3].map(() => programs.start(TEAM_PROGRAM, { KIND: 'parallel', DIR: dir, RESUME: id }).ended));
    expect(ended.filter(({ out }) => out.includes('result {"status":"completed"'))).toHaveLength(1);
    for (const { out } of ended.filter(({ code }) => code !== 0)) {
      expect(out).toMatch(/^failed Cannot resume (durable run '[^']+': another program|terminal durable run)/);
    }
    expect(world('pay')).toEqual(unique(world('pay')));
  });
});

// ------------------------------------------------------------- in this process

let paid: string[] = [];
beforeEach(() => { paid = []; });
const pay = tool({ name: 'pay', description: 'x', execute: (_: unknown, context?: { runId?: string }) => { paid.push(String(context?.runId)); return 'paid'; } });
const agent = (name: string, script: Parameters<typeof mockModel>[0], more: object = {}) =>
  new Agent({ name, instructions: 'x', llm: mockModel(script), verbose: false, stream: false, tools: [pay], ...more });
const make = (agents: Agent[], more: Partial<AgentTeamConfig> = {}) =>
  new AgentTeam({ name: 'Shop', agents, tasks: agents.map((_, i) => `task ${i + 1}`), verbose: false, durable: true, journalPath: journal.path, ...more });
/** A run whose second task fails with an error that may pass, after it has paid. */
async function cutOff(more: Partial<AgentTeamConfig> = {}) {
  const team = make([agent('A', ['one']), agent('B', [toolCall('pay', {}), modelError(503)])], more);
  await expect(team.start('Go')).rejects.toThrow('503');
  return { team, id: team.lastDurableRunId! };
}

it('is one run in the journal, also when its members are durable, and what they did is in it', async () => {
  const { id } = await cutOff();
  expect(await journal.interruptedRuns()).toEqual([id]);
  expect((await journal.events(id)).map(({ seq, kind, payload }) => [seq, kind, payload.name])).toEqual([
    [1e6, 'tool_call', 'task_1'], [1e6, 'tool_result', undefined], [2e6, 'tool_call', 'task_2'],
    [2e6 + 1, 'model_decision', undefined], [2e6 + 1, 'tool_call', 'pay'], [2e6 + 1, 'tool_result', undefined], [2e6 + 1, 'iteration', undefined]]);
  const second = make([agent('A', []), agent('B', ['two'], { durable: true, journalPath: journal.path })]);
  expect(await second.start('Go', { resumeRunId: id })).toEqual(['one', 'two']);
  expect(paid).toEqual([id]);
  expect(second.lastDurableRunId).toBe(id);
  expect(await journal.runMeta(id)).toMatchObject({ status: 'succeeded' });
  await journal.deleteEndedRuns(new Date(Date.now() + 1000));
  expect(await journal.events(id)).toEqual([]);
});

it('has the answer of the team, how often it was tried and its last error in the journal', async () => {
  const { id } = await cutOff();
  expect(await journal.runMeta(id)).toMatchObject({ attempts: 1, lastError: expect.stringContaining('503') });
  await make([agent('A', []), agent('B', ['two'])]).start('Go', { resumeRunId: id });
  expect(await journal.runMeta(id)).toMatchObject({ status: 'succeeded', answer: 'two', attempts: 2, lastError: undefined });
});

it('stops at the limit of the team, and goes on when it is raised', async () => {
  const usage = { promptTokens: 1000, completionTokens: 1000 };
  const team = make([agent('A', [{ text: 'one', usage } as any]), agent('B', [])], { execution: { maxBudget: 0.000001 } });
  await expect(team.start('Go')).rejects.toThrow('exceeded budget');
  const id = team.lastDurableRunId!;
  expect(await journal.interruptedRuns()).toEqual([id]);
  const more = make([agent('A', []), agent('B', ['two'])], { execution: { maxBudget: 5 } });
  expect(await more.start('Go', { resumeRunId: id })).toEqual(['one', 'two']);
});

it('says before a model is asked why a run cannot go on', async () => {
  const { id } = await cutOff();
  const model = mockModel(['x']);
  const members = () => ['A', 'B'].map((name) => agent(name, [], { llm: model }));
  const resume = (team: AgentTeam, input = 'Go', runId = id) => team.start(input, { resumeRunId: runId });
  await expect(resume(make(members()), 'Go', 'x')).rejects.toThrow("Cannot resume unknown durable run 'x'");
  await expect(resume(make(members()), 'Else')).rejects.toThrow('Resume prompt does not match');
  await expect(resume(make(members(), { process: 'parallel' }))).rejects.toThrow("it ran with process 'sequential', not 'parallel'");
  await expect(resume(make(members(), { planning: true }))).rejects.toThrow('it ran without planning');
  await expect(resume(make(members(), { tasks: ['task 1', 'other'] }))).rejects.toThrow('tasks[1] is not the one it was started with');
  await expect(resume(make(members(), { tasks: ['task 1', 'task 2', 'more'] }))).rejects.toThrow('tasks[2]');
  await expect(resume(make(members().reverse()))).rejects.toThrow('tasks[0]');
  await expect(agent('Shop', [], { llm: model, journalPath: journal.path }).start('Go', { resumeRunId: id } as any)).rejects.toThrow('It is the run of a team'.toLowerCase().slice(3));
  const single = agent('A', [modelError(503)], { durable: true, journalPath: journal.path });
  await expect(single.start('Go')).rejects.toThrow('503');
  await expect(resume(make(members()), 'Go', single.lastDurableRunId)).rejects.toThrow('it is the run of an agent');
  // None of it changed the run, or kept it for itself.
  expect(await journal.interruptedRuns()).toEqual([id, single.lastDurableRunId]);
  const ended = make([agent('A', ['one'])]);
  await ended.start();
  await expect(resume(ended, '', ended.lastDurableRunId)).rejects.toThrow("(status='succeeded')");
  expect(model.requests).toHaveLength(0);
});

it('refuses what it cannot write down', async () => {
  expect(() => make([agent('A', [], { backend: { execute: async () => 'x' } })])).toThrow('durable does not work with backend, runOn or runtime');
  expect(() => make([{ name: 'Painter', start: async () => 'x', getInstructions: () => '' } as any])).toThrow('"Painter": it is not an Agent');
  const unnamed = () => new Agent({ instructions: 'x', llm: mockModel(['x']) });
  expect(() => make([unnamed()], { process: 'hierarchical' })).toThrow("durable with process 'hierarchical' needs agents with a name");
  expect(() => make([unnamed()], { planning: true })).toThrow('durable with planning needs agents with a name');
  expect(() => make([unnamed()])).not.toThrow();
});

it('goes on in the same program, without `durable` on the team, and does not tell what had ended', async () => {
  const { id } = await cutOff();
  const seen: string[] = [];
  const called: string[] = [];
  const team = make([agent('A', []), agent('B', [toolCall('pay', {}), 'two'])], {
    durable: false, hooks: { onTaskStart: ({ name }) => { called.push(`start ${name}`); }, onTaskComplete: ({ name }) => { called.push(`done ${name}`); } },
  });
  for await (const event of team.streamEvents('Go', { resumeRunId: id })) seen.push('task' in event ? `${event.type} ${event.task}` : event.type);
  expect(seen).toEqual(['task_finish task_1', 'task_start task_2', 'tool_call task_2', 'tool_result task_2', 'task_finish task_2', 'finish']);
  expect(called).toEqual(['start task_2', 'done task_2']);
  expect(paid).toHaveLength(2);
  await team.start('Again').catch(() => undefined);
  expect(await journal.interruptedRuns()).toEqual([]);
});

it('ends a cancelled run and one with a failed task, and leaves one open that an error of the model ended', async () => {
  const stop = new AbortController();
  const cancelled = make([agent('A', [() => { stop.abort(); return 'late'; }]), agent('B', [])]);
  await expect(cancelled.start('Go', { signal: stop.signal })).rejects.toMatchObject({ name: 'AbortError' });
  expect(await journal.runMeta(cancelled.lastDurableRunId!)).toMatchObject({ status: 'cancelled' });
  const failed = make([agent('A', [])], { tasks: [new Task({ description: 'x', handler: () => { throw new Error('no'); } } as any)] });
  await failed.start('Go');
  expect(await journal.runMeta(failed.lastDurableRunId!)).toMatchObject({ status: 'failed' });
  const { id } = await cutOff({ process: 'parallel' });
  expect(await journal.interruptedRuns()).toEqual([id]);
});

it('runs a task later that was not run because an error of the model had ended the one before it', async () => {
  const team = (script: Parameters<typeof mockModel>[0]) => {
    const members = [agent('A', script), agent('B', ['two'])];
    const one = new Task({ name: 'one', description: 'x', agent: members[0] });
    return make(members, { process: 'parallel', tasks: [one, new Task({ name: 'two', description: 'y', agent: members[1], context: [one] })] });
  };
  const first = team([modelError(503)]);
  await expect(first.start('Go')).rejects.toThrow('503');
  expect(await team(['one']).start('Go', { resumeRunId: first.lastDurableRunId })).toEqual(['one', 'two']);
});

it('keeps the answers in the shared context also of tasks with one name', async () => {
  const team = (...models: ReturnType<typeof mockModel>[]) => {
    const members = models.map((llm, i) => agent('ABC'[i], [], { llm }));
    return make(members, { context: true, tasks: members.map((member, i) =>
      new Task({ name: i < 2 ? 'same' : 'last', description: `t${i}`, agent: member, asyncExecution: i < 2 })) });
  };
  const first = team(mockModel(['one']), mockModel([() => new Promise((_, fail) => { setImmediate(fail, new Error('503')); })]), mockModel([]));
  await expect(first.start('Go')).rejects.toThrow('503');
  const last = mockModel(['three']);
  await team(mockModel([]), mockModel(['two']), last).start('Go', { resumeRunId: first.lastDurableRunId });
  expect(JSON.stringify(last.requests[0].messages)).toContain('Here is the input: one\\n\\ntwo');
});

it('asks the manager again whose last answer could not be used', async () => {
  const team = (script: Parameters<typeof mockModel>[0]) => {
    const managerLlm = mockModel(script);
    return { managerLlm, team: make([agent('A', ['one'])], { process: 'hierarchical', managerLlm }) };
  };
  for (const bad of [['?'], Array(4).fill('{"task_id":7,"agent_name":"A","action":"execute"}')]) {
    const { team: first } = team(bad);
    await expect(first.start('Go')).rejects.toThrow('The manager of the team failed');
    const { team: second, managerLlm } = team(['{"task_id":0,"agent_name":"A","action":"execute"}']);
    expect(await second.start('Go', { resumeRunId: first.lastDurableRunId })).toEqual(['one']);
    expect(managerLlm.requests).toHaveLength(1);
  }
});

it('has ended when the only answer of a task was rejected', async () => {
  const member = agent('A', ['bad']);
  const team = make([member], { tasks: [new Task({ name: 'x', description: 'x', agent: member, maxRetries: 0, guardrails: () => [false, 'no'] })] });
  await expect(team.start('Go')).rejects.toThrow('rejected the answer');
  expect(await journal.runMeta(team.lastDurableRunId!)).toMatchObject({ status: 'failed' });
});

it('keeps the question of an agent only until it has answered: with the answers before it, it grows with each task', async () => {
  const letter = 'x'.repeat(100_000);
  const { id } = await cutOff({ agents: [agent('A', [letter]), agent('B', [toolCall('pay', {}), modelError(503)])], context: true });
  const [first, second] = (await journal.events(id)).filter(({ seq, kind }) => seq % 1e6 === 0 && kind === 'tool_call').map(({ payload }) => payload.turn as any);
  expect(first).toMatchObject({ attempt: 0, answer: letter });
  expect(first.text).toBeUndefined();
  expect(second.text).toContain(letter);
});

it('is cancelled while the journal is opened', async () => {
  const stop = new AbortController();
  const team = make([agent('A', [])]);
  const running = team.start('Go', { signal: stop.signal });
  const open = jest.spyOn(RunJournal.prototype, 'openRun').mockImplementation(async function (this: RunJournal, ...args) { open.mockRestore(); stop.abort(); return this.openRun(...args); });
  await expect(running).rejects.toMatchObject({ name: 'AbortError' });
  expect(await journal.runMeta(team.lastDurableRunId!)).toMatchObject({ status: 'cancelled' });
});

it('is a part of the run whose tool starts it, and holds the runs that its handlers start', async () => {
  const inner = make([agent('A', ['one'], { durable: true, journalPath: journal.path })]);
  const helper = agent('Helper', ['helped'], { durable: true, journalPath: journal.path });
  const outer = make([agent('B', [toolCall('ask_team', {}), 'two'], { tools: [tool({ name: 'ask_team', description: 'x', execute: () => inner.start('Go') })] })], {
    tasks: [{ description: 'x', handler: () => helper.start('Help') }, { description: 'y' }],
  });
  await outer.start('Go');
  expect(inner.lastDurableRunId).toBeUndefined();
  await journal.openRun(outer.lastDurableRunId!);
  expect(await journal.interruptedRuns()).toEqual([outer.lastDurableRunId]);
  expect(await journal.deleteEndedRuns(new Date(Date.now() + 1000))).toBe(0);
});

it('has a run of its own for each start at the same time', async () => {
  const team = make([agent('A', ['one', 'one'])]);
  const opened = jest.spyOn(RunJournal.prototype, 'openRun');
  expect(await Promise.all([team.start('Go'), team.start('Go')])).toEqual([['one'], ['one']]);
  expect(new Set(opened.mock.calls.map(([id]) => id)).size).toBe(2);
  expect(opened.mock.calls.map(([id]) => id)).toContain(team.lastDurableRunId);
  expect(await journal.interruptedRuns()).toEqual([]);
});

it('goes on from the attempt that was cut off, with what the task had been told', async () => {
  const judged: string[] = [];
  const team = (llm: ReturnType<typeof mockModel>) => {
    const member = agent('A', [], { llm });
    return make([member], { tasks: [new Task({ name: 'x', description: 'write', agent: member, maxRetries: 3,
      guardrails: (output: any) => { judged.push(output.raw); return [output.raw === 'good', output.raw === 'good' ? output : 'bad']; } })] });
  };
  const first = team(mockModel(['worse', toolCall('pay', {}), modelError(503)]));
  await expect(first.start('Go')).rejects.toThrow('503');
  const model = mockModel(['still', 'good']);
  const second = team(model);
  expect(await second.start('Go', { resumeRunId: first.lastDurableRunId })).toEqual(['good']);
  expect(judged).toEqual(['worse', 'still', 'good']);
  expect(paid).toHaveLength(1);
  const [asked] = model.requests;
  expect(JSON.stringify(asked.messages)).toContain('worse');
  expect(asked.messages.filter(({ role }) => role === 'tool')).toHaveLength(1);
  expect((second as any).tasks[0].task.retryCount).toBe(2);
});

it('ends the run when a step cannot be written down, whatever the task says about failures', async () => {
  const members = [agent('A', ['one']), agent('B', ['two'])];
  const team = make(members, { tasks: members.map((member, i) => new Task({ description: `t${i}`, agent: member, onError: 'continue' } as any)) });
  const append = RunJournal.prototype.append;
  let writes = 0;
  const full = jest.spyOn(RunJournal.prototype, 'append').mockImplementation(function (this: RunJournal, ...args) {
    return ++writes === 3 ? Promise.reject(new Error('database or disk is full')) : append.apply(this, args);
  });
  await expect(team.start('Go')).rejects.toMatchObject({ code: 'JOURNAL_NOT_WRITTEN', message: expect.stringMatching(/^AgentTeam Shop: the journal .* could not be written.*disk is full/) });
  full.mockRestore();
  expect(await journal.interruptedRuns()).toEqual([team.lastDurableRunId]);
});

it('gives checked answers back, and does not take one for another schema', async () => {
  const schema = (key: string) => ({ type: 'object', properties: { [key]: { type: 'number' } }, required: [key], additionalProperties: false });
  const team = (key: string, script: Parameters<typeof mockModel>[0], fails = false) => {
    const [a, b] = [agent('A', script, { tools: [] }), agent('B', fails ? [modelError(503)] : ['two'])];
    return make([a, b], { tasks: [new Task({ name: 'x', description: 'x', agent: a, output: schema(key) } as any), new Task({ name: 'y', description: 'y', agent: b })] });
  };
  const first = team('n', ['{"n":1}'], true);
  await expect(first.start('Go')).rejects.toThrow('503');
  const resumeRunId = first.lastDurableRunId;
  await expect(team('m', ['x']).start('Go', { resumeRunId })).rejects.toThrow('task "x" has another schema now');
  const { tasks } = await team('n', ['x']).start('Go', { resumeRunId, returnResult: true });
  expect(tasks).toMatchObject([{ agent: 'A', value: { n: 1 }, status: 'completed' }, { result: 'two' }]);
});

it('runs a handler again whose variables JSON cannot hold, and says so', async () => {
  const { Logger } = await import('../../../src/utils/logger');
  const warned = jest.spyOn(Logger, 'warnAlways').mockResolvedValue(undefined);
  let handled = 0;
  const team = (script: Parameters<typeof mockModel>[0]) => {
    const member = agent('A', script);
    return make([member], { tasks: [
      new Task({ name: 'when', description: 'x', handler: ({ resumed }: any) => { handled++; return { output: String(resumed), variables: { day: new Date(0) } }; } } as any),
      new Task({ name: 'then', description: 'y', agent: member })] });
  };
  const first = team([modelError(503)]);
  await expect(first.start()).rejects.toThrow('503');
  expect(warned.mock.calls.join()).toContain('the task "when" published "day", which JSON cannot hold');
  expect(await team(['two']).start(undefined, { resumeRunId: first.lastDurableRunId })).toEqual(['true', 'two']);
  expect(handled).toBe(2);
  warned.mockRestore();
});

it('loads nothing without `durable`', async () => {
  const program = programs.start(`
    const { Agent } = sdk('agent/simple'); const { AgentTeam } = sdk('agent/team'); const { mockModel } = sdk('testing');
    new AgentTeam({ agents: [new Agent({ instructions: 'x', llm: mockModel(['one']) })], verbose: false }).start('Go')
      .then(() => console.log(JSON.stringify(Object.keys(require.cache).filter((name) => /agent.*durable|runtime.journal/.test(name)))));`);
  expect((await program.ended).out.trim()).toBe('[]');
});

it('tells a handler that it runs again only when it had begun', async () => {
  const told: unknown[] = [];
  const team = () => make([], { tasks: [new Task({ name: 'when', description: 'x', handler: ({ resumed }: any) => { told.push(resumed); return 'done'; } } as any)] });
  const first = team();
  const append = RunJournal.prototype.append;
  // Killed before the handler begins.
  jest.spyOn(Task.prototype, 'notifyStart').mockImplementationOnce(async () => { throw new Error('killed'); });
  await expect(first.start()).rejects.toThrow('killed');
  const resumeRunId = first.lastDurableRunId;
  // Killed when it had begun, and before its end is written.
  jest.spyOn(RunJournal.prototype, 'append').mockImplementation(function (this: RunJournal, events: any, ...more: any[]) {
    return [events].flat().some(({ kind }: any) => kind === 'tool_result') ? Promise.reject(new Error('killed again')) : (append as any).call(this, events, ...more);
  });
  await expect(team().start(undefined, { resumeRunId })).rejects.toThrow('killed again');
  jest.mocked(RunJournal.prototype.append).mockRestore();
  await team().start(undefined, { resumeRunId });
  expect(told).toEqual([undefined, true]);
});

it('a value that was set to undefined does not come back', async () => {
  const seen: unknown[] = [];
  const team = (script: Parameters<typeof mockModel>[0]) => {
    const member = agent('A', script);
    const made: AgentTeam = make([member], {
      variables: { x: 'old' },
      tasks: [
        new Task({ name: 'clear', description: 'x', handler: () => { made.setState('left', undefined); return { output: 'ok', variables: { x: undefined } }; } } as any),
        new Task({ name: 'ask', description: 'y', agent: member }),
        new Task({ name: 'look', description: 'z', handler: ({ variables }: any) => { seen.push(variables.x, made.getState('left')); return 'end'; } } as any),
      ],
    });
    made.setState('left', 'from the start');
    return made;
  };
  const first = team([modelError(503)]);
  await expect(first.start()).rejects.toThrow('503');
  await team(['two']).start(undefined, { resumeRunId: first.lastDurableRunId });
  expect(seen).toEqual([undefined, undefined]);
});
