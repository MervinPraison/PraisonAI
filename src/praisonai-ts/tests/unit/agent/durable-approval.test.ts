/** `onApproval: 'suspend'`: a run ends at a question, a person answers days later, and another process goes on. */
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'fs';
import { tmpdir } from 'os';
import { join } from 'path';
import { Handoff } from '../../../src/agent/handoff';
import { RunSuspendedError } from '../../../src/agent/run-suspended';
import { Agent, type AgentEvent } from '../../../src/agent/simple';
import { AgentTeam } from '../../../src/agent/team';
import { ApprovalManager, getApprovalManager, setApprovalManager } from '../../../src/ai/tool-approval';
import { SqliteDbAdapter } from '../../../src/db/sqlite-adapter';
import { RunJournal } from '../../../src/runtime';
import { mockModel, modelError, toolCall } from '../../../src/testing';
import { tool } from '../../../src/tools/decorator';
import { AgentFlow } from '../../../src/workflows';
import { childPrograms } from '../../helpers/child-program';

let dir: string;
let journalPath: string;
let journal: RunJournal;
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'approval-'));
  journalPath = join(dir, 'journal.db');
  journal = new RunJournal(journalPath);
});
afterEach(async () => {
  await journal.close();
  rmSync(dir, { recursive: true, force: true });
});

const original = RunJournal.prototype.append;
const call = (id: string, name: string, args: Record<string, unknown> = {}) => ({ ...toolCall(name, args), id });

// ----------------------------------------------------------- separate processes

describe('in processes of their own', () => {
  jest.setTimeout(60_000);
  const programs = childPrograms();
  afterAll(() => programs.close());

  /** What the tools did to the world, one line for each. */
  const world = () => (existsSync(join(dir, 'world')) ? readFileSync(join(dir, 'world'), 'utf8').split('\n').slice(0, -1) : []);

  const PROGRAM = `
    const { appendFileSync } = require('fs');
    const { join } = require('path');
    const { Agent } = sdk('agent/simple');
    const { tool } = sdk('tools/decorator');
    const { mockModel } = sdk('testing');
    const { DIR, DO, RUN, ID, ANSWER, HANG } = process.env;
    const SCRIPT = JSON.parse(process.env.SCRIPT);
    const say = (word, value) => process.stdout.write(word + ' ' + JSON.stringify(value) + '\\n');
    const make = (name, approval) => tool({ name, approval, description: 'x', parameters: { type: 'object', properties: { n: { type: 'number' } } }, execute: async (args) => {
      appendFileSync(join(DIR, 'world'), name + ' ' + JSON.stringify(args) + '\\n');
      if (HANG === name) { say('at', name); await new Promise(() => setInterval(() => {}, 1000)); }
      return name + ' done';
    } });
    let asked = 0;
    const agent = new Agent({
      name: 'Shop', instructions: 'x', verbose: false, stream: false, durable: true, onApproval: 'suspend', journalPath: join(DIR, 'journal.db'),
      llm: mockModel(Array.from({ length: 9 }, () => (request) => { asked++; return SCRIPT[request.messages.filter((m) => m.role === 'assistant').length]; })),
      tools: [make('pay', true), make('look', false)],
    });
    (async () => {
      if (DO === 'answer') return agent.resolveApproval(RUN, ID, JSON.parse(ANSWER));
      const run = await agent.start('Order it', { returnOutcome: true, ...(RUN && { resumeRunId: RUN }) });
      say('run', { reason: run.reason, runId: run.runId, open: run.pendingApprovals, output: run.output, error: run.error, asked,
        results: agent.getHistory().filter((m) => m.role === 'tool').map((m) => m.content) });
    })().then(() => say('ok', true), (error) => { say('failed', error.message); process.exitCode = 1; });
  `;
  const program = (script: unknown[], env: Record<string, string>) => programs.start(PROGRAM, { DIR: dir, SCRIPT: JSON.stringify(script), ...env });
  async function run(script: unknown[], runId = '') {
    const { out, err, code } = await program(script, { RUN: runId }).ended;
    expect({ code, err }).toEqual({ code: 0, err: '' });
    return JSON.parse(out.split('\n')[0].slice('run '.length));
  }
  const answer = (runId: string, id: string, given: unknown) =>
    program([], { DO: 'answer', RUN: runId, ID: id, ANSWER: JSON.stringify(given) }).ended;

  const script = [[call('c1', 'look'), call('c2', 'pay', { n: 5 }), call('c3', 'look', { n: 2 })], 'Ordered.'];
  const LOOKED = 'look {}';

  it.each([
    ['yes', { approved: true }, 'pay {"n":5}', 'pay done'],
    ['yes with other arguments', { approved: true, modifiedArgs: { n: 3 } }, 'pay {"n":3}', 'pay done'],
    ['no', { approved: false, reason: 'Too dear.' }, undefined, expect.stringMatching(/^Error: .*denied.*Too dear\.$/)],
  ])('%s', async (_, given, paid, result) => {
    const first = await run(script);
    expect(first).toMatchObject({
      reason: 'suspended', asked: 1, results: [], open: [{ id: expect.any(String), callId: 'c2', toolName: 'pay', arguments: { n: 5 }, agentName: 'Shop' }],
      error: expect.stringContaining(first.runId),
    });
    expect(first).not.toHaveProperty('output');
    // The call before it is done, and the one after it has not begun.
    expect(world()).toEqual([LOOKED]);
    expect(await journal.interruptedRuns()).toEqual([first.runId]);

    // Nobody has answered: the same question again, and the model is not asked.
    expect(await run(script, first.runId)).toMatchObject({ reason: 'suspended', open: first.open, runId: first.runId, asked: 0 });
    expect(world()).toEqual([LOOKED]);

    expect(await answer(first.runId, first.open[0].id, given)).toMatchObject({ code: 0, out: 'ok true\n' });
    expect(world()).toEqual([LOOKED]);
    expect(await run(script, first.runId)).toMatchObject({ reason: 'completed', output: 'Ordered.', asked: 1, results: ['look done', result, 'look done'] });
    expect(world()).toEqual([LOOKED, ...(paid ? [paid] : []), 'look {"n":2}']);
    expect(await run(script, first.runId)).toMatchObject({ reason: 'failed', error: expect.stringContaining('terminal') });
    expect((await answer(first.runId, first.open[0].id, given)).out).toMatch(/^failed ".*has ended \(succeeded\)/);
  });

  it('killed while the approved tool runs: it does not run a second time', async () => {
    const { runId, open: [{ id }] } = await run(script);
    await answer(runId, id, { approved: true });
    const hanging = program(script, { RUN: runId, HANG: 'pay' });
    await hanging.says('at');
    await hanging.kill();
    const { reason, results } = await run(script, runId);
    expect({ reason, paid: world().filter((line) => line.startsWith('pay')) }).toEqual({ reason: 'completed', paid: ['pay {"n":5}'] });
    expect(results[1]).toContain('not_safely_resumable');
  });

  it('answered by several at once: one counts, and the run follows that one', async () => {
    const { runId, open: [{ id }] } = await run(script);
    const given = [{ approved: true, modifiedArgs: { n: 1 } }, { approved: false }, { approved: true, modifiedArgs: { n: 2 } }, { approved: false }];
    const ended = await Promise.all(given.map((one) => answer(runId, id, one)));
    const first = ended.findIndex(({ code }) => code === 0);
    expect(ended.map(({ code }) => code).sort()).toEqual([0, 1, 1, 1]);
    // And the run is taken up by two programs.
    const resumed = await Promise.all([1, 2].map(() => run(script, runId)));
    expect(resumed.map(({ reason }) => reason).sort()).toEqual(['completed', 'failed']);
    const { modifiedArgs } = given[first] as { modifiedArgs?: object };
    expect(world().filter((line) => line.startsWith('pay'))).toEqual(modifiedArgs ? [`pay ${JSON.stringify(modifiedArgs)}`] : []);
  });
});

// ------------------------------------------------------------- in this process

let paid: unknown[] = [];
beforeEach(() => { paid = []; });
const pay = tool({ name: 'pay', description: 'x', execute: (args: { n?: number }) => { paid.push(args); return `paid ${args.n}`; } });
const look = tool({ name: 'look', description: 'x', execute: () => 'seen' });
const make = (script: Parameters<typeof mockModel>[0], more: object = {}) => new Agent({
  name: 'Shop', instructions: 'x', llm: mockModel(script), verbose: false, stream: false,
  durable: true, journalPath, approval: true, onApproval: 'suspend', tools: [pay, look], ...more,
});
const suspended = async (run: Promise<unknown>): Promise<RunSuspendedError> => {
  const error = await run.then(() => { throw new Error('It did not wait.'); }, (reason) => reason);
  if (!(error instanceof RunSuspendedError)) throw error;
  return error;
};
const toolTexts = (agent: Agent) => agent.getHistory().filter(({ role }) => role === 'tool').map(({ content }) => content);

it('throws without returnOutcome, whatever the caller asked for', async () => {
  const script = [call('c1', 'pay', { n: 1 })];
  const error = await suspended(make(script).start('Go'));
  expect(error).toMatchObject({ name: 'RunSuspendedError', code: 'RUN_SUSPENDED', agentName: 'Shop', pendingApprovals: [{ toolName: 'pay', arguments: { n: 1 } }] });
  expect(error.message).toContain(error.runId);
  await suspended(make(script).chat('Go', { errorsAsNull: true } as object));
  const agent = make(script, { retry: { maxRetries: 3, baseDelay: 0.001, shouldRetry: () => true } });
  const { runId } = await suspended(agent.run('Go'));
  expect(agent.lastDurableRunId).toBe(runId);
  expect(agent.lastStopReason).toBe('suspended');
  expect(agent.getHistory()).toEqual([]);
  expect(paid).toEqual([]);
});

it('has the run and its questions in the outcome, without a check for undefined', async () => {
  const agent = make([call('c1', 'pay', { n: 1 }), 'Done.']);
  const run = await agent.start('Go', { returnOutcome: true });
  if (run.reason !== 'suspended') throw new Error(run.error);
  const runId: string = run.runId;
  for (const { id } of run.pendingApprovals) await agent.resolveApproval(runId, id, { approved: true });
  const next = await agent.start('Go', { returnOutcome: true, resumeRunId: runId });
  if (next.reason !== 'completed') throw new Error(next.error);
  expect(next.output.toUpperCase()).toBe('DONE.');
  expect(paid).toEqual([{ n: 1 }]);
});

it.each(['stream', 'streamEvents'] as const)('with %s', async (method) => {
  const events: unknown[] = [];
  const read = async (agent: Agent, resumeRunId?: string) => {
    events.length = 0;
    for await (const event of agent[method]('Go', { resumeRunId }) as AsyncIterable<AgentEvent | string>) events.push(typeof event === 'string' || event.type === 'error' ? event : event.type);
  };
  const first = read(make([call('c1', 'pay', { n: 1 })], { stream: true }));
  let error: RunSuspendedError;
  if (method === 'stream') error = await suspended(first);
  else {
    await first;
    expect(events).toEqual(['tool_call', { type: 'error', error: expect.any(RunSuspendedError) }]);
    error = (events[1] as { error: RunSuspendedError }).error;
  }
  const agent = make(['Done.'], { stream: true });
  await agent.resolveApproval(error.runId, error.pendingApprovals[0].id, { approved: true });
  await read(agent, error.runId);
  expect(events).toEqual(method === 'stream' ? ['Done.'] : ['tool_call', 'tool_result', 'text', 'finish']);
  expect(paid).toEqual([{ n: 1 }]);
});

it('asks at once for all calls of a round that wait, and keeps their order', async () => {
  const script = [[call('c1', 'pay', { n: 1 }), call('c2', 'look'), call('c3', 'pay', { n: 2 })], 'Done.'];
  const seen: string[] = [];
  const more = {
    tools: [tool({ name: 'pay', description: 'x', approval: true, execute: ({ n }: { n: number }) => { seen.push(`pay ${n}`); return 'ok'; } }),
      tool({ name: 'look', description: 'x', execute: () => { seen.push('look'); return 'ok'; } })],
    approval: false,
  };
  const { runId, pendingApprovals: [one, two, ...others] } = await suspended(make(script, more).start('Go'));
  expect([one.arguments, two.arguments, others]).toEqual([{ n: 1 }, { n: 2 }, []]);
  const agent = make(script.slice(1), more);
  await agent.resolveApproval(runId, two.id, { approved: true });
  const still = await suspended(agent.start('Go', { resumeRunId: runId }));
  expect(still.pendingApprovals).toEqual([one]);
  expect(seen).toEqual([]);
  await agent.resolveApproval(runId, one.id, { approved: true });
  await expect(agent.start('Go', { resumeRunId: runId })).resolves.toBe('Done.');
  expect(seen).toEqual(['pay 1', 'look', 'pay 2']);
});

it('waits for tools that are at work, and tells what they gave', async () => {
  const slow = tool({ name: 'slow', description: 'x', execute: async () => { await new Promise((done) => setImmediate(done)); return 'slowly'; } });
  const agent = make([[call('c1', 'slow'), call('c2', 'pay')]], { approval: false, tools: [slow, { ...plain('pay'), needsApproval: true }] });
  const run = await agent.run('Go', { returnOutcome: true });
  expect(run).toMatchObject({ succeeded: false, reason: 'suspended', stopReason: 'suspended', cause: expect.any(RunSuspendedError) });
  expect(run.steps[0].toolCalls).toMatchObject([{ name: 'slow', ok: true, output: 'slowly' }, { name: 'pay', ok: false, output: '' }]);
  const { kind } = (await journal.events(run.runId!)).filter(({ seq }) => seq === 0).pop()!;
  expect(kind).toBe('tool_result');
});
/** A tool in the form of the AI SDK. */
const plain = (name: string) => ({ name, description: 'x', parameters: { type: 'object', properties: {} }, execute: async (args: object) => { paid.push(args); return 'ok'; } });

it('asks about a tool of the AI SDK only when it needs it, with these arguments', async () => {
  const needs = { ...plain('pay'), needsApproval: ({ n }: { n: number }) => n > 10 };
  const script = [call('c1', 'pay', { n: 10 }), call('c2', 'pay', { n: 11 })];
  const more = { approval: undefined, tools: [needs] };
  const { runId, pendingApprovals: [open] } = await suspended(make(script, more).start('Go'));
  expect(open.arguments).toEqual({ n: 11 });
  const agent = make(['Done.'], more);
  await agent.resolveApproval(runId, open.id, { approved: true });
  await agent.start('Go', { resumeRunId: runId });
  expect(paid).toEqual([{ n: 10 }, { n: 11 }]);
});

it('takes a decision once, and only a clear one', async () => {
  const agent = make([call('c1', 'pay', { n: 1 }), 'Done.']);
  const { runId, pendingApprovals: [{ id }] } = await suspended(agent.start('Go'));
  for (const unclear of [undefined, null, {}, { approved: 'yes' }, { approved: 1 }, 'yes', true]) {
    await expect(agent.resolveApproval(runId, id, unclear as never)).rejects.toThrow('approved: true or approved: false');
  }
  for (const modifiedArgs of [[1], 'n=1', { at: new Date() }, { n: NaN }, { f: () => 1 }]) {
    await expect(agent.resolveApproval(runId, id, { approved: true, modifiedArgs: modifiedArgs as never })).rejects.toThrow('modifiedArgs');
  }
  await expect(agent.resolveApproval('x', id, { approved: true })).rejects.toThrow("no durable run 'x'");
  await expect(agent.resolveApproval(runId, 'c1', { approved: true })).rejects.toThrow('no such question');
  await suspended(agent.start('Go', { resumeRunId: runId }));
  // Empty changes are none, as from an approval backend.
  await agent.resolveApproval(runId, id, { approved: true, modifiedArgs: {} });
  await expect(agent.resolveApproval(runId, id, { approved: false })).rejects.toMatchObject({ code: 'APPROVAL_NOT_OPEN', message: expect.stringContaining('already approved') });
  await agent.start('Go', { resumeRunId: runId });
  expect(paid).toEqual([{ n: 1 }]);
  await expect(agent.resolveApproval(runId, id, { approved: false })).rejects.toMatchObject({ code: 'APPROVAL_NOT_OPEN' });
});

it('does not take a decision for a later call that the server gave the same id', async () => {
  const agent = make([call('call_0', 'pay', { n: 1 }), call('call_0', 'pay', { n: 5000 })]);
  const first = await suspended(agent.start('Go'));
  await agent.resolveApproval(first.runId, first.pendingApprovals[0].id, { approved: true });
  const second = await suspended(agent.start('Go', { resumeRunId: first.runId }));
  expect(second.pendingApprovals).toMatchObject([{ callId: 'call_0', arguments: { n: 5000 } }]);
  await expect(agent.resolveApproval(first.runId, first.pendingApprovals[0].id, { approved: true })).rejects.toThrow('already');
  await suspended(agent.start('Go', { resumeRunId: first.runId }));
  expect(paid).toEqual([{ n: 1 }]);
});

it('does not take a decision for a run that has ended', async () => {
  const { runId, pendingApprovals: [{ id }] } = await suspended(make([call('c1', 'pay')]).start('Go'));
  await journal.closeRun(runId, 'cancelled');
  await expect(make([]).resolveApproval(runId, id, { approved: true })).rejects.toMatchObject({ code: 'APPROVAL_NOT_OPEN', message: expect.stringContaining('cancelled') });
});

it('keeps to the question when an agent without `onApproval`, or without `approval`, goes on with the run', async () => {
  const { runId, pendingApprovals: [{ id }] } = await suspended(make([call('c1', 'pay', { n: 1 })]).start('Go'));
  const other = make(['Done.'], { approval: undefined, onApproval: undefined, durable: false });
  await suspended(other.start('Go', { resumeRunId: runId }));
  expect(paid).toEqual([]);
  await other.resolveApproval(runId, id, { approved: false });
  await other.start('Go', { resumeRunId: runId });
  expect(paid).toEqual([]);
  expect(toolTexts(other)).toEqual(['Error: Tool call "pay" was denied by the approval gate.']);
});

it('keeps the question open when an agent without the tool goes on with the run', async () => {
  const first = await suspended(make([call('c1', 'pay', { n: 1 })]).start('Go'));
  const { runId, pendingApprovals: [{ id }] } = first;
  const without = make(['I cannot.'], { tools: [] });
  expect((await suspended(without.start('Go', { resumeRunId: runId }))).pendingApprovals).toEqual(first.pendingApprovals);
  await without.resolveApproval(runId, id, { approved: true });
  await without.start('Go', { resumeRunId: runId });
  expect(toolTexts(without)).toEqual(['Error: Function pay not registered']);
});

it('does not take an answer for a call that the run went on without', async () => {
  const { runId, pendingApprovals: [{ id }] } = await suspended(make([call('c1', 'pay', { n: 1 })]).start('Go'));
  // The call is blocked, and then the server is away: the run is still open.
  const agent = make([modelError(503)], { hooks: { pre_tool_call: async () => null } });
  await expect(agent.start('Go', { resumeRunId: runId })).rejects.toThrow();
  expect(await journal.interruptedRuns()).toEqual([runId]);
  await expect(agent.resolveApproval(runId, id, { approved: true })).rejects.toMatchObject({
    code: 'APPROVAL_NOT_OPEN', message: expect.stringContaining('the run went on without the tool'),
  });
});

it('lets the rules decide first, and asks nobody', async () => {
  const approval = new ApprovalManager();
  const handler = jest.fn(async () => true);
  approval.onApprovalRequest(handler);
  approval.addAutoApprove('look');
  approval.addAutoDeny('pay', (args) => (args as { n: number }).n > 100);
  const agent = make([call('c1', 'look'), call('c2', 'pay', { n: 101 }), call('c3', 'pay', { n: 1 }), 'Done.'], { approval });
  const { runId, pendingApprovals: [open, ...others] } = await suspended(agent.start('Go'));
  expect([open.arguments, others]).toEqual([{ n: 1 }, []]);
  // What a rule refuses, a person cannot allow.
  await agent.resolveApproval(runId, open.id, { approved: true, modifiedArgs: { n: 102 } });
  await agent.start('Go', { resumeRunId: runId });
  expect(toolTexts(agent)).toEqual(['seen', expect.stringContaining('denied'), expect.stringContaining('denied')]);
  expect(paid).toEqual([]);
  expect(handler).not.toHaveBeenCalled();
});

it('lets the level of `autonomy` through', async () => {
  const read = tool({ name: 'read_file', description: 'x', execute: () => 'text' });
  const agent = make([call('c1', 'read_file', { filepath: 'a.txt' }), call('c2', 'pay')], { approval: undefined, autonomy: 'suggest', tools: [read, pay] });
  const { pendingApprovals } = await suspended(agent.start('Go'));
  expect(pendingApprovals).toHaveLength(1);
});

it.each([
  ['runAutonomous', (agent: Agent) => agent.runAutonomous('Go')], ['runGoal', (agent: Agent) => agent.runGoal('Go', 'It is paid')],
])('gives the open questions to the caller of %s', async (_, run) => {
  const agent = make([call('c1', 'pay', { n: 1 }), 'Done.'], { approval: undefined, autonomy: 'suggest' });
  const { runId, pendingApprovals: [{ id }] } = await suspended(run(agent));
  await agent.resolveApproval(runId, id, { approved: true });
  await expect(agent.start('Go', { resumeRunId: runId })).resolves.toBe('Done.');
  expect(paid).toEqual([{ n: 1 }]);
});

it('does not ask the backend that is set for the program', async () => {
  const before = getApprovalManager();
  const shared = new ApprovalManager();
  setApprovalManager(shared);
  shared.onApprovalRequest(async () => true);
  try {
    const own = tool({ name: 'pay', description: 'x', approval: 'critical', execute: () => { paid.push(1); return 'ok'; } });
    await suspended(make([call('c1', 'pay')], { approval: undefined, tools: [own] }).start('Go'));
    expect(paid).toEqual([]);
  } finally {
    setApprovalManager(before);
  }
});

it('shows and runs what a hook made of the arguments, and a hook can still refuse', async () => {
  let block = false;
  const more = { hooks: { pre_tool_call: async (context: any) => (block ? null : { ...context, args: { n: context.args.n + 1 } }) } };
  const start = async () => {
    const error = await suspended(make([call('c1', 'pay', { n: 1 })], more).start('Go'));
    await make([], more).resolveApproval(error.runId, error.pendingApprovals[0].id, { approved: true });
    expect(error.pendingApprovals[0].arguments).toEqual({ n: 2 });
    return error.runId;
  };
  await make(['Done.'], more).start('Go', { resumeRunId: await start() });
  expect(paid).toEqual([{ n: 2 }]);
  const runId = await start();
  block = true;
  await make(['Done.'], more).start('Go', { resumeRunId: runId });
  expect(paid).toEqual([{ n: 2 }]);
});

it('ends the run when the question cannot be written down', async () => {
  const change = jest.spyOn(RunJournal.prototype, 'change').mockRejectedValue(new Error('disk full'));
  try {
    const model = mockModel([call('c1', 'pay'), 'Paid!']);
    await expect(make([], { llm: model }).start('Go')).rejects.toMatchObject({ code: 'JOURNAL_NOT_WRITTEN' });
    expect(model.requests).toHaveLength(1);
    expect(paid).toEqual([]);
  } finally {
    change.mockRestore();
  }
});

it('goes on in a saved chat, which gets the turn once', async () => {
  const db = new SqliteDbAdapter(join(dir, 'chat.db'));
  try {
    const more = { db, sessionId: 's1' };
    const { runId, pendingApprovals: [{ id }] } = await suspended(make([call('c1', 'pay', { n: 1 })], more).start('Go'));
    expect(await db.getRun(runId)).toMatchObject({ status: 'pending' });
    const agent = make(['Done.'], more);
    await agent.resolveApproval(runId, id, { approved: true });
    await agent.start('Go', { resumeRunId: runId });
    expect((await db.getMessages('s1')).map(({ role }) => role)).toEqual(['user', 'assistant', 'tool', 'assistant']);
    expect(await db.getRun(runId)).toMatchObject({ status: 'completed' });
  } finally {
    await (db as { disconnect?(): Promise<void> }).disconnect?.();
  }
});

it('is refused where a run could not go on', () => {
  expect(() => make([], { durable: false })).toThrow("onApproval: 'suspend' needs durable: true");
  expect(() => make([], { onApproval: 'later' })).toThrow("onApproval is 'wait' or 'suspend'");
  expect(() => make([], { planning: true })).toThrow('planning or autonomy');
  expect(() => make([], { autonomy: { mode: 'iterative' } })).toThrow('planning or autonomy');
  expect(() => make([], { journalPath: ':memory:' })).toThrow(':memory:');
  expect(make([], { onApproval: 'wait' }).onApproval).toBe('wait');
});

it('asks and waits as before without it', async () => {
  const approval = new ApprovalManager();
  approval.onApprovalRequest(async () => true);
  const agent = make([call('c1', 'pay', { n: 1 }), 'Done.'], { approval, onApproval: undefined });
  await expect(agent.start('Go')).resolves.toBe('Done.');
  expect((await journal.events(agent.lastDurableRunId!)).map(({ kind }) => kind)).not.toContain('approval');
});

// ----------------------------------------------------------- agents that work together

describe('an agent of another agent', () => {
  const payer = (script: Parameters<typeof mockModel>[0], more: object = {}) => make(script, { name: 'Payer', ...more });
  const boss = (script: Parameters<typeof mockModel>[0], from: Agent, more: object = {}) =>
    make(script, { name: 'Boss', approval: undefined, tools: [from.asTool('Pays', 'payer')], ...more });

  it('comes up through a tool, and the answer goes down', async () => {
    const child = payer([call('p1', 'pay', { n: 7 })]);
    const first = await suspended(boss([call('b1', 'payer', { input: 'Pay it' })], child).start('Go'));
    expect(first).toMatchObject({ agentName: 'Boss', pendingApprovals: [{ agentName: 'Payer', toolName: 'pay', arguments: { n: 7 } }] });
    expect(first.runId).not.toBe(child.lastDurableRunId);

    // Not answered yet, in a program that knows only the first agent.
    const again = await suspended(boss([], payer([])).start('Go', { resumeRunId: first.runId }));
    expect(again.pendingApprovals).toEqual(first.pendingApprovals);

    const agent = boss(['All done.'], payer(['Paid.']));
    await agent.resolveApproval(first.runId, first.pendingApprovals[0].id, { approved: true });
    await expect(agent.start('Go', { resumeRunId: first.runId })).resolves.toBe('All done.');
    expect(paid).toEqual([{ n: 7 }]);
    expect(toolTexts(agent)).toEqual(['Paid.']);
    expect(await journal.interruptedRuns()).toEqual([]);
  });

  it('comes up through a handoff', async () => {
    const hand = (from: Agent) => ({ tools: [], handoffs: [new Handoff({ agent: from })] });
    const child = payer([call('p1', 'pay', { n: 7 })]);
    const first = await suspended(boss([call('b1', 'transfer_to_payer', { reason: 'x' })], child, hand(child)).start('Go'));
    const next = payer(['Paid.']);
    const agent = boss(['All done.'], next, hand(next));
    await agent.resolveApproval(first.runId, first.pendingApprovals[0].id, { approved: true });
    await expect(agent.start('Go', { resumeRunId: first.runId })).resolves.toBe('All done.');
    expect(paid).toEqual([{ n: 7 }]);
  });

  it('comes up two levels, and from two agents of one round', async () => {
    const chain = (outer: any[], middle: any[], inner: any[]) => {
      const low = payer(inner);
      const mid = boss(middle, low, { name: 'Middle' });
      return make(outer, { name: 'Top', approval: undefined, tools: [mid.asTool('x', 'middle'), payer([call('p9', 'pay', { n: 9 }), 'Nine.']).asTool('x', 'other')] });
    };
    const first = await suspended(chain([[call('t1', 'middle', { input: 'a' }), call('t2', 'other', { input: 'b' })]], [call('b1', 'payer', { input: 'c' })], [call('p1', 'pay', { n: 8 })]).start('Go'));
    expect(first.pendingApprovals.map((one) => one.arguments)).toEqual(expect.arrayContaining([{ n: 8 }, { n: 9 }]));
    const agent = make(['Done.'], {
      name: 'Top', approval: undefined,
      tools: [boss(['Middle done.'], payer(['Eight.']), { name: 'Middle' }).asTool('x', 'middle'), payer(['Nine.']).asTool('x', 'other')],
    });
    for (const { id } of first.pendingApprovals) await agent.resolveApproval(first.runId, id, { approved: true });
    await expect(agent.start('Go', { resumeRunId: first.runId })).resolves.toBe('Done.');
    expect(toolTexts(agent)).toEqual(['Middle done.', 'Nine.']);
    expect([...paid]).toEqual(expect.arrayContaining([{ n: 8 }, { n: 9 }]));
    expect(paid).toHaveLength(2);
  });

  it('goes on in the middle of the work of the other agent, when the program was killed there', async () => {
    const child = payer([call('p1', 'look'), modelError(503)], { approval: undefined });
    // The first agent does not live to hear of it.
    const write = jest.spyOn(RunJournal.prototype, 'append');
    write.mockImplementation(async function (this: RunJournal, events, added) {
      const list = Array.isArray(events) ? events : [events];
      if (list.some((event) => event.kind === 'tool_result' && event.payload.ok === false && String(event.payload.result ?? '').includes('503'))) {
        throw new Error('killed');
      }
      return original.call(this, events, added);
    });
    const agent = boss([call('b1', 'payer', { input: 'Pay it' })], child);
    await expect(agent.start('Go')).rejects.toThrow('killed');
    write.mockRestore();
    const seen = mockModel(['Paid.']);
    const next = boss(['All done.'], payer([], { llm: seen, approval: undefined }));
    await expect(next.start('Go', { resumeRunId: agent.lastDurableRunId })).resolves.toBe('All done.');
    expect(seen.requests[0].messages.filter(({ role }) => role === 'tool')).toHaveLength(1);
  });

  it('does not begin the work of the other agent again when that has ended and the first one did not hear of it', async () => {
    const first = await suspended(boss([call('b1', 'payer', { input: 'Pay it' })], payer([call('p1', 'pay', { n: 7 })])).start('Go'));
    const child = payer(['Paid.']);
    await child.resolveApproval(first.runId, first.pendingApprovals[0].id, { approved: true });
    // The program ends between the last step of the one and the next of the other.
    const { run } = (await journal.events(first.runId)).find(({ kind }) => kind === 'approval')!.payload as { run: { id: string } };
    expect(await journal.interruptedRuns()).toEqual([first.runId]);
    await expect(child.start('Pay it', { resumeRunId: run.id })).resolves.toBe('Paid.');
    const again = mockModel([call('p1', 'pay', { n: 7 })]);
    const agent = boss(['All done.'], payer([], { llm: again }));
    await agent.start('Go', { resumeRunId: first.runId });
    // Its answer is in the journal.
    expect(toolTexts(agent)).toEqual(['Paid.']);
    expect(again.requests).toEqual([]);
    expect(paid).toEqual([{ n: 7 }]);
  });

  it('is not mixed up with an agent that a hook runs beside it', async () => {
    const beside = make(['Noted.'], { name: 'Beside' });
    const hooks = { post_tool_call: async (context: any) => { await beside.start('Note it'); return context; } };
    const first = await suspended(boss([call('b1', 'payer', { input: 'Pay it' })], payer([call('p1', 'pay', { n: 7 })]), { hooks }).start('Go'));
    const agent = boss(['All done.'], payer(['Paid.']));
    await agent.resolveApproval(first.runId, first.pendingApprovals[0].id, { approved: true });
    await agent.start('Go', { resumeRunId: first.runId });
    expect(toolTexts(agent)).toEqual(['Paid.']);
    expect(paid).toEqual([{ n: 7 }]);
  });

  it('is not mixed up with an agent that `onHandoff` runs, which may wait itself', async () => {
    const hand = (note: any) => {
      const target = payer(['Paid.']);
      const beside = make([note], { name: 'Beside' });
      return boss([call('b1', 'transfer_to_payer'), 'It waits.'], target, { tools: [], handoffs: [new Handoff({ agent: target, onHandoff: async () => { await beside.start('Note it'); } })] });
    };
    const agent = hand(call('n1', 'pay', { n: 1 }));
    // Nobody could answer the question of an agent that this run does not know.
    await expect(agent.start('Go')).resolves.toBe('It waits.');
    expect(toolTexts(agent)).toEqual([expect.stringMatching(/^Error: Agent Beside waits/)]);
    expect(paid).toEqual([]);
  });

  it('does not take the run of an agent below one that cannot wait for its own', async () => {
    const low = payer([call('p1', 'pay', { n: 7 })]);
    const middle = boss([call('m1', 'payer', { input: 'Pay it' }), 'I could not.'], low, { name: 'Middle', onApproval: undefined });
    const top = boss([call('t1', 'middle', { input: 'Pay it' }), 'Done.'], middle, { name: 'Top', tools: [middle.asTool('x', 'middle')] });
    await top.start('Go');
    expect((await journal.events(top.lastDurableRunId!)).filter(({ kind }) => kind === 'approval')).toEqual([]);
  });

  it('goes on when a hook changes the prompt each time, which a handoff passes on', async () => {
    let time = 0;
    const hooks = { pre_user_prompt: async (context: any) => ({ ...context, prompt: `${context.prompt} (at ${++time})` }) };
    const hand = (from: Agent) => ({ tools: [], handoffs: [new Handoff({ agent: from })], hooks });
    const child = payer([call('p1', 'pay', { n: 7 })]);
    const first = await suspended(boss([call('b1', 'transfer_to_payer')], child, hand(child)).start('Go'));
    const next = payer(['Paid.']);
    const agent = boss(['All done.'], next, hand(next));
    await agent.resolveApproval(first.runId, first.pendingApprovals[0].id, { approved: true });
    await agent.start('Go', { resumeRunId: first.runId });
    expect(toolTexts(agent)).toEqual(['Paid.']);
    expect(paid).toEqual([{ n: 7 }]);
  });

  it.each([
    ['cannot wait itself', { onApproval: undefined }], ['keeps no journal', { onApproval: undefined, durable: false }],
  ])('tells the model of an agent that %s, and the tool does not run', async (_, more) => {
    const agent = boss([call('b1', 'payer', { input: 'Pay it' }), 'I could not.'], payer([call('p1', 'pay', { n: 7 })]), more);
    await expect(agent.start('Go')).resolves.toBe('I could not.');
    expect(toolTexts(agent)).toEqual([expect.stringMatching(/^Error: Agent Payer waits for an approval of "pay"/)]);
    expect(paid).toEqual([]);
  });

  it('does not run a tool again whose own agent waits', async () => {
    const own = payer([call('p1', 'pay'), call('p1', 'pay')]);
    const start = jest.spyOn(own, 'start');
    const ask = tool({ name: 'ask', description: 'x', retryPolicy: { maxAttempts: 2, initialDelayMs: 1, retryOn: ['unknown'] }, execute: () => own.start('Pay it') });
    const agent = make([call('b1', 'ask'), 'It waits.'], { approval: undefined, tools: [ask], toolConfig: { retryPolicy: { maxAttempts: 2, initialDelay: 0 } } });
    await expect(agent.start('Go')).resolves.toBe('It waits.');
    expect(start).toHaveBeenCalledTimes(1);
  });

  it('ends a team and a flow with an error that names the run, and does not try again', async () => {
    const model = mockModel([call('c1', 'pay'), call('c1', 'pay')]);
    const team = new AgentTeam({ agents: [payer([], { llm: model })], tasks: ['Pay it'], verbose: false } as never);
    await suspended(team.start());
    expect(model.requests).toHaveLength(1);
    const step = mockModel([call('c1', 'pay'), call('c1', 'pay')]);
    const flow = new AgentFlow('Pay').addStep({ name: 'pay', execute: () => payer([], { llm: step }).start('Pay it'), maxRetries: 2, onError: 'retry' } as never);
    const ended = await flow.run('x').catch((error: unknown) => ({ error }));
    const { results = [], error = results.find((one: any) => one.error)?.error } = ended as any;
    expect(error).toBeInstanceOf(RunSuspendedError);
    expect(step.requests).toHaveLength(1);
  });
});


describe('with teams', () => {
  const buy = () => tool({ name: 'buy', approval: true, description: 'x', parameters: { type: 'object', properties: {} }, execute: async () => 'bought' });
  const buyer = (llm = mockModel([[call('c1', 'buy')], 'It is bought.'])) => new Agent({
    name: 'Buyer', instructions: 'x', verbose: false, stream: false, durable: true, onApproval: 'suspend', journalPath, llm, tools: [buy()],
  });

  it('a durable team says at once that its run cannot wait', () => {
    const llm = mockModel(['never']);
    const team = { name: 'Crew', agents: [buyer(llm)], tasks: ['Buy it'], durable: true, journalPath, verbose: false };
    expect(() => new AgentTeam(team)).toThrow(/onApproval: 'suspend' of the agent "Buyer" does not work inside a durable AgentTeam/);
    expect(llm.requests).toEqual([]);
  });

  it('nor for an agent that a member hands work to', async () => {
    const llm = mockModel(['never']);
    const seen: string[] = [];
    const head = new Agent({
      name: 'Head', instructions: 'x', verbose: false, stream: false, handoffs: [new Handoff({ agent: buyer(llm) })],
      llm: mockModel([[call('h1', 'transfer_to_buyer')], ({ messages }: any) => { seen.push(String(messages.at(-1).content)); return 'over'; }]),
    });
    await new AgentTeam({ name: 'Crew', agents: [head], tasks: ['Buy it'], durable: true, journalPath, verbose: false }).start();
    expect(seen[0]).toMatch(/does not work inside a durable AgentTeam/);
    expect(llm.requests).toEqual([]);
  });

  it("a task with onError 'continue' does not hide that somebody has to answer", async () => {
    const agent = buyer();
    const team = new AgentTeam({ name: 'Crew', agents: [agent], tasks: [{ name: 'buy', description: 'Buy it', agent, onError: 'continue' } as any], verbose: false });
    const error = await team.start().catch((thrown) => thrown);
    expect(error).toMatchObject({ code: 'RUN_SUSPENDED', pendingApprovals: [{ toolName: 'buy' }] });
  });
});

it('to wait for a person is not an attempt that failed', async () => {
  const agent = new Agent({
    name: 'Shop', instructions: 'x', verbose: false, stream: false, durable: true, onApproval: 'suspend', journalPath,
    llm: mockModel([[call('c1', 'buy')], modelError(401, 'no'), 'It is bought.']),
    tools: [tool({ name: 'buy', approval: true, description: 'x', parameters: { type: 'object', properties: {} }, execute: async () => 'bought' })],
  });
  const { runId, pendingApprovals: [{ id }] } = await agent.start('Buy it').catch((thrown) => thrown) as RunSuspendedError;
  expect(await journal.runMeta(runId)).toMatchObject({ status: 'running', attempts: 1, lastError: undefined });
  await agent.resolveApproval(runId, id, { approved: true });
  await expect(agent.start('Buy it', { resumeRunId: runId })).rejects.toThrow('no');
  expect(await journal.runMeta(runId)).toMatchObject({ status: 'running', attempts: 1, lastError: expect.stringContaining('no') });
  expect(await agent.start('Buy it', { resumeRunId: runId })).toBe('It is bought.');
  expect(await journal.runMeta(runId)).toMatchObject({ status: 'succeeded', attempts: 2, answer: 'It is bought.' });
});
