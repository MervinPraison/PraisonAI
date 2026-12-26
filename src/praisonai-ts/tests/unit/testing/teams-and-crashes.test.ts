/** `praisonai/testing`: a team that was made elsewhere, and a program that dies in the middle. */
import { mkdtempSync, readdirSync, rmSync } from 'fs';
import { tmpdir } from 'os';
import { join } from 'path';
import { Agent, AgentTeam } from '../../../src/agent';
import { AgentFlow, Parallel } from '../../../src/workflows';
import { RunJournal } from '../../../src/runtime';
import { tool } from '../../../src/tools';
import { db } from '../../../src/db';
import {
  allowModelRequests, crash, expectToolCalled, mockAgents, mockModel, toolCall, untilCrash, type ScriptEntry,
} from '../../../src/testing';

beforeAll(() => allowModelRequests(false));
afterAll(() => allowModelRequests(true));

const quiet = { verbose: false, stream: false, instructions: 'x' };
const make = (name: string, extra: object = {}) => new Agent({ ...quiet, name, llm: 'gpt-4o-mini', ...extra } as any);

describe('mockAgents', () => {
  it('gives each agent of a team its own script', async () => {
    const save = jest.fn(() => 'saved');
    const team = new AgentTeam({
      agents: [make('researcher'), make('writer', { llm: 'anthropic/claude-sonnet-5-5', tools: [tool({ name: 'save', description: 'x', execute: save })] })],
      tasks: ['Find facts', 'Write it'], verbose: false,
    });
    const models = mockAgents(team, { researcher: 'Three facts.', writer: [toolCall('save', { page: 1 }), 'Saved.'] });
    expect(await team.start()).toEqual(['Three facts.', 'Saved.']);
    expect(models.writer.requests[0].prompt).toContain('Three facts.');
    expectToolCalled(models.writer, 'save', { page: 1 });
    models.researcher.assertComplete();
  });

  it('scripts the manager of a hierarchical team', async () => {
    const team = new AgentTeam({ agents: [make('a'), make('b')], tasks: ['One', 'Two'], process: 'hierarchical', managerLlm: 'gpt-4o', verbose: false });
    const pick = (task_id: number, agent_name: string) => JSON.stringify({ task_id, agent_name, action: 'execute' });
    const models = mockAgents(team, { Manager: [pick(1, 'a'), pick(0, 'b')], a: 'A did two.', b: 'B did one.' });
    expect(await team.start()).toEqual(['B did one.', 'A did two.']);
    models.Manager.assertComplete();
  });

  it('works for the agents of a flow, and for one agent', async () => {
    const [a, b] = [make('a'), make('b')];
    mockAgents([a, b], { a: 'from a', b: 'from b' });
    const { output } = await new AgentFlow({ name: 'f', steps: [new Parallel([a, b])] }).run('go');
    expect(JSON.stringify(output)).toMatch(/from a.*from b/);
    mockAgents(a, { a: 'alone' });
    expect(await a.start('x')).toBe('alone');
  });

  it('lets no agent ask a real model, and knows no other names', async () => {
    const team = new AgentTeam({ agents: [make('a'), make('b')], tasks: ['One', 'Two'], verbose: false });
    expect(() => mockAgents(team, { c: 'x' })).toThrow('there is no agent "c". Agents: a, b.');
    mockAgents(team, { a: 'done' });
    await expect(team.start()).rejects.toThrow('ran out of replies');
  });
});

describe('untilCrash', () => {
  let dir: string;
  let journalPath: string;
  let paid: string[];
  let onPay: () => unknown;
  beforeEach(() => {
    dir = mkdtempSync(join(tmpdir(), 'crash-'));
    journalPath = join(dir, 'journal.db');
    paid = [];
    onPay = () => undefined;
  });
  afterEach(() => rmSync(dir, { recursive: true, force: true }));

  const payer = (script: ScriptEntry[], extra: object = {}) => new Agent({
    ...quiet, name: 'payer', llm: mockModel(script), durable: true, journalPath,
    tools: ['pay', 'mail'].map((name) => tool({
      name, description: 'x', execute: async () => { paid.push(name); if (name === 'pay') await onPay(); return `${name} done`; },
    })),
    ...extra,
  } as any);
  const kinds = async (runId: string) => {
    const journal = new RunJournal(journalPath);
    const events = await journal.events(runId);
    const { status } = (await journal.runMeta(runId))!;
    const open = await journal.interruptedRuns();
    await journal.close();
    return { status, open: open.includes(runId), kinds: events.map(({ kind }) => kind) };
  };

  it.each([true, false])('dies after a tool: its result is written, and it does not run again (stream: %s)', async (stream) => {
    const [runId] = await untilCrash(() => payer([toolCall('pay'), crash], { stream }).start('Pay'));
    expect(await kinds(runId)).toEqual({ status: 'running', open: true, kinds: ['model_decision', 'tool_call', 'tool_result', 'iteration'] });
    expect(await payer(['Paid.']).start('Pay', { resumeRunId: runId })).toBe('Paid.');
    expect(paid).toEqual(['pay']);
  });

  it('dies inside a tool: nobody knows whether it did its work', async () => {
    onPay = crash;
    const [runId] = await untilCrash(() => payer([toolCall('pay')]).start('Pay'));
    expect(await kinds(runId)).toMatchObject({ open: true, kinds: ['model_decision', 'tool_call'] });
    const after = mockModel((request) => request.toolResults[0].content as string);
    expect(await payer([], { llm: after }).start('Pay', { resumeRunId: runId })).toContain('"not_safely_resumable":true');
    expect(paid).toEqual(['pay']);
  });

  it('writes nothing for a tool that ends after the crash', async () => {
    let end!: () => void;
    const slow = new Promise<void>((resolve) => { end = resolve; });
    const mail = tool({ name: 'mail', description: 'x', execute: async () => { await slow; return 'sent'; } });
    const pay = tool({ name: 'pay', description: 'x', execute: () => crash() });
    const [runId] = await untilCrash(() => payer([[toolCall('mail'), toolCall('pay')]], { tools: [mail, pay] }).start('Pay'));
    const before = await kinds(runId);
    end();
    await new Promise((resolve) => { setImmediate(resolve); });
    expect(await kinds(runId)).toEqual(before);
    expect(before.kinds).not.toContain('tool_result');
  });

  it('runs no hook and no catch, and saves nothing', async () => {
    const heard: string[] = [];
    const chats = join(dir, 'chats.db');
    await untilCrash(async () => {
      const agent = payer([toolCall('pay'), crash], { db: db(`sqlite:${chats}`), sessionId: 's', hooks: { agent_complete: () => { heard.push('hook'); }, run_completed: () => { heard.push('hook'); } } });
      await agent.start('Pay').catch(() => heard.push('catch')).finally(() => heard.push('finally'));
    });
    expect(heard).toEqual([]);
    expect(await db(`sqlite:${chats}`).getMessages('s')).toEqual([]);
  });

  it('can crash again while it resumes, also with fake timers', async () => {
    jest.useFakeTimers();
    try {
      const [first] = await untilCrash(() => payer([toolCall('pay'), crash]).start('Pay'));
      const [second] = await untilCrash(() => payer([toolCall('mail'), crash]).start('Pay', { resumeRunId: first }));
      expect(second).toBe(first);
      expect(await payer(['Done.']).start('Pay', { resumeRunId: first })).toBe('Done.');
      expect(paid).toEqual(['pay', 'mail']);
    } finally {
      jest.useRealTimers();
    }
  });

  it('stops every agent of a team at once, and only that team', async () => {
    let bAsked!: () => void;
    const bAtWork = new Promise<void>((resolve) => { bAsked = resolve; });
    const later = jest.fn(() => 'never');
    const team = () => new AgentTeam({
      agents: [
        payer([toolCall('pay')], { name: 'a' }),
        payer([() => { bAsked(); return toolCall('mail'); }, later], { name: 'b' }),
      ],
      tasks: ['A', 'B'], process: 'parallel', verbose: false,
    });
    onPay = async () => { await bAtWork; await crash(); };
    const other = payer([() => toolCall('mail'), 'Mine.'], { journalPath: join(dir, 'other.db') });
    const [ids, answer] = await Promise.all([untilCrash(() => team().start()), other.start('Else')]);
    expect(answer).toBe('Mine.');
    expect(ids).toHaveLength(2);
    expect(later).not.toHaveBeenCalled();
    for (const id of ids) expect(await kinds(id)).toMatchObject({ status: 'running', open: true });
    // As after a real crash: the lock files are there, and nobody holds them.
    expect(readdirSync(`${journalPath}-locks`)).toHaveLength(2);
  });

  it('works without durable runs: no agent asks its model again', async () => {
    let end!: () => void;
    const slow = new Promise<void>((resolve) => { end = resolve; });
    onPay = () => slow;
    const later = jest.fn(() => 'never');
    const agent = (script: ScriptEntry[]) => payer(script, { durable: false });
    expect(await untilCrash(() => Promise.all([
      agent([toolCall('pay'), later]).start('Pay'),
      agent([toolCall('mail'), crash]).start('Mail'),
    ]))).toEqual([]);
    end();
    await new Promise((resolve) => { setImmediate(resolve); });
    expect(paid.sort()).toEqual(['mail', 'pay']);
    expect(later).not.toHaveBeenCalled();
  });

  it('says so when the program does not crash, fails, or is not one', async () => {
    await expect(untilCrash(() => payer(['Done.']).start('Pay'))).rejects.toThrow('without a crash()');
    await expect(untilCrash(() => { throw new Error('mine'); })).rejects.toThrow('mine');
    expect(() => crash()).toThrow('only in a program that untilCrash() runs');
  });
});
