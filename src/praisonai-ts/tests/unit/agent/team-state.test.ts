/** State, checkpoints and token reports of a team. Real HTTP and real files, no model. */
process.env.PRAISONAI_PARITY_SILENT = '1';

import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { startTeamModelServer, type SeenRequest, type TeamModelServer } from './team-model-server';
import { Agent } from '../../../src/agent/simple';
import { handoff } from '../../../src/agent/handoff';
import { AgentTeam, type AgentTeamConfig } from '../../../src/agent/team';
import { Task } from '../../../src/agent/types';
import { Logger } from '../../../src/utils/logger';

let server: TeamModelServer;
let answer: (request: SeenRequest) => string;
let warned: jest.SpyInstance;
const savedEnv = { ...process.env };

beforeEach(async () => {
  answer = ({ prompt }) => `did ${prompt.split('\n')[0]}`;
  server = await startTeamModelServer((request) => answer(request));
  Object.assign(process.env, {
    OPENAI_BASE_URL: server.url, OPENAI_API_KEY: 'dummy', PRAISON_VERBOSE: 'false',
    PRAISONAI_HOME: fs.mkdtempSync(path.join(os.tmpdir(), 'team-state-')),
  });
  warned = jest.spyOn(Logger, 'warnAlways').mockResolvedValue(undefined);
});
afterEach(async () => {
  fs.rmSync(process.env.PRAISONAI_HOME!, { recursive: true, force: true });
  process.env = { ...savedEnv };
  jest.restoreAllMocks();
  await server.close();
});

const agent = (name?: string, over: object = {}) => new Agent({ name, instructions: `You are ${name}.`, llm: 'gpt-4o-mini', stream: false, ...over });
const strings = (config: Partial<AgentTeamConfig> = {}) =>
  new AgentTeam({ agents: [agent('A'), agent('B'), agent('C')], tasks: ['one', 'two', 'three'], ...config });
const asked = () => server.seen.map(({ prompt }) => prompt);
/** A run that saves after each task and dies in `three`. */
const crash = async (team: AgentTeam, input?: string) => {
  team.onTaskComplete = () => team.saveSessionState('run-1');
  answer = ({ prompt }) => { if (prompt.startsWith('three')) throw new Error('unreachable'); return `did ${prompt.split('\n')[0]}`; };
  const stop = new AbortController();
  team.onTaskStart = (task) => { if (task.name === 'task_3' || task.name === 'last') stop.abort(); };
  await expect(team.start(input, { signal: stop.signal })).rejects.toMatchObject({ name: 'AbortError' });
  answer = ({ prompt }) => `did ${prompt.split('\n')[0]}`;
  server.seen.length = 0;
};

it('tells the model what an object given to start() holds', async () => {
  await strings({ tasks: ['one'] }).start({ topic: 'tea' } as any);
  expect(asked()).toEqual(['one\n\nContext: {"topic":"tea"}']);
});

describe('state', () => {
  it('has the methods Python has', () => {
    const team = strings();
    team.setState('topic', 'tea');
    team.updateState({ list: [1], none: undefined });
    expect([team.getState('topic'), team.getState('x'), team.getState('x', 3), team.getState('none', 3)]).toEqual(['tea', undefined, 3, undefined]);
    expect([team.hasState('topic'), team.hasState('x')]).toEqual([true, false]);
    expect([team.incrementState('n'), team.incrementState('n', 2), team.incrementState('m', 1, 10)]).toEqual([1, 3, 11]);
    expect(() => team.incrementState('topic')).toThrow(TypeError);
    expect([team.appendToState('list', 2), team.appendToState('list', 3, 2), team.appendToState('topic', 'jam')]).toEqual([[2, 3], [2, 3], ['tea', 'jam']]);
    expect([team.deleteState('m'), team.deleteState('m')]).toEqual([true, false]);
    const copy = team.getAllState();
    team.clearState();
    expect([Object.keys(copy).sort(), team.getAllState()]).toEqual([['list', 'n', 'none', 'topic'], {}]);
  });

  it('is there for the hooks and handlers of a run', async () => {
    const team: AgentTeam = strings({ hooks: { onTaskComplete: (task) => { team.appendToState('done', task.name); } } });
    await team.start();
    expect(team.getState('done')).toEqual(['task_1', 'task_2', 'task_3']);
    expect(team.getAllTasksStatus()).toEqual({ 0: 'completed', 1: 'completed', 2: 'completed' });
    expect(team.getTaskResult(1)).toMatchObject({ raw: 'did two', agent: 'B' });
    expect([team.getTaskStatus(9), team.getTaskResult(9)]).toEqual([undefined, undefined]);
  });
});

describe('checkpoints', () => {
  it.each([
    ['prompts', () => strings()],
    ['Task objects', () => {
      const [a, b] = [agent('A'), agent('B')];
      const first = new Task({ name: 'first', description: 'one', agent: a });
      const second = new Task({ name: 'second', description: 'two', agent: b, context: [first] });
      return new AgentTeam({ agents: [a, b], tasks: [first, second, new Task({ name: 'last', description: 'three', agent: a, context: [first, second] })] });
    }],
    ['a shared context', () => strings({ context: true })],
  ])('goes on where a run of %s stopped', async (what, make) => {
    const first = make();
    first.setState('topic', { of: 'tea' });
    await crash(first, 'be kind');

    const team = make();
    expect(await team.restoreSessionState('run-1')).toBe(true);
    expect(team.getState('topic')).toEqual({ of: 'tea' });
    expect(team.getAllTasksStatus()).toMatchObject({ 0: 'completed', 1: 'completed' });
    expect(team.getTaskResult(0)).toMatchObject({ raw: 'did one', agent: 'A' });
    expect(await team.start()).toEqual(['did one', 'did two', 'did three']);
    expect(asked()).toHaveLength(1);
    expect(asked()[0]).toMatch(/^three\n[\s\S]*Context: be kind/);
    expect(asked()[0]).toContain('did two');
    if (what !== 'prompts') expect(asked()[0]).toContain('did one');

    // The run after that is a new one.
    await team.start();
    expect(asked()).toHaveLength(4);
  });

  it('does not touch the tasks of a run that started during the restore', async () => {
    const make = () => strings();
    await crash(make());
    const team = make();
    const { readAnswer } = team as any;
    let run: Promise<unknown> | undefined;
    (team as any).readAnswer = (...args: unknown[]) => { run ??= team.start(); return readAnswer.apply(team, args); };
    await expect(team.restoreSessionState('run-1')).rejects.toThrow('cannot be used while the team is running');
    expect(await run).toEqual(['did one', 'did two', 'did three']);
    expect(asked()).toHaveLength(3);
    // Nothing of it is left for the next run either.
    await team.start();
    expect(asked()).toHaveLength(6);
  });

  it('goes on with long answers in a shared context', async () => {
    const make = () => strings({ context: true, tasks: [`one ${'long '.repeat(5000)}`, `two ${'long '.repeat(5000)}`, 'three'] });
    await crash(make());
    const team = make();
    await team.restoreSessionState('run-1');
    await team.start();
    expect(asked()[0]).toContain('did one long');
    expect(asked()[0]).toContain('did two');
    expect(team.getContextManager()!.getBudget().maxTokens).toBe(128000);
  });

  it('works for agents without a name, and after a run of the same team', async () => {
    const make = () => new AgentTeam({ agents: [agent()], tasks: ['one', 'two', 'three'] });
    await crash(make());
    const team = make();
    await team.start();
    server.seen.length = 0;
    await team.restoreSessionState('run-1');
    await team.start();
    expect(asked()).toHaveLength(1);
  });

  it('keeps what a handler published', async () => {
    const make = () => {
      const a = agent('A');
      return new AgentTeam({
        agents: [a],
        tasks: [
          new Task({ name: 'first', description: 'pick', handler: () => ({ output: 'picked', variables: { colour: 'red' } }) } as any),
          new Task({ name: 'last', description: 'paint it', agent: a, handler: undefined } as any),
          new Task({ name: 'end', description: 'end {{colour}}', agent: a }),
        ],
      });
    };
    await crash(make());
    const team = make();
    await team.restoreSessionState('run-1');
    await team.start();
    expect(asked()[1]).toContain('end red');
  });

  it.each([
    ['another input', (team: AgentTeam) => team.start('be rude'), 'another input'],
    ['rerun', (team: AgentTeam) => team.start(undefined, { rerun: true }), undefined],
  ])('runs every task with %s', async (what, run, warning) => {
    await crash(strings(), 'be kind');
    const team = strings();
    await team.restoreSessionState('run-1');
    await run(team);
    expect(asked()).toHaveLength(3);
    expect(asked()[0]).toContain(what === 'rerun' ? 'Context: be kind' : 'Context: be rude');
    if (warning) expect(warned.mock.calls.join()).toContain(warning);
  });

  it('restores only the state when the tasks are not the same', async () => {
    const saved = strings();
    saved.setState('k', 1);
    await saved.start();
    expect(await saved.saveSessionState('run-1')).toBe(true);
    server.seen.length = 0;
    const team = strings({ tasks: ['one', 'something else', 'three'] });
    expect(await team.restoreSessionState('run-1')).toBe(true);
    expect([team.getState('k'), team.getTaskStatus(0)]).toEqual([1, 'not started']);
    expect(warned.mock.calls.join()).toContain('saved with other tasks');
    await team.start();
    expect(asked()).toHaveLength(3);
  });

  it('keeps sessions apart, in private files, and the newest of many saves', async () => {
    const team = strings();
    const ids = ['a/b', 'a_b', 'A_B', '../../x', 'ünï', 'x'.repeat(300)];
    for (const id of ids) { team.setState('id', id); await team.saveSessionState(id); }
    for (const id of ids) { const other = strings(); await other.restoreSessionState(id); expect(other.getState('id')).toBe(id); }
    const folder = path.join(process.env.PRAISONAI_HOME!, 'team-sessions');
    const files = fs.readdirSync(folder);
    expect(files).toHaveLength(ids.length);
    if (process.platform !== 'win32') expect(fs.statSync(path.join(folder, files[0])).mode & 0o077).toBe(0);

    await Promise.all(Array.from({ length: 30 }, (_, i) => { team.setState('i', i); return team.saveSessionState('many'); }));
    const other = strings();
    await other.restoreSessionState('many');
    expect(other.getState('i')).toBe(29);
  });

  it('says false for what is not there, is damaged or cannot be saved', async () => {
    const team = strings();
    expect(await team.restoreSessionState('nope')).toBe(false);
    expect(warned).not.toHaveBeenCalled();
    await team.saveSessionState('run-1');
    fs.writeFileSync(path.join(process.env.PRAISONAI_HOME!, 'team-sessions', 'run-1.json'), '[{"id": "run-1"');
    expect(await team.restoreSessionState('run-1')).toBe(false);
    expect(warned.mock.calls.join()).toContain('is damaged');
    team.setState('seen', new Set([1]));
    expect(await team.saveSessionState('run-1')).toBe(false);
    expect(warned.mock.calls.join()).toContain('"seen" holds a Set');
  });
});

describe('token reports', () => {
  it('counts the planner', async () => {
    answer = ({ prompt }) => (prompt.includes('step-by-step plan') ? '1. Do it' : 'ok');
    const team = new AgentTeam({ agents: [agent('A')], planning: 'gpt-4o' });
    await team.start();
    const { totalInteractions, byModel, byAgent } = team.getTokenUsageSummary();
    expect(totalInteractions).toBe(2);
    expect(Object.keys(byAgent)).toEqual(['PlanningAgent', 'A']);
    expect(byModel['gpt-4o'].totalTokens).toBeGreaterThan(0);
  });

  it('counts the agents that members hand off to, each once', async () => {
    answer = () => 'ok';
    const expert = agent('Expert');
    const helper = agent('Helper', { handoffs: [expert] });
    const member = agent('A', { handoffs: [helper, handoff({ agent: expert })] });
    expert.handoffs.push(handoff({ agent: member }));
    const team = new AgentTeam({ agents: [member, helper], tasks: [{ description: 'one', agent: member }] });
    await team.start();
    await expert.start('hi');
    const { totalInteractions, byAgent } = team.getTokenUsageSummary();
    expect([totalInteractions, Object.keys(byAgent)]).toEqual([2, ['A', 'Expert']]);
  });

  it('adds up the members, also those only a task names, and the manager', async () => {
    answer = ({ prompt }) => {
      if (!prompt.includes('manager_task')) return 'ok';
      const open = JSON.parse(prompt.slice(prompt.indexOf('['), prompt.lastIndexOf(']') + 1)).find((task: any) => task.status !== 'completed');
      return JSON.stringify({ task_id: open.task_id, agent_name: '', action: 'execute' });
    };
    const guest = agent('Guest');
    const [a, b] = [agent('A'), agent('B')];
    const stranger = agent('Stranger');
    await stranger.start('hi');
    const team = new AgentTeam({
      agents: [a, b], process: 'hierarchical', managerLlm: 'gpt-4o',
      tasks: [{ description: 'one', agent: a }, { description: 'two', agent: guest }],
    });
    expect(team.getTokenUsageSummary()).toMatchObject({ totalInteractions: 0, totalTokens: 0, byAgent: {} });
    await team.start();

    const summary = team.getTokenUsageSummary();
    const used = (calls: number) => expect.objectContaining({ inputTokens: calls, outputTokens: calls, totalTokens: 2 * calls });
    expect(summary).toMatchObject({ totalInteractions: 4, totalTokens: 8 });
    expect(summary.byAgent).toEqual({ Manager: used(2), A: used(1), Guest: used(1) });
    expect(summary.byModel).toEqual({ 'gpt-4o': used(2), 'gpt-4o-mini': used(2) });
    expect(summary.totalMetrics.cost).toBeGreaterThan(0);

    const { recentInteractions, costEstimate } = team.getDetailedTokenReport();
    expect(recentInteractions).toHaveLength(4);
    expect(recentInteractions[0]).toMatchObject({ model: expect.any(String), agent: expect.any(String), inputTokens: 1, outputTokens: 1 });
    expect(costEstimate.totalCost).toBeCloseTo(summary.totalMetrics.cost, 12);
    const printed = jest.spyOn(console, 'log').mockImplementation(() => undefined);
    team.displayTokenUsage();
    expect(printed.mock.calls.join()).toMatch(/Tokens: 8 \(input 4, output 4\)[\s\S]*gpt-4o-mini: 4 tokens[\s\S]*Guest: 2 tokens/);
  });

  it('keeps only the last 20 calls', async () => {
    const a = agent('A');
    for (let i = 0; i < 25; i++) await a.start(`q${i}`);
    const report = new AgentTeam([a]).getDetailedTokenReport();
    expect([report.recentInteractions.length, report.summary.totalInteractions]).toEqual([20, 25]);
  });
});
