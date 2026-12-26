/**
 * `durable` on teams of many kinds: a run is recorded write by write, and a new team goes on from each point of it. It has
 * to end like the run that nobody cut off, and to ask its agents nothing else. (durable-team.test.ts kills real programs.)
 */
import { mkdtempSync, rmSync } from 'fs';
import { tmpdir } from 'os';
import { join } from 'path';
import { z } from 'zod';
import { Agent } from '../../../src/agent/simple';
import { AgentTeam, type AgentTeamConfig } from '../../../src/agent/team';
import { Task } from '../../../src/agent/types';
import { RunJournal } from '../../../src/runtime';
import { mockModel, modelError, toolCall } from '../../../src/testing';
import { tool } from '../../../src/tools/decorator';

let dir: string;
let files = 0;
const newFile = () => join(dir, `${++files}.db`);
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'team-kinds-'));
  // The failures that a test asks for.
  for (const name of ['error', 'warn'] as const) jest.spyOn(console, name).mockImplementation(() => undefined);
});
afterEach(() => {
  jest.restoreAllMocks();
  rmSync(dir, { recursive: true, force: true });
});

type Said = string[];
type Reply = (prompt: string) => string;
const asked = (said: Said, name: string, reply: Reply) => mockModel(Array.from({ length: 99 }, () => ({ messages }) => {
  const prompt = String(messages.filter(({ role }) => role === 'user').pop()!.content);
  said.push(`${name} ${prompt}`);
  return reply(prompt) as any;
}));
/** Uses a tool, and then answers. */
const member = (said: Said, name: string, answer: Reply = (prompt) => `did ${prompt.split('\n')[0]}`) => {
  const look = tool({ name: 'look', description: 'x', parameters: { type: 'object', properties: {} }, restartSafe: true, execute: async () => 'seen' });
  return new Agent({
    name, instructions: 'x', verbose: false, stream: false, tools: [look],
    llm: mockModel(Array.from({ length: 99 }, () => ({ messages }) => {
      const prompt = String(messages.filter(({ role }) => role === 'user').pop()!.content);
      said.push(`${name} ${prompt}`);
      return messages.some(({ role }) => role === 'tool') ? answer(prompt) : toolCall('look', {});
    })),
  });
};
const task = (name: string, more: object = {}) => new Task({ name, description: name, ...more } as any);
/** A manager that takes the first task that is not done, and gives it to Ann when Bob has failed. */
const manager = (said: Said) => asked(said, 'Manager', (prompt) => {
  const [next] = JSON.parse(prompt.slice(prompt.indexOf('['), prompt.lastIndexOf(']') + 1)).filter(({ status }: any) => status !== 'completed');
  return JSON.stringify({ task_id: next.task_id, agent_name: next.status === 'failed' ? 'Ann' : 'Bob', action: 'execute' });
});

type Make = (said: Said) => Partial<AgentTeamConfig> & { setUp?: (team: AgentTeam) => void };
type Write = ['openRun' | 'append', ...any[]];

/** A run that goes on after `writes`, or a new one without them, and what it writes itself. */
async function run(make: Make, before: readonly Write[] = []) {
  const said: Said = [];
  const journal = new RunJournal(newFile());
  for (const [name, ...given] of before) await (journal[name] as any)(...given);
  await journal.close();
  const { setUp, ...config } = make(said);
  const team = new AgentTeam({ name: 'T', verbose: false, durable: true, journalPath: journal.path, ...config } as AgentTeamConfig);
  setUp?.(team);
  const writes: Write[] = [];
  const spies = (['openRun', 'append'] as const).map((name) => {
    const write = RunJournal.prototype[name] as (...args: any[]) => Promise<void>;
    return jest.spyOn(RunJournal.prototype, name).mockImplementation(async function (this: RunJournal, ...given: any[]) {
      await write.apply(this, given);
      writes.push(JSON.parse(JSON.stringify([name, ...given])));
    });
  });
  const result = await team.start('Go', { returnResult: true, ...(before.length > 0 && { resumeRunId: before[0][1] }) });
  spies.forEach((spy) => spy.mockRestore());
  const context = team['contextManager']?.getAll().map(({ role, content }) => `${role}: ${content}`);
  return { ends: { result, context, state: team.getAllState() }, said, writes };
}

describe('goes on from each point of', () => {
  jest.setTimeout(120_000);
  const kinds: Record<string, Make> = {
    'tasks of one name at the same time, whose answers are shared': (said) => {
      const ann = member(said, 'Ann');
      const same = (description: string, more = {}) => task('same', { description, agent: ann, ...more });
      return { agents: [ann], context: true, tasks: [same('p', { asyncExecution: true }), same('q', { asyncExecution: true }), same('r')] };
    },
    'a team with shared memory and a task that is skipped': (said) => ({
      agents: [member(said, 'Ann')], memory: true, tasks: [task('alpha', { description: 'alpha beta', shouldRun: () => false }), task('gamma'), task('alpha beta gamma')],
    }),
    'a team that deletes from its state': (said) => {
      let team: AgentTeam;
      const forget = task('forget', { handler: () => { team.deleteState('given'); team.setState('found', 1); return 'x'; } });
      return {
        agents: [member(said, 'Ann')], setUp: (made) => { team = made; team.setState('given', true); },
        tasks: [forget, task('look', { handler: () => { team.deleteState('found'); return String(team.hasState('given')); } }), task('last')],
      };
    },
    'a manager whose task fails and is given to another': (said) => ({
      agents: [member(said, 'Ann'), member(said, 'Bob')], process: 'hierarchical', managerLlm: manager(said), context: true,
      tasks: [task('x', { maxRetries: 1, guardrails: ({ agent, raw }: any) => [agent === 'Ann', agent === 'Ann' ? raw : `not by ${agent}`] }), task('y')],
    }),
    'a workflow that sends back, with context and memory': (said) => ({
      process: 'workflow', context: true, memory: true, agents: [member(said, 'Ann')],
      tasks: [
        task('write', { isStart: true, nextTasks: ['review'], agent: member(said, 'Wes', (prompt) => (prompt.includes('draft 1') ? 'draft 2' : 'draft 1')) }),
        task('review', { taskType: 'decision', agent: member(said, 'Rae', (prompt) => (prompt.includes('draft 2') ? 'approve' : 'invalid')), condition: { invalid: ['write'], approve: ['end'] } }),
        task('end'),
      ],
    }),
    'a workflow that asks one agent the same twice, with memory': (said) => ({
      process: 'workflow', memory: true, agents: [member(said, 'Ann')], tasks: [
        task('turn', {
          isStart: true, agent: member(said, 'Wes', (prompt) => (prompt.includes('turn 1') ? 'turn 2' : 'turn 1')),
          context: ['a fixed text'], when: '{{previous_output}} == turn 1', thenTask: 'turn', elseTask: 'turn end',
        }),
        task('turn end', { context: ['a fixed text'] }),
      ],
    }),
    'failures with each `onError`': (said) => {
      const down = new Agent({ name: 'Down', instructions: 'x', verbose: false, stream: false, llm: asked(said, 'Down', () => modelError(503) as any) });
      const x = task('x', { agent: down, onError: 'continue' });
      const ann = member(said, 'Ann');
      const refused = task('refused', { agent: ann, maxRetries: 1, guardrails: () => [false, 'no'] });
      return { agents: [ann], tasks: [x, task('not run', { context: [x], agent: ann, onError: 'continue' }), task('skip', { dependsOn: [x], agent: ann }), refused, task('after', { agent: ann })] };
    },
    'answers with a schema': (said) => ({
      agents: [member(said, 'Ann', () => '```json\n{"day":"2020-01-02","n":"5"}\n```')],
      tasks: [
        task('x', { output: z.object({ day: z.coerce.date(), n: z.string().transform(Number) }) }),
        task('h', { handler: () => ({ output: { n: '7' } }), output: z.object({ n: z.string().transform(Number) }) }),
        task('edited', { output: z.object({ day: z.string() }), guardrails: () => [true, '{"day":"now"}'], outputVariable: 'v' }), task('last {{v}}'),
      ],
    }),
  };

  it.each(Object.keys(kinds))('%s', async (kind) => {
    const whole = await run(kinds[kind]);
    expect(whole.writes.length).toBeGreaterThan(4);
    for (let at = 1; at <= whole.writes.length; at++) {
      const left = await run(kinds[kind], whole.writes.slice(0, at));
      expect({ at, ...left.ends }).toEqual({ at, ...whole.ends });
      expect({ at, else: left.said.filter((line) => !whole.said.includes(line)) }).toEqual({ at, else: [] });
      if (at % 4 > 0) continue;
      // Cut off again, somewhere in what was left.
      const then = Math.floor(Math.random() * (left.writes.length + 1));
      const last = await run(kinds[kind], [...whole.writes.slice(0, at), ...left.writes.slice(0, then)]);
      expect({ at, then, ...last.ends }).toEqual({ at, then, ...whole.ends });
      expect({ at, then, else: last.said.filter((line) => !whole.said.includes(line)) }).toEqual({ at, then, else: [] });
    }
  });
});

it.each<[string, (reply: string) => Partial<AgentTeamConfig>, string, string, string]>([
  ['the manager gave no JSON', (reply) => ({ process: 'hierarchical', managerLlm: asked([], 'Manager', () => reply) }), 'what?', '{"task_id":0,"action":"execute"}', 'not the requested JSON'],
  ['the manager chose no task again and again', (reply) => ({ process: 'hierarchical', managerLlm: asked([], 'Manager', () => reply) }), '{"task_id":9}', '{"task_id":0}', 'a task that does not exist'],
  ['a guardrail refused the only try', () => ({}), 'bad', 'good', 'rejected the answer'],
])('asks again for the answer that ended the run: %s', async (_, more, bad, good, message) => {
  const journalPath = newFile();
  const said: Said = [];
  const team = (reply: string) => {
    const ann = member(said, 'Ann', () => (reply === 'bad' ? 'bad' : 'good'));
    return new AgentTeam({
      name: 'T', verbose: false, durable: true, journalPath, agents: [ann], ...more(reply),
      tasks: [task('x', { agent: ann, maxRetries: 0, guardrails: ({ raw }: any) => [raw === 'good', raw === 'good' ? raw : 'no'] })],
    });
  };
  const first = team(bad);
  await expect(first.start('Go')).rejects.toThrow(message);
  const resumeRunId = first.lastDurableRunId;
  await expect(team(bad).start('Go', { resumeRunId })).rejects.toThrow(message);
  said.length = 0;
  expect(await team(good).start('Go', { resumeRunId })).toEqual(['good']);
  // Not the tool, which had run.
  expect(said).toHaveLength(bad === 'bad' ? 1 : 2);
});
