/**
 * How a team decides what runs: tasks made from the agents, the manager, the
 * workflow graph and the plan. Real HTTP, no model.
 */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { inspect } from 'node:util';
import { Agent } from '../../../src/agent/simple';
import { AgentTeam } from '../../../src/agent/team';
import { coordinatorModel } from '../../../src/agent/team-model';
import { Task } from '../../../src/agent/types';
import { mockModel } from '../../../src/testing';
import { resetParityNotices, unhonouredOptions } from '../../../src/utils/parity-notice';

let server: ModelServer;
let answer: (prompt: string, system: string) => string;
const quiet = { verbose: false };
const member = (name = 'Ann', over: object = {}) => new Agent({
  name, instructions: `${name} helps`, llm: 'gpt-4o-mini', apiKey: 'member-key', baseURL: server.url, stream: false, ...quiet, ...over,
} as any);
const textOf = (messages: any[], role: string): string => String([...messages].reverse().find((m) => m.role === role)?.content ?? '');
const prompts = () => server.requests.map((request) => textOf(request.messages, 'user'));
const firstLines = () => prompts().map((prompt) => prompt.split('\n')[0]);
const keys = () => server.requests.map((request) => request.headers.authorization);

const env = { ...process.env };
beforeEach(async () => {
  for (const name of ['OPENAI_MODEL_NAME', 'PRAISONAI_MODEL', 'OPENAI_BASE_URL']) delete process.env[name];
  process.env.OPENAI_API_KEY = 'environment-key';
  answer = (prompt) => `answer to ${prompt.split('\n')[0]}`;
  server = await startModelServer(({ messages }) => ({ text: answer(textOf(messages, 'user'), textOf(messages, 'system')) }));
  for (const level of ['error', 'warn'] as const) jest.spyOn(console, level).mockImplementation(() => undefined);
});
afterEach(async () => {
  process.env = { ...env };
  jest.restoreAllMocks();
  await server.close();
});

it('a team without tasks gives every agent all of its instructions', async () => {
  const instructions = 'You work for Dr. Lee. Compare Node.js 22.1 with Deno. Cite sources.';
  await new AgentTeam({ agents: [member('Ann', { instructions })], ...quiet }).start('For a beginner');
  expect(prompts()).toEqual([`${instructions}\n\nContext: For a beginner`]);
});

it('an unknown process is refused', () => {
  expect(() => new AgentTeam({ agents: [member()], process: 'paralel' as any, ...quiet })).toThrow('Unknown process "paralel"');
});

it.each([[0, 1], [1, 1], [2, 2]])('execution.maxRetries %i is used as given', async (maxRetries, tries) => {
  const team = new AgentTeam({
    agents: [member()], tasks: ['a'], execution: { maxRetries }, hooks: { completionChecker: () => false }, ...quiet,
  });
  await team.start();
  expect(server.requests).toHaveLength(tries);
  expect(() => new AgentTeam({ agents: [member()], execution: { maxRetries: -1 }, ...quiet })).toThrow(RangeError);
});

describe('the manager', () => {
  const byManager = (prompt: string, system: string) => {
    if (!system.includes('Decide the order')) return 'done';
    const next = JSON.parse(prompt.slice(prompt.indexOf('['), prompt.lastIndexOf(']') + 1)).find((task: any) => task.status !== 'completed');
    return JSON.stringify({ task_id: next.task_id, agent_name: 'Ben', action: 'execute' });
  };

  it('signs in as the members do', async () => {
    answer = byManager;
    const team = new AgentTeam({ agents: [member('Ann'), member('Ben')], tasks: ['a', 'b'], process: 'hierarchical', ...quiet });
    const result = await team.start(undefined, { returnResult: true });
    expect(result).toMatchObject({ status: 'completed', tasks: [{ agent: 'Ben' }, { agent: 'Ben' }] });
    expect(new Set(keys())).toEqual(new Set(['Bearer member-key']));
    expect(server.requests).toHaveLength(4);
  });

  it('is also set by managerModel', () => {
    expect(new AgentTeam({ agents: [member()], managerModel: 'boss', ...quiet }).managerLlm).toBe('boss');
    expect(() => new AgentTeam({ agents: [member()], managerModel: 'a', managerLlm: 'b', ...quiet })).toThrow(TypeError);
  });

  it('takes its own access, which stays out of logs', async () => {
    answer = byManager;
    const managerLlm = { model: 'boss', apiKey: 'manager-key', baseURL: server.url };
    const team = new AgentTeam({ agents: [member('Ben')], tasks: ['a'], process: 'hierarchical', managerLlm, ...quiet });
    await team.start();
    expect([server.requests[0].body.model, keys()[0], keys()[1]]).toEqual(['boss', 'Bearer manager-key', 'Bearer member-key']);
    const planned = new AgentTeam({ agents: [member('Ben')], planning: { llm: managerLlm }, ...quiet });
    for (const shown of [JSON.stringify(team), inspect(team, { depth: 9 }), JSON.stringify(planned), inspect(planned, { depth: 9 })]) {
      expect(shown).not.toContain('manager-key');
    }
  });
});

describe('coordinatorModel', () => {
  const url = 'http://127.0.0.1:9/v1';
  const agent = (over: object) => new Agent({ instructions: 'x', ...quiet, ...over } as any);

  it('gives a key only to the provider it belongs to', () => {
    const claude = agent({ llm: 'anthropic/claude-x', apiKey: 'claude-key' });
    expect(coordinatorModel([claude], 'gpt-4o')).toEqual({ llm: 'gpt-4o' });
    expect(coordinatorModel([claude], 'anthropic/claude-y')).toMatchObject({ llm: 'anthropic/claude-y', apiKey: 'claude-key' });
    expect(coordinatorModel([claude, agent({ llm: 'gpt-4o-mini', apiKey: 'openai-key' })], 'gpt-4o')).toMatchObject({ apiKey: 'openai-key' });
    expect(coordinatorModel([claude], { model: 'anthropic/claude-y', apiKey: 'own' })).toEqual({ llm: { model: 'anthropic/claude-y', apiKey: 'own' } });
  });

  it('keeps the default model while a member can use it, else takes the first member\'s model', () => {
    const local = agent({ llm: 'llama3', baseURL: url });
    expect(coordinatorModel([local], undefined)).toMatchObject({ llm: 'llama3', baseURL: url });
    expect(coordinatorModel([agent({ llm: 'anthropic/claude-x', apiKey: 'k' })], undefined)).toMatchObject({ llm: 'anthropic/claude-x', apiKey: 'k' });
    // The other member uses the environment, and so does the coordinator.
    expect(coordinatorModel([local, agent({ llm: 'gpt-4o-mini' })], undefined)).toEqual({ llm: 'gpt-6-luna' });
    const model = mockModel('hi');
    expect(coordinatorModel([agent({ llm: model })], undefined)).toEqual({ llm: model });
    process.env.OPENAI_MODEL_NAME = 'gpt-from-env';
    expect(coordinatorModel([local], undefined)).toMatchObject({ llm: 'gpt-from-env', baseURL: url });
  });
});

describe('a workflow', () => {
  const run = (tasks: any[], over: object = {}) =>
    new AgentTeam({ agents: [member()], tasks, process: 'workflow', ...quiet, ...over }).start(undefined, { returnResult: true });

  it('writes an answer again when a decision sends it back, and says why', async () => {
    let drafts = 0;
    answer = (prompt) => {
      if (prompt.startsWith('Write')) return `draft ${++drafts}`;
      if (prompt.startsWith('Judge')) return prompt.includes('draft 1') ? '{"decision":"invalid","reason":"too short"}' : '{"decision":"valid"}';
      return 'done';
    };
    const result = await run([
      { name: 'facts', description: 'Find facts', isStart: true, nextTasks: ['write'] },
      { name: 'write', description: 'Write it', nextTasks: ['judge'] },
      { name: 'judge', description: 'Judge it', taskType: 'decision', condition: { valid: ['publish'], invalid: ['write'] } },
      { name: 'publish', description: 'Publish it' },
    ]);
    expect(firstLines()).toEqual(['Find facts', 'Write it', 'Judge it', 'Write it', 'Judge it', 'Publish it']);
    const again = prompts()[3];
    expect(again).toContain('Rejected output: draft 1');
    expect(again).toContain('too short');
    expect(again).toContain('Here is the input: done'); // the facts, as the first time
    expect(prompts()[5]).not.toContain('Rejected output');
    expect(result).toMatchObject({ status: 'completed', text: 'done' });
    expect(result.tasks[1].result).toBe('draft 2');
  });

  it('says so when it is cut off by maxIter, which leaves room for every task', async () => {
    const chain = Array.from({ length: 12 }, (_, i) => ({ name: `t${i}`, description: `step ${i}`, nextTasks: i < 11 ? [`t${i + 1}`] : [] }));
    expect((await run(chain)).status).toBe('completed');
    expect(server.requests).toHaveLength(12);

    const loop = [{ name: 'a', description: 'a', nextTasks: ['b'] }, { name: 'b', description: 'b', nextTasks: ['a'] }];
    const cut = await run(loop, { execution: { maxIter: 2 } });
    expect(server.requests).toHaveLength(16);
    expect(cut).toMatchObject({ status: 'failed', error: expect.stringContaining('limit of 4 steps') });
  });

  it('names a route to a task that does not exist', async () => {
    const result = await run([{ name: 'a', description: 'a', nextTasks: ['gone'] }, { name: 'b', description: 'b' }]);
    expect(result).toMatchObject({ status: 'failed', error: expect.stringContaining('"gone"') });
  });

  it('runs every item of a fanned-out task, reached by the name of the task', async () => {
    resetParityNotices();
    const result = await run([
      { name: 'list', description: 'list', nextTasks: ['greet'] },
      { name: 'greet', description: 'greet {{item}}', loopOver: 'people', taskType: 'loop', condition: { done: ['close'] } },
      { name: 'other', description: 'other' },
      { name: 'close', description: 'close' },
    ], { variables: { people: ['ada', 'bob'] } });
    expect(firstLines()).toEqual(['list', 'greet ada', 'greet bob', 'close']);
    expect(result.status).toBe('completed');
    expect(unhonouredOptions()).toEqual([]);
  });

  it('does not start at the rows of an inputFile because they are rows', async () => {
    const folder = fs.mkdtempSync(path.join(os.tmpdir(), 'rows-'));
    const inputFile = path.join(folder, 'rows.txt');
    fs.writeFileSync(inputFile, 'one\ntwo\n');
    await run([{ name: 'first', description: 'first' }, { name: 'rows', description: 'row', inputFile }]);
    expect(firstLines()).toEqual(['first', 'row', 'row']);
    fs.rmSync(folder, { recursive: true });
  });
});

it('outputVariable fills later prompts and conditions', async () => {
  answer = (prompt) => (prompt.startsWith('Rate') ? 'high' : 'ok');
  await new AgentTeam({
    agents: [member()], process: 'workflow', ...quiet,
    tasks: [
      { name: 'rate', description: 'Rate it', outputVariable: 'risk', when: '{{risk}} == "high"', thenTask: 'warn', elseTask: 'pass' },
      { name: 'warn', description: 'Risk is {{risk}}' },
      { name: 'pass', description: 'Pass' },
    ],
  }).start();
  expect(firstLines()).toEqual(['Rate it', 'Risk is high']);
});

describe('planning', () => {
  const plan = (...steps: object[]) => { answer = (prompt) => (prompt.startsWith('Create a step-by-step plan') ? `Sure:\n${JSON.stringify({ steps })}` : `did ${prompt.split('\n')[0]}`); };

  it('gives each step to the agent the planner named, with the results it needs', async () => {
    plan(
      { description: 'Find facts', agent: 'ann' }, { description: 'Find prices', agent: 'Ann', dependencies: [] },
      { description: 'Write', agent: 'Ben', dependencies: ['step_0', 'step_9'] },
    );
    const team = new AgentTeam({ agents: [member('Ann'), member('Ben')], tasks: ['Report'], planning: true, process: 'parallel', ...quiet });
    const result = await team.start('Electric bikes', { returnResult: true });
    expect(result.tasks.map((task) => task.agent)).toEqual(['Ann', 'Ann', 'Ben']);
    for (const told of ['plan for: Report', 'Electric bikes', '- Ann: Ann helps', '- Ben: Ben helps']) expect(prompts()[0]).toContain(told);
    expect(prompts()[3]).toContain('did Find facts');
    expect(prompts()[3]).not.toContain('did Find prices');
    expect(new Set(keys())).toEqual(new Set(['Bearer member-key']));
    expect(server.peakInFlight).toBe(1);
    expect(team.getPlan()).toMatchObject({ status: 'completed', steps: [{ status: 'completed' }, { status: 'completed' }, { status: 'completed' }] });
  });

  it('keeps the checks, the callback and the file of the task it came from', async () => {
    const folder = fs.mkdtempSync(path.join(os.tmpdir(), 'plan-'));
    process.env.PRAISONAI_PROJECT_ROOT = folder;
    plan({ description: 'Draft', agent: 'Ben' }, { description: 'Polish', agent: 'Ben' });
    const checked: string[] = [];
    const finished: string[] = [];
    const task = new Task({
      description: 'Report', agent: member('Ben'), outputFile: 'report.md',
      guardrails: ({ raw }) => { checked.push(raw); return checked.length > 1 ? true : [false, 'again']; },
      onTaskComplete: ({ raw }) => { finished.push(raw); },
    });
    await new AgentTeam({ agents: [member('Ann'), member('Ben')], tasks: ['Facts', task], planning: true, ...quiet }).start();
    expect(checked).toEqual(['did Draft', 'did Draft', 'did Polish']);
    expect(finished).toEqual(['did Draft', 'did Polish']);
    expect(fs.readFileSync(path.join(folder, 'report.md'), 'utf8')).toBe('did Polish');
    fs.rmSync(folder, { recursive: true });
  });

  it('lets the planner use tools', async () => {
    plan({ description: 'Go', agent: 'Ann' });
    const search = function search(query: string) { return query; };
    await new AgentTeam({ agents: [member('Ann')], tasks: ['Report'], planning: { tools: [search] }, ...quiet }).start();
    expect(server.requests[0].toolNames).toEqual(['search']);
    expect(server.requests[1].toolNames).toEqual([]);
  });

  it('runs only on a clear yes', async () => {
    plan({ description: 'Go' });
    const start = (approveFn: any) => new AgentTeam({ agents: [member()], tasks: ['Report'], planning: { approveFn }, ...quiet }).start(undefined, { returnResult: true });
    expect((await start(() => ({ approved: false }))).error).toBe('The plan was rejected.');
    expect((await start(async () => true)).status).toBe('completed');
  });
});
