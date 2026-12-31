/**
 * `AgentTeam` with the `Task` that `import { Task } from 'praisonai'` gives, and
 * with plain task objects, over a real local HTTP server.
 *
 * ts-jest type-checks this file, so the examples in it are checked as a user's
 * code would be.
 */
process.env.PRAISONAI_PARITY_SILENT = '1';

import { startTeamModelServer, type TeamModelServer } from './team-model-server';
import * as fs from 'fs';
import * as path from 'path';
import * as ts from 'typescript';
import * as praisonai from '../../../src/index';
import { Agent, AgentFlow, AgentTeam, BaseTask, Task, Team, type TeamTask } from '../../../src/index';
import { Task as DeepTask } from '../../../src/agent';
import { Task as StepTask } from '../../../src/workflows';

let server: TeamModelServer;
let savedEnv: NodeJS.ProcessEnv;

beforeEach(async () => {
  savedEnv = { ...process.env };
  server = await startTeamModelServer((request, index) => `answer ${index + 1} from ${request.system.split('\n')[0]}`);
  process.env.OPENAI_BASE_URL = server.url;
  process.env.OPENAI_API_KEY = 'dummy';
});

afterEach(async () => {
  process.env = savedEnv;
  await server.close();
});

const agent = (name: string) => new Agent({ name, instructions: name, llm: 'gpt-4o-mini', verbose: false, stream: false });
const quiet = { verbose: false } as const;

describe('the exported Task in a team', () => {
  it('the README example with tasks runs as printed', async () => {
    const readme = fs.readFileSync(path.join(__dirname, '../../../README.md'), 'utf8');
    const example = readme.split(' Task-Based Agent Example')[1].match(/```typescript\n([\s\S]*?)```/)![1];
    const js = ts.transpileModule(example, { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 } }).outputText;
    const log = jest.spyOn(console, 'log').mockImplementation(() => undefined);
    const error = jest.spyOn(console, 'error').mockImplementation(() => undefined);
    const write = jest.spyOn(process.stdout, 'write').mockImplementation(() => true);
    try {
      // The sample is a module with a top-level await.
      await new Function('require', 'exports', `return (async () => {${js}\n})()`)(() => praisonai, {});
      expect(error).not.toHaveBeenCalled();
    } finally {
      log.mockRestore(); error.mockRestore(); write.mockRestore();
    }
    expect(server.seen).toHaveLength(2);
    expect(server.seen[0].prompt).toContain('Create 5 healthy recipes');
    expect(server.seen[1].prompt).toContain('Write a blog post about the recipes');
    expect(server.seen[1].prompt).toContain('answer 1');
  });

  it('is a real team task: status and result are filled in by the run', async () => {
    const research: TeamTask = new Task({ name: 'research', description: 'find facts', agent: agent('Researcher') });
    const write = new Task({ name: 'write', description: 'write it up', agent: agent('Writer'), dependencies: [research] });

    const results = await new AgentTeam({ tasks: [research, write], ...quiet }).start();

    expect(results).toEqual(['answer 1 from Researcher', 'answer 2 from Writer']);
    expect(research.status).toBe('completed');
    expect(research.result).toMatchObject({ raw: 'answer 1 from Researcher', agent: 'Researcher' });
    expect(research).toBeInstanceOf(Task);
    expect(research).toBeInstanceOf(DeepTask);
  });

  it('runs again, with fresh answers, when the same team is started twice', async () => {
    const task = new Task({ name: 'poll', description: 'poll', agent: agent('Poller') });
    const team = new AgentTeam({ tasks: [task], ...quiet });
    expect(await team.start()).toEqual(['answer 1 from Poller']);
    expect(await team.start()).toEqual(['answer 2 from Poller']);
  });

  it.each(['parallel', 'hierarchical'] as const)('runs with process: %s', async (process) => {
    await server.close();
    let next = 0;
    server = await startTeamModelServer((request) => (request.system.includes('Decide the order of tasks')
      ? JSON.stringify({ task_id: next++, agent_name: next === 1 ? 'A' : 'B', action: 'execute' })
      : `done by ${request.system.split('\n')[0]}`));
    globalThis.process.env.OPENAI_BASE_URL = server.url;
    const a = agent('A');
    const b = agent('B');
    const team = new AgentTeam({
      tasks: [new Task({ name: 'one', description: 'first', agent: a }), new Task({ name: 'two', description: 'second', agent: b })],
      process,
      managerLlm: 'gpt-4o',
      ...quiet,
    });
    expect(await team.start(undefined, { returnDict: true })).toEqual({ one: 'done by A', two: 'done by B' });
  });
});

describe('plain task objects', () => {
  it('runs the example on the Tasks page', async () => {
    const analyst = new Agent({ instructions: 'You analyse data', ...quiet, stream: false });
    const team = new Team({
      agents: [analyst],
      tasks: [{
        name: 'analyse',
        description: 'Analyze sales data',
        expectedOutput: 'A summary with top 3 insights',
        agent: analyst,
      }],
      ...quiet,
    });

    expect(await team.start()).toEqual(['answer 1 from You analyse data']);
    expect(server.seen[0].prompt).toContain('Analyze sales data');
    expect(server.seen[0].prompt).toContain('Expected output: A summary with top 3 insights');
  });

  it('follows references between objects, and names of team members', async () => {
    const first = { name: 'first', description: 'gather', agent: 'B' };
    const second = { name: 'second', description: 'sum up', dependsOn: [first], agent: 'A' };
    const results = await new AgentTeam({ agents: [agent('A'), agent('B')], tasks: [first, second], ...quiet }).start();
    expect(results).toEqual(['answer 1 from B', 'answer 2 from A']);
    expect(server.seen[1].prompt).toContain('answer 1 from B');
  });

  it('honours loopOver, handler and onTaskComplete', async () => {
    const seen: unknown[] = [];
    const results = await new AgentTeam({
      agents: [agent('A')],
      tasks: [
        { name: 'greet', description: 'greet {{name}}', loopOver: 'people', loopVar: 'name', onTaskComplete: (_output, metadata) => { seen.push(metadata?.loopState); } },
        { name: 'compute', description: 'add', handler: () => 'computed without an LLM' },
      ],
      variables: { people: ['ada', 'bob'] },
      ...quiet,
    }).start();
    expect(server.seen.map((r) => r.prompt.split('\n')[0])).toEqual(['greet ada', 'greet bob']);
    expect(results[2]).toBe('computed without an LLM');
    expect(seen).toEqual([{ name: 'ada', index: 0, total: 2 }, { name: 'bob', index: 1, total: 2 }]);
  });

  it('accepts a BaseTask, which is an object with a description', async () => {
    const results = await new AgentTeam({ agents: [agent('A')], tasks: [new BaseTask('1', 'base', 'do it') as any], ...quiet }).start();
    expect(results).toEqual(['answer 1 from A']);
  });

  it('keeps a result that is already there, for the first run only', async () => {
    const team = new AgentTeam({
      tasks: [{ handler: () => 'new', status: 'completed', result: 'saved' }], ...quiet,
    });
    expect(await team.start()).toEqual(['saved']);
    expect(await team.start()).toEqual(['new']);
  });

  it('runs a team of handlers without any agent', async () => {
    expect(await new AgentTeam({ tasks: [{ handler: () => 'ok' }], ...quiet }).start()).toEqual(['ok']);
  });
});

describe('what a team cannot run is refused with a reason', () => {
  const start = (tasks: any[], agents?: any[]) => () => new AgentTeam({ agents, tasks, ...quiet });

  it('names the entry', async () => {
    expect(start([new Task({ name: 'step', execute: () => 'x' })])).toThrow(/tasks\[0\] is a workflow step.*AgentFlow/);
    expect(start(['fine', 42])).toThrow(/tasks\[1\] must be a string, a Task or a task object, got number/);
    expect(start([{ name: 'empty' }])).toThrow(/tasks\[0\] needs a `description`/);
    expect(start([{ description: 'x', agent: 'Nobody' }], [agent('A')])).toThrow(/"Nobody", which is not on this team \(A\)/);
    await expect(start([{ name: 'alone', description: 'x' }])().start()).rejects.toThrow(/Task "alone" has no agent/);
    expect(() => new AgentTeam({} as any)).toThrow(/needs `agents`/);
  });
});

describe('the exported Task in a workflow', () => {
  it('still builds the workflow step, typed as before', async () => {
    const step: Task<string, string> = new Task<string, string>({ name: 'shout', execute: (input: string) => input.toUpperCase() });
    class Loud extends Task {
      get loud(): boolean { return true; }
    }
    const loud = new Loud({ name: 'loud', execute: (input: string) => `${input}!`, onError: 'skip', maxRetries: 1 });

    expect(step).toBeInstanceOf(StepTask);
    expect(step).toBeInstanceOf(Task);
    expect(loud).toBeInstanceOf(Loud);
    expect(loud.loud).toBe(true);
    expect(step).not.toBeInstanceOf(Loud);
    const { output } = await new AgentFlow('flow').addStep(step).addStep(loud).run('hi');
    expect(output).toBe('HI!');
  });

  it('says what to do when a team task is used as a step', () => {
    expect(() => new AgentFlow('flow').addStep(new Task({ description: 'write' }) as any)).toThrow(/AgentTeam/);
  });
});
