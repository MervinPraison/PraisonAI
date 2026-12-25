/** AutoAgents plans a team and runs it. Real HTTP, no model. */
process.env.PRAISONAI_PARITY_SILENT = '1';

import { startTeamModelServer, type SeenRequest, type TeamModelServer } from '../agent/team-model-server';
import { AutoAgents } from '../../../src/auto';
import { Logger } from '../../../src/utils/logger';

let server: TeamModelServer;
let plan: string | Promise<string>;
let planFor: (() => string) | undefined;
const savedEnv = { ...process.env };
const isPlanner = (request: SeenRequest) => request.all.includes('AI agent architect');

beforeEach(async () => {
  planFor = undefined;
  server = await startTeamModelServer((request) => (isPlanner(request) ? planFor?.() ?? plan : `answer to: ${request.prompt.split('\n')[0]}`));
  process.env.OPENAI_BASE_URL = server.url;
  process.env.OPENAI_API_KEY = 'dummy';
});
afterEach(async () => {
  process.env = { ...savedEnv };
  jest.restoreAllMocks();
  await server.close();
});

const team = {
  agents: [{ name: 'Finder', role: 'Researcher', goal: 'Find facts', tools: ['search', 'made_up'] }, { name: 'Writer', role: 'Author', goal: 'Write well' }],
  tasks: [{ description: 'Find facts about tea', agent: 'Finder' }, { description: 'Write about tea', expectedOutput: 'One paragraph', agent: 'Writer' }],
  pattern: 'sequential',
};

it('plans a team and runs it, each task on the agent the plan chose', async () => {
  plan = `Here is the plan:\n\`\`\`json\n${JSON.stringify(team)}\n\`\`\``;
  function search(q: string) { return `found ${q}`; }
  const auto = new AutoAgents({ llm: 'openai/gpt-4o-mini', tools: [search] });
  expect(await auto.start('Explain tea')).toEqual(['answer to: Find facts about tea', 'answer to: Write about tea']);

  const [planning, finding, writing] = server.seen;
  expect(planning.all).toContain('Available tools (use only these names): search');
  expect(finding.all).toContain('Researcher');
  expect(writing.all).toContain('Author');
  expect(writing.prompt).toContain('Expected output: One paragraph');
  expect(writing.prompt).toContain('Here is the input: answer to: Find facts about tea');

  const { agents } = (await auto.createTeam(team as any)) as any;
  expect(agents.map((agent: any) => (agent.tools ?? []).map((tool: any) => tool.function.name))).toEqual([['search'], []]);
});

it.each([['prose', 'I would hire a writer.'], ['an empty plan', '{"agents": [], "tasks": []}']])('says so when the reply is %s, and still does the task', async (_what, reply) => {
  plan = reply;
  const warned = jest.spyOn(Logger, 'warn').mockResolvedValue(undefined);
  const result = await new AutoAgents({ llm: 'openai/gpt-4o-mini' }).start('Explain tea', { returnResult: true });
  expect(result).toMatchObject({ status: 'completed', tasks: [{ agent: 'GeneralAgent', result: 'answer to: Explain tea' }] });
  expect(warned.mock.calls.join()).toContain('did not answer with a usable plan');
});

describe('limits and choices', () => {
  const names = ['P', 'Q', 'R', 'S'];
  const four = () => ({
    agents: names.map((name) => ({ name, role: name, goal: name, tools: name === 'S' ? ['search'] : [] })),
    tasks: names.map((name) => ({ description: `do ${name}`, agent: name })),
    pattern: 'sequential',
  });
  const tools = [function search(q: string) { return q; }, function add(a: number) { return a; }];
  beforeEach(() => { plan = JSON.stringify(four()); });

  it.each([[{}, 3], [{ maxAgents: 2 }, 2], [{ singleAgent: true }, 1], [{ maxAgents: 10 }, 4]])('with %j it plans at most %i agents and keeps every task', async (config, count) => {
    const auto = new AutoAgents({ llm: 'openai/gpt-4o-mini', tools, ...config });
    const planned = await auto.generate('Explain tea');
    expect(planned.agents.map(({ name }) => name)).toEqual(names.slice(0, count));
    expect(planned.tasks.map(({ agent }) => agent)).toEqual(names.map((name, i) => (i < count ? name : names[count - 1])));
    expect(planned.agents[count - 1].tools).toEqual(['search']);
    expect(server.seen[0].prompt).toContain(`Maximum number of agents: ${(config as any).singleAgent ? 1 : (config as any).maxAgents ?? 3}`);
    const { tasks } = await (await auto.createTeam(planned)).start(undefined, { returnResult: true });
    expect(tasks.map(({ status }) => status)).toEqual(names.map(() => 'completed'));
  });

  it.each([0, 11, 1.5])('refuses maxAgents %s', (maxAgents) => {
    expect(() => new AutoAgents({ maxAgents })).toThrow(RangeError);
  });

  it.each([['parallel', 'parallel'], ['sequential', 'sequential'], ['orchestrator-workers', 'hierarchical'], [undefined, 'parallel']] as const)('pattern %s runs %s, whatever the plan says', async (pattern, process) => {
    plan = JSON.stringify({ ...four(), pattern: pattern === 'parallel' ? 'sequential' : 'parallel' });
    const auto = new AutoAgents({ llm: 'openai/gpt-4o-mini', pattern });
    const planned = await auto.generate('Explain tea');
    expect([planned.pattern, ((await auto.createTeam(planned)) as any).process]).toEqual([process, process]);
  });

  it('gives every agent all tools when the plan names none', async () => {
    const auto = new AutoAgents({ llm: 'openai/gpt-4o-mini', tools });
    const { agents } = (await auto.createTeam({ ...four(), agents: [{ name: 'P', role: 'r', goal: 'g' }] } as any)) as any;
    expect(agents[0].tools.map((tool: any) => tool.function.name)).toEqual(['search', 'add']);
  });

  it('asks again for a plan it cannot use, and says why', async () => {
    const replies = ['{"agents": [{"name": "P"}]}', '{"agents": ', JSON.stringify(four())];
    planFor = () => replies[server.seen.length - 1];
    const planned = await new AutoAgents({ llm: 'openai/gpt-4o-mini' }).generate('Explain tea');
    expect(planned.agents).toHaveLength(3);
    expect(server.seen).toHaveLength(3);
    expect(server.seen[1].prompt).toContain('"tasks" must be a list with at least one item');
  });

  it('passes options on to the team and its agents, and keeps the key out of sight', async () => {
    delete process.env.OPENAI_API_KEY;
    delete process.env.OPENAI_BASE_URL;
    const done: string[] = [];
    const auto = new AutoAgents({
      llm: 'openai/gpt-4o-mini', apiKey: 'sk-own', baseURL: server.url, memory: true,
      hooks: { onTaskComplete: (task) => { done.push(task.name); } },
    });
    expect(await auto.start('Explain tea')).toHaveLength(4);
    expect(done).toHaveLength(4);
    expect(server.seen).toHaveLength(5);
    expect(JSON.stringify(auto)).not.toContain('sk-own');
  });
});

it('can be cancelled while it still plans', async () => {
  plan = new Promise(() => undefined);
  const stop = new AbortController();
  const run = new AutoAgents({ llm: 'openai/gpt-4o-mini' }).start('Explain tea', { signal: stop.signal });
  while (server.seen.length === 0) await new Promise((resolve) => setTimeout(resolve, 5));
  stop.abort();
  await expect(run).rejects.toMatchObject({ name: 'AbortError', code: 'CANCELLED' });
});
