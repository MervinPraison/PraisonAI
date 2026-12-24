/** AutoAgents plans a team and runs it. Real HTTP, no model. */
process.env.PRAISONAI_PARITY_SILENT = '1';

import { startTeamModelServer, type SeenRequest, type TeamModelServer } from '../agent/team-model-server';
import { AutoAgents } from '../../../src/auto';
import { Logger } from '../../../src/utils/logger';

let server: TeamModelServer;
let plan: string | Promise<string>;
const savedEnv = { ...process.env };
const isPlanner = (request: SeenRequest) => request.all.includes('AI agent architect');

beforeEach(async () => {
  server = await startTeamModelServer((request) => (isPlanner(request) ? plan : `answer to: ${request.prompt.split('\n')[0]}`));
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

it('can be cancelled while it still plans', async () => {
  plan = new Promise(() => undefined);
  const stop = new AbortController();
  const run = new AutoAgents({ llm: 'openai/gpt-4o-mini' }).start('Explain tea', { signal: stop.signal });
  while (server.seen.length === 0) await new Promise((resolve) => setTimeout(resolve, 5));
  stop.abort();
  await expect(run).rejects.toMatchObject({ name: 'AbortError', code: 'CANCELLED' });
});
