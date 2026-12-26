/** Whose conversation an agent continues when a flow runs several branches or items at once. */
import { startTeamModelServer, type TeamModelServer } from '../agent/team-model-server';
import { Agent, AgentFlow, Include, Loop, Parallel, YAMLWorkflowParser } from '../../../src';

const items = ['x', 'y', 'z'];
let server: TeamModelServer;
let savedEnv: NodeJS.ProcessEnv;
beforeEach(async () => {
  savedEnv = { ...process.env };
  server = await startTeamModelServer((request) => `re ${request.prompt}`);
  process.env.OPENAI_BASE_URL = server.url;
  process.env.OPENAI_API_KEY = 'dummy';
});
afterEach(async () => { process.env = savedEnv; await server.close(); });

const agent = (name: string, more: object = {}) =>
  new Agent({ name, instructions: name, llm: 'gpt-4o-mini', verbose: false, stream: false, ...more });
/** The user turns of every request, in the order they arrived. */
const userTurns = () => server.seen.map((request) =>
  JSON.parse(request.all).filter((m: any) => m.role === 'user').map((m: any) => m.content));

it('an agent that only one branch uses keeps its own conversation', async () => {
  const [a, b] = [agent('A'), agent('B')];
  const flow = new AgentFlow('flow').addStep(new Parallel([a, b]));
  await flow.run('one');
  await flow.run('two');
  expect(userTurns().slice(2)).toEqual([['one', 'two'], ['one', 'two']]);
  await a.chat('three');
  expect(userTurns().pop()).toEqual(['one', 'two', 'three']);
});

it.each([
  ['agents', (a: Agent) => [a, a]],
  ['flow.agent() steps', (a: Agent) => ['p', 'q'].map((name) => new Include(null, new AgentFlow(name).agent(a)))],
])('an agent that two branches use does not read the other branch (%s)', async (_name, branches) => {
  const a = agent('A');
  await a.chat('before');
  // One at a time, so that the second would see all of the first.
  await new AgentFlow('flow').addStep(new Parallel(branches(a), 1)).run('go');
  expect(userTurns().slice(1)).toEqual([['before', 'go'], ['before', 'go']]);
  expect(a.getHistory()).toHaveLength(2);
});

it('items stay apart in a flow that a parallel loop includes', async () => {
  const a = agent('A');
  for (const inner of [new AgentFlow({ name: 'steps', steps: [a, a] }), new AgentFlow('calls').agent(a).agent(a)]) {
    server.seen.length = 0;
    await new AgentFlow('flow').addStep(new Loop(new Include(null, inner), { over: 'items', parallel: true, maxWorkers: 1 }))
      .run('go', { variables: { items } });
    expect(userTurns()).toEqual(items.flatMap((item) => [[item], [item, `re ${item}`]]));
  }
});

it('items stay apart in a YAML parallel loop', async () => {
  const flow = new YAMLWorkflowParser().parseString(`
name: digest
agents:
  writer: { name: Writer, role: Writer, llm: gpt-4o-mini }
variables: { items: [x, y, z] }
steps:
  - loop: { over: items, parallel: true, max_workers: 1 }
    agent: writer
    action: "Summarise {{item}}"
`);
  await flow.run('go');
  expect(userTurns()).toEqual(items.map((item) => [`Summarise ${item}`]));
});

it('items that run at once still start from the saved session, and are saved to it', async () => {
  const rows = [{ role: 'user', content: 'my name is Bo' }, { role: 'assistant', content: 'hi Bo' }];
  const db = {
    connect: async () => {}, disconnect: async () => {}, getMessages: async () => [...rows],
    saveMessage: async (row: any) => { rows.push({ role: row.role, content: row.content }); },
  };
  const a = agent('A', { db, sessionId: 's' });
  await new AgentFlow('flow').addStep(new Loop(a, { over: 'items', parallel: true })).run('go', { variables: { items } });
  // They run at once, so their requests may arrive in any order.
  expect(userTurns().sort()).toEqual([...items].sort().map((item) => ['my name is Bo', item]));
  const saved = rows.map((row) => row.content);
  for (const item of items) expect(saved).toEqual(expect.arrayContaining([item, `re ${item}`]));
  expect(rows).toHaveLength(8);
});

it('a cached answer is not used in a branch that said something else before', async () => {
  const a = agent('A', { cache: true });
  const branch = (first: string) => new Include(null, new AgentFlow(first)
    .addStep({ name: 'first', execute: async () => first }).agent(a)
    .addStep({ name: 'second', execute: async () => 'and now?' }).agent(a));
  const run = () => new AgentFlow('flow').addStep(new Parallel([branch('p'), branch('q')], 1)).run('go');
  await run();
  expect(userTurns()).toEqual([['p'], ['p', 'and now?'], ['q'], ['q', 'and now?']]);
  await run();
  expect(server.seen).toHaveLength(4);
});

it('a cached answer is used inside a parallel loop too', async () => {
  const a = agent('A', { cache: true });
  await new AgentFlow('flow').addStep(new Loop(a, { over: 'items', parallel: true, maxWorkers: 1 }))
    .run('go', { variables: { items: ['x', 'x'] } });
  expect(server.seen).toHaveLength(1);
});
