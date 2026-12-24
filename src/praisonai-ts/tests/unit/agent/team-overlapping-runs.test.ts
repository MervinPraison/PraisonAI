/** Runs of one team that overlap: each caller gets the answers to its own question. */
process.env.PRAISONAI_PARITY_SILENT = '1';

import { startTeamModelServer, type TeamModelServer } from './team-model-server';
import { Agent, AgentTeam, Task, type AgentTeamProcess, type TeamTask } from '../../../src/index';

let server: TeamModelServer;
let extraDelay: (system: string, prompt: string) => number;
const wait = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

beforeEach(async () => {
  extraDelay = () => 0;
  // The first member is quick and the last one slow, so runs overtake each other between tasks.
  server = await startTeamModelServer(async ({ system, prompt }) => {
    await wait(({ a: 5, b: 30, c: 60 }[system[0]] ?? 0) + extraDelay(system, prompt));
    return `${system[0]} for ${/Context: (\w+)/.exec(prompt)?.[1]}`;
  });
});
afterEach(() => server.close());

const agent = (name: string) =>
  new Agent({ name, instructions: name, llm: 'gpt-4o-mini', apiKey: 'dummy', baseURL: server.url, verbose: false, stream: false });

it.each<AgentTeamProcess>(['parallel', 'sequential', 'workflow'])('a %s team keeps the answers of overlapping runs apart', async (process) => {
  const team = new AgentTeam({ agents: ['a', 'b', 'c'].map(agent), process, verbose: false });
  const first = team.start('alice');
  await wait(25);
  const second = team.start('bob', { returnDict: true });
  expect(await Promise.all([first, second])).toEqual([
    ['a for alice', 'b for alice', 'c for alice'],
    { task_1: 'a for bob', task_2: 'b for bob', task_3: 'c for bob' },
  ]);
});

it('a shared context holds what one run produced, not what an overlapping one did', async () => {
  const team = new AgentTeam({ agents: ['a', 'b', 'c'].map(agent), context: true, verbose: false });
  await Promise.all(['alice', 'bob'].map((who) => team.start(who)));
  expect(server.seen).toHaveLength(6);
  expect(server.seen.filter(({ prompt }) => prompt.includes('alice') && prompt.includes('bob'))).toEqual([]);
});

describe.each<AgentTeamProcess>(['parallel', 'sequential'])('Task objects in a %s team', (process) => {
  const tasksOf = (): TeamTask[] => {
    const a: TeamTask = new Task({ name: 'a', description: 'A.', agent: agent('a') });
    const b: TeamTask = new Task({ name: 'b', description: 'B.', agent: agent('b'), context: [a] });
    const c: TeamTask = new Task({ name: 'c', description: 'C.', agent: agent('c'), context: [b], retainFullContext: true });
    return [a, b, c];
  };

  it('overlapping runs keep their answers and their context apart', async () => {
    const tasks = tasksOf();
    const team = new AgentTeam({ tasks, process, verbose: false });
    const first = team.start('alice');
    const others = [team.start('bob')];
    await wait(25);
    others.push(team.start('carol'));
    expect(await Promise.all([first, ...others])).toEqual(
      ['alice', 'bob', 'carol'].map((who) => ['a', 'b', 'c'].map((name) => `${name} for ${who}`)),
    );
    expect(server.seen).toHaveLength(9);
    for (const { prompt } of server.seen) {
      const who = /Context: (\w+)/.exec(prompt)![1];
      expect(['alice', 'bob', 'carol'].filter((name) => prompt.includes(name))).toEqual([who]);
    }
    expect(tasks.map((task) => task.result)).toMatchObject([{ raw: 'a for alice' }, { raw: 'b for alice' }, { raw: 'c for alice' }]);

    expect(await team.start('dave')).toEqual(['a for dave', 'b for dave', 'c for dave']);
  });
});

it('tasks left over from a run that failed do not reach the next run', async () => {
  let broken = true;
  // The task left over finishes after the next run's own `b`, but before its `c`.
  extraDelay = (system, prompt) => (system[0] === 'b' && prompt.includes('alice') ? 60 : system[0] === 'c' ? 100 : 0);
  const tasks = ['a', 'b', 'c'].map((name): TeamTask => new Task({
    name, description: name, agent: agent(name),
    hooks: { onTaskStart: () => { if (broken && name === 'a') throw new Error('broken'); } },
  }));
  const team = new AgentTeam({ tasks, process: 'parallel', verbose: false });
  await expect(team.start('alice')).rejects.toThrow('broken');
  broken = false;
  expect(await team.start('bob')).toEqual(['a for bob', 'b for bob', 'c for bob']);
});
