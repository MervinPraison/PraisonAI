import { startModelServer } from '../../helpers/http-model-server';
import { Agent, Task } from '../../../src';
import { AgentFlow, repeat, Repeat } from '../../../src/workflows';

describe('the exported repeat()', () => {
  const agent = { chat: jest.fn(async (prompt: string) => `${prompt}!`) };
  beforeEach(() => agent.chat.mockClear());

  it('repeats an agent, as its documentation shows', async () => {
    const seen: number[] = [];
    const result = await repeat(agent, {
      until: (ctx) => { seen.push(ctx.iteration); return ctx.iteration >= 2; },
      maxIterations: 5,
    }).run('go');
    expect(result).toMatchObject({ result: 'go!', count: 3, conditionMet: true });
    expect(seen).toEqual([0, 1, 2]);
  });

  it('needs no options, and is a workflow step like Repeat', async () => {
    const step = repeat(agent);
    expect(step).toBeInstanceOf(Repeat);
    expect((await step.run('go')).count).toBe(10);
    agent.chat.mockClear();
    await new AgentFlow({ steps: [repeat(agent, { maxIterations: 2 })] } as any).run('go');
    expect(agent.chat).toHaveBeenCalledTimes(2);
  });

  it('repeats a Task outside a flow, with its own last answer', async () => {
    const server = await startModelServer((_request, index) => ({ text: `answer ${index + 1}` }));
    try {
      const writer = new Agent({ name: 'Writer', instructions: 'You write', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, verbose: false });
      const result = await repeat(new Task({ description: 'Improve it. The order was: {{input}}', agent: writer }), { maxIterations: 2 }).run('a poem');
      expect(result).toMatchObject({ iterations: ['answer 1', 'answer 2'], result: 'answer 2' });
      const asked = server.requests.map(({ messages }: any) => String(messages.at(-1).content));
      for (const prompt of asked) expect(prompt).toContain('The order was: a poem');
      expect(asked[1]).toContain('answer 1');
    } finally {
      await server.close();
    }
  });

  it('still runs a function a number of times', async () => {
    const work = repeat(async (i) => i * 2, 3);
    expect(work).toBeInstanceOf(Promise);
    await expect(work).resolves.toEqual([0, 2, 4]);
    await expect(repeat(async () => 1, 0)).resolves.toEqual([]);
  });
});
