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

  it('still runs a function a number of times', async () => {
    const work = repeat(async (i) => i * 2, 3);
    expect(work).toBeInstanceOf(Promise);
    await expect(work).resolves.toEqual([0, 2, 4]);
    await expect(repeat(async () => 1, 0)).resolves.toEqual([]);
  });
});
