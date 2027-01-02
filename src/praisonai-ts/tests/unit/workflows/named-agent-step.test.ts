/** AGENTS.md 9.1: a step can be an Agent, also one that `.step()` gives a name. */
import { Agent } from '../../../src/agent/simple';
import { AgentFlow, type StepCacheProtocol } from '../../../src/workflows';
import { InMemoryStepCache } from '../../../src/workflows/step-cache';

const agentThat = (says: string) => ({ name: says, chat: jest.fn(async (prompt: string) => `${says}(${prompt})`) });

describe('AgentFlow.step(name, agent)', () => {
  it('runs the agent on the output of the step before, under the given name', async () => {
    const writer = agentThat('writer');
    const flow = new AgentFlow<string>('article')
      .step('facts', async (topic) => `facts about ${topic}`)
      .step('write', writer)
      .step('end', async (article) => `${article}.`);

    const { output, results } = await flow.run('tea');

    expect(output).toBe('writer(facts about tea).');
    expect(results.map((result) => result.stepName)).toEqual(['facts', 'write', 'end']);
  });

  it('takes an Agent, which is drawn with its step', async () => {
    const flow = new AgentFlow('flow').step('write', new Agent({ name: 'writer', instructions: 'Write.' }));

    expect((await flow.toGraph()).edges).toContainEqual(expect.objectContaining({ source: 'step:write', target: 'agent:writer', kind: 'assigned' }));
  });

  it('does not take what another agent answered from the cache', async () => {
    const cache: StepCacheProtocol = new InMemoryStepCache();
    const run = (says: string) => new AgentFlow({ name: 'f', cache }).step('a', agentThat(says)).run('x');

    expect((await run('one')).output).toBe('one(x)');
    expect((await run('two')).output).toBe('two(x)');
  });

  it('still refuses what is neither a function nor an agent', () => {
    expect(() => new AgentFlow('flow').step('a', {} as never)).toThrow('Unsupported workflow step');
  });
});
