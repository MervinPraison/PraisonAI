/**
 * Code that compiled against 1.10.0 and must keep compiling. ts-jest reports a
 * type error in this file as a failure.
 */
import { Agent, AgentTeam, Task, type AgentTeamConfig, type KnowledgeBase, type TeamTask } from '../../../src';

class Librarian extends Agent {
  override getKnowledge(): KnowledgeBase | undefined {
    return undefined;
  }
}

class AnyTask extends Task {}
class StringTask extends Task<string> {}
class LengthTask extends Task<string, number> {}

const sizeOf = (config: AgentTeamConfig): number => config.agents.length;

describe('user code written for 1.10.0', () => {
  const agent = new Librarian({ instructions: 'x', verbose: false });

  it('may override getKnowledge()', () => {
    const knowledge: KnowledgeBase | undefined = agent.getKnowledge();
    expect(knowledge).toBeUndefined();
  });

  it('may read the agents of a team config', () => {
    expect(sizeOf({ agents: [agent], tasks: ['a'] })).toBe(1);
  });

  it('may leave agents out when the tasks name them', () => {
    expect(() => new AgentTeam({ tasks: [{ description: 'a', agent }], verbose: false })).not.toThrow();
  });

  it('may extend Task with no, one or two type arguments', () => {
    const text: Task<string> = new StringTask({ name: 'text', execute: async (input) => input.length });
    const length: Task<string, number> = new LengthTask({ name: 'length', execute: async (input) => input.length });
    expect([text, length, new AnyTask({ name: 'any', execute: async () => 1 })].map((step) => step.name)).toEqual(['text', 'length', 'any']);
  });

  it('gets a workflow step or a team task from new Task(), by its options', () => {
    const step = new Task({ name: 'step', execute: async (input: string) => input.length });
    const typed: Task<string, number> = step;
    const task: TeamTask = new Task({ description: 'write', agent });
    expect([typed.onError, task.description]).toEqual(['fail', 'write']);
  });
});
