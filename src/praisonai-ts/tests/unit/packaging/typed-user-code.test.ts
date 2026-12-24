/**
 * Code that compiled against 1.10.0 and must keep compiling. ts-jest reports a
 * type error in this file as a failure.
 */
import { Agent, AgentTeam, type AgentTeamConfig, type KnowledgeBase } from '../../../src';

class Librarian extends Agent {
  override getKnowledge(): KnowledgeBase | undefined {
    return undefined;
  }
}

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
});
