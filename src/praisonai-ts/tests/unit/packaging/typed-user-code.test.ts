/**
 * Code that compiled against an earlier version and must keep compiling:
 * `tsc -p tsconfig.test.json` reads this file.
 */
import {
  Agent, AgentTeam, Task,
  type AgentChatOptions, type AgentEvent, type AgentStreamOptions, type AgentTeamConfig, type KnowledgeBase, type TeamTask,
} from '../../../src';
import { mockModel } from '../../../src/testing';

class Librarian extends Agent {
  override getKnowledge(): KnowledgeBase | undefined {
    return undefined;
  }
}

/** Written for 1.13.0: each method takes what `Agent` took, and passes it on. */
class Polite extends Agent {
  override async start(
    prompt?: string, previousResult?: string | AgentStreamOptions, onToken?: (token: string) => void,
    signal?: AbortSignal, onEvent?: (event: AgentEvent) => void, options?: AgentChatOptions,
  ): Promise<string> {
    return super.start(`Please: ${prompt}`, previousResult, onToken, signal, onEvent, options);
  }
  override async chat(prompt: any, previousResult?: any, signal?: AbortSignal, options?: AgentChatOptions): Promise<any> {
    return super.chat(`Please: ${prompt}`, previousResult, signal, options);
  }
  override stream(prompt: string, opts?: AgentStreamOptions): AsyncIterable<string> { return super.stream(prompt, opts); }
  override streamEvents(prompt: string, opts?: AgentStreamOptions): AsyncIterable<AgentEvent> { return super.streamEvents(prompt, opts); }
}
class Starter extends Agent {
  override async start(...args: Parameters<Agent['start']>): Promise<string> { return super.start(...args); }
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

describe('a subclass written for 1.13.0', () => {
  it('has its method called once with returnOutcome', async () => {
    const agent: Agent = new Polite({ instructions: 'x', llm: mockModel(['1', '2', '3']), verbose: false, rules: false });
    const outcomes = [
      await agent.start('greet me', { returnOutcome: true }),
      await agent.chat('greet me', { returnOutcome: true }),
      await agent.run('greet me', { returnOutcome: true }),
    ];
    expect(outcomes.map((run) => [run.output, run.messages[0].content])).toEqual(['1', '2', '3'].map((text) => [text, 'Please: greet me']));
  });

  it('may take the parameters of the method it replaces', async () => {
    const agent = new Starter({ instructions: 'x', llm: mockModel(['Hello']), verbose: false, rules: false });
    expect(await agent.start('Hi')).toBe('Hello');
  });
});
