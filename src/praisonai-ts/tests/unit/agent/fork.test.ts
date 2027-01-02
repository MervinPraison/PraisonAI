/** What a copy of an agent takes over from the agent it was made from. */
import { startTinyChatServer, talk, type TinyChatServer } from '../../helpers/tiny-chat-server';
import { Agent, type SimpleAgentConfig } from '../../../src/agent/simple';
import { forkAgent } from '../../../src/agent/fork';
import { Memory } from '../../../src/memory/memory';

describe('forkAgent and memory', () => {
  let server: TinyChatServer;
  beforeEach(async () => { server = await startTinyChatServer(() => ({ text: 'ok' })); });
  afterEach(() => server.close());

  const agent = (memory: SimpleAgentConfig['memory']) => new Agent({
    name: 'A', instructions: 'sys', llm: 'gpt-4o-mini', apiKey: 'k', baseURL: server.url, verbose: false, stream: false, memory,
  });
  const systemOf = (body: any): string => body.messages[0].content;

  it.each([undefined, 'session-2'])('does not take over what earlier conversations said (session: %s)', async (session) => {
    const template = agent(true);
    await template.chat('my code word is heron');
    const copy = forkAgent(template, session);
    await copy.chat('heron');
    expect(systemOf(server.requests[1])).not.toContain('code word');
    expect(talk(server.requests[1])).toEqual(['user: heron']);

    await template.chat('heron');
    expect(systemOf(server.requests[2])).toContain('my code word is heron');
  });

  it('takes over what was put into the memory by hand, and its settings', async () => {
    const memory = new Memory({ maxEntries: 3 });
    await memory.add('the office opens at nine', 'system');
    const template = agent(memory);
    await template.chat('hello');
    const copy = forkAgent(template);
    await copy.chat('office');
    expect(systemOf(server.requests[1])).toContain('the office opens at nine');
    await copy.chat('more');
    expect(copy.getMemory().size).toBe(3);
    expect(memory.size).toBe(3);
  });

  it('shares a custom memory store', async () => {
    const store = { search: async () => [], add: jest.fn(async () => undefined) };
    await forkAgent(agent(store)).chat('hi');
    expect(store.add).toHaveBeenCalledTimes(2);
  });

  it('rejects a subclass with an own arrow chat override unless a factory is used', () => {
    class ArrowAgent extends Agent {
      override chat: any = async (prompt: string) => super.chat(prompt);
    }
    const template = new ArrowAgent({
      name: 'Arrow', instructions: 'sys', llm: 'gpt-4o-mini', apiKey: 'k', baseURL: server.url, verbose: false, stream: false,
    });
    expect(() => forkAgent(template)).toThrow(/factory function/i);
  });

  it('rejects an SDK agent with an own streamEvents override or own chat getter', () => {
    class StreamEventsAgent extends Agent {
      override streamEvents: any = async function* () { yield { type: 'done' }; };
    }
    const withStreamEvents = new StreamEventsAgent({
      name: 'SE', instructions: 'sys', llm: 'gpt-4o-mini', apiKey: 'k', baseURL: server.url, verbose: false, stream: false,
    });
    expect(() => forkAgent(withStreamEvents)).toThrow(/streamEvents.*factory function/i);

    const withGetter = agent(false);
    Object.defineProperty(withGetter, 'chat', {
      get: () => async () => 'hijacked',
      configurable: true,
    });
    expect(() => forkAgent(withGetter)).toThrow(/chat.*factory function/i);
  });

  it('allows non-SDK plain objects with an own chat method', async () => {
    const custom = { name: 'custom', chat: async (prompt: string) => `echo:${prompt}` };
    const copy = forkAgent(custom);
    expect(copy.name).toBe('custom');
    await expect(copy.chat('hi')).resolves.toBe('echo:hi');
  });
});
