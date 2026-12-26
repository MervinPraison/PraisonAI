/** Streams of an agent whose answer is rejected by a guardrail or improved by reflection. */
import { startModelServer, type ModelScript, type ModelServer } from '../../helpers/http-model-server';
import { Agent, type AgentEvent } from '../../../src/agent/simple';

describe('a stream whose answer is replaced', () => {
  let server: ModelServer;
  beforeEach(async () => { server = await startModelServer(); });
  afterEach(() => server.close());

  const agent = (script: ModelScript, extra: object) => {
    server.setScript(script);
    return new Agent({
      instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'dummy', baseURL: server.url, verbose: false, stream: true, ...extra,
    });
  };
  const mustSayGood = (text: string) => ({ status: text.includes('good') ? 'passed' : 'failed', message: 'say good' }) as any;
  const guarded = { guardrails: mustSayGood, maxGuardrailRetries: 1 };
  const critique = (satisfactory: string) => ({ text: JSON.stringify({ reflection: 'add detail', satisfactory }) });
  const all = async <T>(items: AsyncIterable<T>) => {
    const list: T[] = [];
    for await (const item of items) list.push(item);
    return list;
  };
  const withTool = [{ text: 'Let me check. ', tools: [{ name: 'lookUp' , args: {} }] }, { text: 'bad one' }, { text: 'good one' }];
  const tools = [function lookUp() { return 'found'; }];

  it('streamEvents() shows the answer live and says when it is withdrawn', async () => {
    const events = await all(agent([{ text: 'bad' }, { text: 'good' }], guarded).streamEvents('go'));
    expect(events).toEqual<AgentEvent[]>([
      { type: 'text', delta: 'bad', provisional: true },
      { type: 'retry', reason: expect.stringContaining('say good'), text: '' },
      { type: 'text', delta: 'good', provisional: true },
      { type: 'finish', text: 'good' },
    ]);
  });

  it('keeps what was said before a tool call', async () => {
    const events = await all(agent(withTool, { ...guarded, tools }).streamEvents('go'));
    expect(events.map((event) => event.type)).toEqual([
      'text', 'text', 'text', 'tool_call', 'tool_result', 'text', 'text', 'retry', 'text', 'text', 'finish',
    ]);
    expect(events.find((event) => event.type === 'retry')).toMatchObject({ text: 'Let me check. ' });
  });

  it('stream() yields only text that stays', async () => {
    expect((await all(agent(withTool, { ...guarded, tools }).stream('go'))).join('')).toBe('Let me check. good one');
    const improved = [{ text: 'DRAFT' }, critique('no'), { text: 'BETTER' }, critique('yes')];
    expect((await all(agent(improved, { reflection: true }).stream('go'))).join('')).toBe('BETTER');
    const kept = [{ text: 'FINE' }, critique('yes')];
    expect((await all(agent(kept, { reflection: true }).stream('go'))).join('')).toBe('FINE');
  });

  it('stream() yields nothing of an answer that is refused in the end', async () => {
    const seen: string[] = [];
    await expect((async () => {
      for await (const token of agent([{ text: 'bad' }, { text: 'worse' }], guarded).stream('go')) seen.push(token);
    })()).rejects.toThrow('say good');
    expect(seen).toEqual([]);
  });

  it('works without streamed tokens too', async () => {
    const plain = { ...guarded, reflection: true, stream: false };
    const script = [{ text: 'bad' }, critique('yes'), { text: 'good' }, critique('no'), { text: 'good, better' }, critique('yes')];
    expect(await all(agent(script, plain).stream('go'))).toEqual(['good, better']);
    expect((await all(agent(script, plain).streamEvents('go'))).at(-1)).toEqual({ type: 'finish', text: 'good, better' });
  });

  it('leaves other agents as they are: live, and unmarked', async () => {
    const plain = agent([{ text: 'a b' }], { guardrails: () => true, maxGuardrailRetries: 0 });
    expect(await all(plain.streamEvents('go'))).toEqual([
      { type: 'text', delta: 'a ' }, { type: 'text', delta: 'b' }, { type: 'finish', text: 'a b' },
    ]);
  });
});
