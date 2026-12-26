import { startModelServer, type ModelScript, type ModelServer } from '../../helpers/http-model-server';
import { Agent, ContextManager } from '../../../src/index';
import { chatInScope, forkContext } from '../../../src/workflows/loop-scope';

let server: ModelServer;
const serve = async (script: ModelScript) => (server = await startModelServer(script));
afterEach(async () => { await server?.close(); jest.restoreAllMocks(); });

const agent = (config: Record<string, unknown> = {}) =>
  new Agent({ instructions: 'Help.', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, verbose: false, stream: false, ...config } as any);
/** The same server through the AI SDK, which other providers use. */
const viaAiSdk = (config: Record<string, unknown> = {}) =>
  agent({ llm: 'anthropic/claude-3-5-haiku-latest', ...config });

const tooLong = { status: 400, error: { message: "This model's maximum context length is 8192 tokens.", code: 'context_length_exceeded' } };
const read = async (stream: AsyncIterable<unknown>) => { for await (const _ of stream) { /* to the end */ } };
const chars = (messages: any[]) => messages.reduce((n, m) => n + String(m.content ?? '').length, 0);

/** Every tool call is followed by its result, and there is no result without its call. */
function expectWhole(messages: any[]) {
  let open: string[] = [];
  for (const m of messages) {
    if (m.role === 'tool') {
      expect(open).toContain(m.tool_call_id);
      open = open.filter((id) => id !== m.tool_call_id);
      continue;
    }
    expect(open).toEqual([]);
    open = (m.tool_calls ?? []).map((c: any) => c.id);
  }
  expect(open).toEqual([]);
}

function look(q: string) { return `found ${q}`; }

describe('tool results in later turns', () => {
  const script: ModelScript = [{ tools: [{ name: 'look', args: { q: 'x' }, id: 'c1' }] }, { text: 'ok' }, { text: 'again' }];

  it.each(['chat', 'start', 'stream'] as const)('are sent again after %s()', async (how) => {
    await serve(script);
    const a = agent({ tools: [look], stream: how === 'stream' });
    if (how === 'stream') await read(a.stream('look it up'));
    else await a[how]('look it up');
    await a.chat('what did it say');
    expect(server.requests[2].messages.slice(1)).toEqual([
      { role: 'user', content: 'look it up' },
      expect.objectContaining({ role: 'assistant', tool_calls: [expect.objectContaining({ id: 'c1' })] }),
      expect.objectContaining({ role: 'tool', tool_call_id: 'c1', content: 'found x' }),
      { role: 'assistant', content: 'ok' },
      { role: 'user', content: 'what did it say' },
    ]);
  });

  it('are sent again to Anthropic', async () => {
    await serve(script);
    const a = viaAiSdk({ tools: [look] });
    await a.chat('look it up');
    await a.chat('what did it say');
    const sent = JSON.stringify(server.requests[2].messages);
    expect(sent).toContain('"tool_use"');
    expect(sent).toContain('found x');
  });

  it('stay in the branch of a workflow that ran the tool', async () => {
    await serve(script);
    const a = agent({ tools: [look] });
    const branch = forkContext({ workflowId: 'w', stepResults: new Map(), metadata: {}, get: () => undefined, set: () => undefined });
    await chatInScope(a, 'look it up', branch);
    await chatInScope(a, 'what did it say', branch);
    expect(server.requests[2].toolMessages).toHaveLength(1);
    expect(a.getHistory()).toEqual([]);
  });
});

describe('context', () => {
  const long = 'z'.repeat(1000);

  it.each([['OpenAI', agent], ['Anthropic', viaAiSdk]])('bounds a long conversation and keeps the history in full (%s)', async (_, make) => {
    await serve(() => ({ text: 'y'.repeat(1000) }));
    const a = make({ context: { maxTokens: 3000 } });
    for (let i = 0; i < 20; i++) await a.chat(`${i} ${long}`);
    for (const { body, messages } of server.requests) {
      expect(JSON.stringify(body).length).toBeLessThan(2000 * 4 * 1.25);
      expect(messages.find((m) => m.role !== 'system').role).toBe('user');
    }
    expect(JSON.stringify(server.requests[19].messages)).toContain(`19 ${long}`);
    expect(a.getHistory()).toHaveLength(40);
  });

  it('keeps the start of the request the same for several turns, so that providers can cache it', async () => {
    await serve(() => ({ text: 'y'.repeat(200) }));
    const a = agent({ context: { maxTokens: 5000 } });
    for (let i = 0; i < 80; i++) await a.chat(`${i} ${'z'.repeat(200)}`);
    const starts = new Set(server.requests.map((r) => r.messages[1].content));
    expect(starts.size).toBeLessThanOrEqual(80 / 7);
    expect(starts.size).toBeGreaterThan(1);
  });

  it('never parts a tool call from its result', async () => {
    let n = 0;
    await serve(({ messages }) => (messages[messages.length - 1].role === 'user'
      ? { tools: [{ name: 'look', args: { q: 'a' }, id: `a${++n}` }, { name: 'look', args: { q: 'b' }, id: `b${n}` }] }
      : { text: 'y'.repeat(300) }));
    const a = agent({ context: { maxTokens: 1500 }, tools: [function look(q: string) { return q.repeat(400); }] });
    for (let i = 0; i < 15; i++) await a.chat(`question ${i}`);
    server.requests.forEach((r) => expectWhole(r.messages));
    expect(Math.max(...server.requests.map((r) => r.messages.length))).toBeLessThan(20);
    expectWhole(a.getHistory());
    expect(a.getHistory()).toHaveLength(15 * 5);
  });

  it('shortens the results of the turn itself when they alone are too long, but keeps them in full', async () => {
    await serve([{ tools: [{ name: 'fetchPage', args: {}, id: 'c1' }] }, { text: 'ok' }]);
    const page = `BEGIN${'p'.repeat(50_000)}END`;
    const a = agent({ context: { maxTokens: 4000 }, tools: [function fetchPage() { return page; }] });
    await a.chat('read it');
    const sent = server.requests[1].toolMessages[0].content;
    expect(sent.length).toBeLessThan(3000 * 4);
    expect(sent).toMatch(/^BEGIN[^]*truncated[^]*END$/);
    expect(a.getHistory()[2].content).toBe(page);
  });

  it('sends a conversation that fits as it is', async () => {
    await serve(() => ({ text: 'yes' }));
    const a = agent({ context: true });
    for (let i = 0; i < 30; i++) await a.chat(`q${i}`);
    expect(server.requests[29].messages).toHaveLength(1 + 29 * 2 + 1);
  });

  it.each([true, 'sliding_window', 'truncate', 'summarize', { historyRatio: 0.5 }])('follows the window of the model with %p', async (context) => {
    await serve(() => ({ text: 'ok' }));
    const a = agent({ context, llm: 'gpt-4' }); // 8,192 tokens
    a.setHistory(Array.from({ length: 200 }, (_, i) => ({ role: i % 2 ? 'assistant' : 'user', content: long }) as any));
    await a.chat('go');
    expect(chars(server.requests[0].messages)).toBeLessThan(8192 * 4);
    expect(chars(server.requests[0].messages)).toBeGreaterThan(4000);
  });

  it('always sends the system messages a saved chat begins with', async () => {
    await serve(() => ({ text: 'ok' }));
    const saved = ['the user is Ann', ...Array(20).fill(long)].map((content, i) =>
      ({ id: `${i}`, role: i === 0 ? 'system' : i % 2 ? 'user' : 'assistant', content, createdAt: i }));
    const a = agent({ context: { maxTokens: 2000 }, sessionId: 's', db: { getMessages: async () => saved, saveMessage: async () => undefined } });
    await a.chat('one');
    await a.chat('two');
    for (const r of server.requests) {
      expect(r.messages[1].content).toBe('the user is Ann');
      expect(r.messages[2].role).toBe('user');
      expect(r.messages.length).toBeLessThan(10);
    }
  });

  it('uses the limits of a ContextManager made by the caller', async () => {
    await serve(() => ({ text: 'ok' }));
    const a = agent({ context: new ContextManager({ maxTokens: 1200, outputReserve: 200, keepRecentTurns: 2 }) });
    a.setHistory(Array.from({ length: 10 }, (_, i) => ({ role: i % 2 ? 'assistant' : 'user', content: `${i} ${long}` }) as any));
    await a.chat('go');
    expect(server.requests[0].messages.slice(1).map((m) => m.content.split(' ')[0])).toEqual(['8', '9', 'go']);
  });

  it('does not bound the turns of another conversation by this one', async () => {
    await serve(() => ({ text: 'y'.repeat(1000) }));
    const a = agent({ context: { maxTokens: 3000 } });
    for (let i = 0; i < 10; i++) await a.chat(long);
    a.setHistory([{ role: 'user', content: 'new' }, { role: 'assistant', content: 'start' }]);
    await a.chat('go');
    expect(server.requests[10].messages.slice(1).map((m) => m.content)).toEqual(['new', 'start', 'go']);
  });

  it('holds with overlapping turns', async () => {
    await serve(() => ({ text: 'y'.repeat(500) }));
    const a = agent({ context: { maxTokens: 3000 } });
    for (let i = 0; i < 5; i++) await Promise.all(Array.from({ length: 5 }, (_, j) => a.chat(`${i}.${j} ${'z'.repeat(500)}`)));
    server.requests.forEach((r) => expect(chars(r.messages)).toBeLessThan(2000 * 4));
    expect(a.getHistory()).toHaveLength(50);
  });
});

describe('a request the provider refuses as too long', () => {
  const refuse = (max: number, then: ModelScript): ModelScript => (request, i) =>
    (JSON.stringify(request.messages).length > max ? tooLong : typeof then === 'function' ? then(request, i) : then[0]);
  const history = (n: number) => Array.from({ length: n }, (_, i) => ({ role: i % 2 ? 'assistant' : 'user', content: 'z'.repeat(500) }) as any);

  it.each([undefined, true])('is sent again with fewer old turns, and stays short afterwards (context: %p)', async (context) => {
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
    await serve(refuse(6000, [{ text: 'ok' }]));
    const a = agent({ context, verbose: true });
    a.setHistory(history(20));
    expect(await a.chat('go')).toBe('ok');
    const used = server.requests.length;
    expect(used).toBeGreaterThan(1);
    for (let i = 0; i < 10; i++) expect(await a.chat('z'.repeat(500))).toBe('ok');
    expect(server.requests).toHaveLength(used + 10);
    expect(a.getHistory()).toHaveLength(20 + 22);
    expect(warn.mock.calls.flat().join(' ')).toContain('too long');
  });

  it('is sent again by stream()', async () => {
    await serve(refuse(6000, [{ text: 'ok' }]));
    const a = agent({ stream: true });
    a.setHistory(history(20));
    let text = '';
    for await (const part of a.stream('go')) text += part;
    expect(text).toBe('ok');
  });

  it('is recognised by the message alone, as Anthropic says it', async () => {
    await serve((request) => (JSON.stringify(request.messages).length > 6000
      ? { status: 400, error: { type: 'invalid_request_error', message: 'prompt is too long: 210000 tokens > 200000 maximum' } } : { text: 'ok' }));
    const a = viaAiSdk();
    a.setHistory(history(20));
    expect(await a.chat('go')).toBe('ok');
  });

  it('does not run a tool again', async () => {
    let paid = 0;
    await serve((request) => (!request.toolMessages.length ? { tools: [{ name: 'pay', args: {}, id: 'c1' }] }
      : JSON.stringify(request.messages).length > 9000 ? tooLong : { text: 'paid' }));
    const a = agent({ tools: [function pay() { paid++; return 'r'.repeat(20_000); }] });
    a.setHistory(history(6));
    expect(await a.chat('pay')).toBe('paid');
    expect(paid).toBe(1);
    server.requests.forEach((r) => expectWhole(r.messages));
    expect(a.getHistory().find((m) => m.role === 'tool')!.content).toHaveLength(20_000);
  });

  it('fails with the error of the provider when nothing can be left out', async () => {
    await serve(() => tooLong);
    const a = agent();
    await expect(a.chat('go')).rejects.toMatchObject({ status: 400, code: 'context_length_exceeded' });
    expect(server.requests).toHaveLength(1);
    expect(a.getHistory()).toEqual([]);
  });

  it('gives up after three shorter requests and leaves the conversation as it was', async () => {
    await serve(() => tooLong);
    const a = agent();
    a.setHistory(history(64));
    await expect(a.chat('go')).rejects.toMatchObject({ code: 'context_length_exceeded' });
    expect(server.requests).toHaveLength(4);
    server.setScript([{ text: 'ok' }]);
    await a.chat('go');
    expect(server.requests[4].messages).toHaveLength(66);
  });
});
