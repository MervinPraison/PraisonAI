import { startModelServer, type ModelScript, type ModelServer, type RecordedRequest, type ScriptedReply } from '../../helpers/http-model-server';
import { Agent, AgentTeam, ContextManager } from '../../../src/index';
import { AGGRESSIVE_POLICY } from '../../../src/context/policy';
import { chatInScope, forkContext } from '../../../src/workflows/loop-scope';

let server: ModelServer;
afterEach(async () => { await server?.close(); jest.restoreAllMocks(); });

const isSummary = (r: RecordedRequest) => JSON.stringify(r.messages).includes('Summarize the following conversation');
const summaries = () => server.requests.filter(isSummary);
const turns = () => server.requests.filter((r) => !isSummary(r));
/** Everything of a request, wherever its protocol puts the system text. */
const all = (r: RecordedRequest) => JSON.stringify(r.body);

/** Numbers the summaries: "SUMMARY 1", "SUMMARY 2" and so on. */
async function serve(answer: ModelScript = () => ({ text: 'y'.repeat(1000) }), summary?: () => ScriptedReply) {
  let n = 0;
  server = await startModelServer((request, i) => (isSummary(request)
    ? (n++, summary?.() ?? { text: `SUMMARY ${n}` })
    : (answer as (r: RecordedRequest, i: number) => ScriptedReply)(request, i)));
}

const agent = (config: Record<string, unknown> = {}) =>
  new Agent({ instructions: 'Help.', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, verbose: false, stream: false, context: { strategy: 'summarize', maxTokens: 3000 }, ...config } as any);
const viaAiSdk = (config: Record<string, unknown> = {}) => agent({ llm: 'anthropic/claude-3-5-haiku-latest', ...config });
const long = (i: number | string) => `question-${i}. ${'z'.repeat(1000)}`;
const past = (n: number, chars = 1000) => Array.from({ length: n }, (_, i) =>
  ({ role: i % 2 ? 'assistant' : 'user', content: `past-${i}. ${'z'.repeat(chars)}` }) as any);

describe("context: 'summarize'", () => {
  it.each([['OpenAI', agent, 'openai'], ['Anthropic', viaAiSdk, 'anthropic']] as const)(
    'sends a summary in the place of old turns, and extends it (%s)', async (_, make, protocol) => {
      await serve();
      const a = make();
      for (let i = 0; i < 20; i++) await a.chat(long(i));
      server.requests.forEach((r) => expect(r.protocol).toBe(protocol));
      expect(turns()).toHaveLength(20);

      // Far fewer summaries than turns, and each is made from the one before and the turns since.
      const made = summaries();
      expect(made.length).toBeGreaterThan(1);
      expect(made.length).toBeLessThan(10);
      expect(all(made[0])).toContain('question-0.');
      expect(all(made[0])).not.toContain('SUMMARY');
      expect(all(made[1])).toContain('SUMMARY 1');
      expect(all(made[1])).not.toContain('question-0.');
      expect(all(made[0])).not.toContain('"tools"');

      // No turn is lost: each one is in a summary or in the request.
      const last = turns()[19];
      const read = made.map(all).join('') + all(last);
      for (let i = 0; i < 20; i++) expect(read).toContain(`question-${i}.`);
      expect(all(last)).toContain(`SUMMARY ${made.length}`);
      expect(all(last)).not.toContain(`SUMMARY ${made.length - 1}`);
      expect(last.messages.filter((m) => m.role === 'system').length).toBeLessThanOrEqual(1);
      expect(last.messages.find((m) => m.role !== 'system').role).toBe('user');
      turns().forEach((r) => expect(all(r).length).toBeLessThan(2000 * 4 * 1.25));

      expect(a.getHistory()).toHaveLength(40);
      expect(JSON.stringify(a.getHistory())).not.toContain('SUMMARY');
      expect(a.costSummary.llmCalls).toBe(20 + made.length);
    });

  const read = async (stream: AsyncIterable<any>) => {
    let text = '';
    for await (const part of stream) text += typeof part === 'string' ? part : part.type === 'text' ? part.delta : '';
    return text;
  };
  it.each([
    ['chat', (a: Agent) => a.chat('go')], ['start', (a: Agent) => a.start('go')],
    ['stream', (a: Agent) => read(a.stream('go'))], ['streamEvents', (a: Agent) => read(a.streamEvents('go'))],
  ] as const)('is used by %s(), which gives the answer only', async (_, run) => {
    for (const make of [agent, viaAiSdk]) {
      await serve(() => ({ text: 'the answer' }));
      const a = make({ stream: true });
      a.setHistory(past(10));
      expect(await run(a)).toBe('the answer');
      expect(summaries()).toHaveLength(1);
      expect(all(turns()[0])).toContain('SUMMARY 1');
      if (make === agent) await server.close();
    }
  });

  it.each([
    ['the preset, in the window of the model', { context: 'summarize', llm: 'gpt-4' }, 40],
    ['a policy', { context: { maxTokens: 3000, policy: AGGRESSIVE_POLICY } }, 10],
    ['a ContextManager', { context: new ContextManager({ maxTokens: 3000, strategy: 'summarise' }) }, 10],
  ])('can be given as %s', async (_, config, length) => {
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
    await serve(() => ({ text: 'ok' }));
    const a = agent(config);
    a.setHistory(past(length));
    await a.chat('go');
    expect(summaries()).toHaveLength(1);
    expect(warn).not.toHaveBeenCalled();
  });

  it('asks for no summary while the conversation fits, or with another strategy', async () => {
    await serve(() => ({ text: 'ok' }));
    const a = agent();
    for (let i = 0; i < 5; i++) await a.chat('short');
    const b = agent({ context: { strategy: 'sliding_window', maxTokens: 3000 } });
    b.setHistory(past(10));
    await b.chat('go');
    expect(summaries()).toHaveLength(0);
  });

  it('keeps tool calls with their results, and tells the summary about them', async () => {
    let n = 0;
    await serve(({ messages }) => (messages[messages.length - 1].role === 'user'
      ? { tools: [{ name: 'look', args: { q: `item${++n}` }, id: `c${n}` }] } : { text: 'y'.repeat(300) }));
    const a = agent({ tools: [function look(q: string) { return `found ${q} ${'r'.repeat(600)}`; }] });
    for (let i = 0; i < 15; i++) await a.chat(`question ${i}`);
    for (const { messages } of turns()) {
      messages.forEach((m, i) => {
        if (m.role === 'tool') expect(messages[i - 1].tool_calls[0].id).toBe(m.tool_call_id);
        if (m.tool_calls) expect(messages[i + 1].role).toBe('tool');
      });
    }
    expect(summaries().length).toBeGreaterThan(0);
    expect(all(summaries()[0])).toContain('called look');
    expect(all(summaries()[0])).toContain('found item1');
  });

  it('makes one when the results of the turn itself fill the window', async () => {
    await serve((r) => (r.toolMessages.length ? { text: 'done' } : { tools: [{ name: 'page', args: {}, id: 'c1' }] }));
    const a = agent({ tools: [function page() { return 'p'.repeat(4000); }] });
    a.setHistory(past(4));
    expect(await a.chat('go')).toBe('done');
    expect(server.requests.map(isSummary)).toEqual([false, true, false]);
    expect(turns()[1].messages.map((m) => m.role)).toEqual(expect.arrayContaining(['system', 'user', 'assistant', 'tool']));
    expect(all(turns()[1])).toContain('SUMMARY 1');
    expect(a.getHistory().find((m) => m.role === 'tool')!.content).toHaveLength(4000);
  });

  it('makes one when the provider refuses the request as too long', async () => {
    jest.spyOn(console, 'warn').mockImplementation(() => undefined);
    await serve((r) => (JSON.stringify(r.messages).length > 8000
      ? { status: 400, error: { message: 'too long', code: 'context_length_exceeded' } } : { text: 'ok' }));
    const a = agent({ context: 'summarize' });
    a.setHistory(past(10));
    expect(await a.chat('go')).toBe('ok');
    expect(server.requests.map(isSummary)).toEqual([false, true, false]);
    for (let i = 0; i < 6; i++) expect(await a.chat('next')).toBe('ok');
    // Later turns stay under the size that was accepted, which may take one more.
    expect(turns()).toHaveLength(2 + 6);
    expect(summaries().length).toBeLessThanOrEqual(2);
    expect(all(turns()[7])).toContain(`SUMMARY ${summaries().length}`);
  });

  it.each([['an error', { status: 400, error: { message: 'no' } }], ['no text', { text: '' }]])(
    'leaves the old turns out, with a warning, after %s', async (_, reply) => {
      const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
      jest.spyOn(console, 'error').mockImplementation(() => undefined);
      await serve(() => ({ text: 'ok' }), () => reply);
      const a = agent();
      a.setHistory(past(10));
      expect(await a.chat('go')).toBe('ok');
      expect(warn.mock.calls.flat().join(' ')).toContain('could not be summarized');
      const [turn] = turns();
      expect(all(turn)).not.toContain('Summary of the earlier');
      expect(all(turn)).not.toContain('past-0.');
      expect(all(turn)).toContain('past-9.');
      await a.chat('next');
      expect(summaries()).toHaveLength(1);
    });

  it('is kept when the turn that made it fails', async () => {
    jest.spyOn(console, 'error').mockImplementation(() => undefined);
    let down = true;
    await serve(() => (down ? { status: 400, error: { message: 'no' } } : { text: 'ok' }));
    const a = agent();
    a.setHistory(past(10));
    await expect(a.chat('go')).rejects.toThrow();
    down = false;
    expect(await a.chat('go')).toBe('ok');
    expect(summaries()).toHaveLength(1);
    expect(all(turns()[1])).toContain('SUMMARY 1');
  });

  it('is part of the budget', async () => {
    await serve(() => ({ text: 'ok' }), () => ({ text: 'SUMMARY', usage: { prompt: 10_000_000, completion: 10 } }));
    const a = agent({ maxBudget: 1 });
    a.setHistory(past(10));
    const error: any = await a.chat('go').catch((e) => e);
    expect(error.name).toBe('BudgetExceededError');
    expect(error.partialText).toBeUndefined();
    expect(turns()).toHaveLength(0);

    const b = agent({ maxBudget: 0.000001 });
    b.setHistory(past(10));
    await expect(b.chat('go')).rejects.toMatchObject({ name: 'BudgetExceededError' });
    expect(server.requests).toHaveLength(1);
  });

  it('ends with the time limit and the abort signal of the turn', async () => {
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
    await serve(() => ({ text: 'ok' }), () => ({ hang: true }));
    const a = agent({ maxExecutionTime: 0.3 });
    a.setHistory(past(10));
    await expect(a.chat('go')).rejects.toThrow();
    expect(a.lastStopReason).toBe('timeout');

    const b = viaAiSdk();
    b.setHistory(past(10));
    const stop = new AbortController();
    const run = b.chat('go', undefined, stop.signal);
    run.catch(() => undefined);
    await server.waitForRequests(2);
    stop.abort();
    await expect(run).rejects.toMatchObject({ code: 'CANCELLED' });
    await server.waitForAborts(2);
    expect(turns()).toHaveLength(0);
    expect(warn).not.toHaveBeenCalled();
  });

  it('leaves the saved chat complete, and starts from it again', async () => {
    await serve();
    const rows: any[] = [];
    const db = { getMessages: async () => [...rows], saveMessage: async (row: any) => { rows.push(row); } };
    const a = agent({ sessionId: 's', db });
    for (let i = 0; i < 8; i++) await a.chat(long(i));
    expect(summaries().length).toBeGreaterThan(0);
    expect(rows).toHaveLength(16);
    expect(JSON.stringify(rows)).not.toContain('SUMMARY');

    server.requests.length = 0;
    await agent({ sessionId: 's', db }).chat('go on');
    expect(server.requests.map(isSummary)).toEqual([true, false]);
    expect(all(server.requests[0])).toContain('question-0.');
  });

  it('is made once in a branch of a workflow too, and stays there', async () => {
    await serve(() => ({ text: 'ok' }));
    const a = agent();
    a.setHistory(past(10));
    const context = () => forkContext({ workflowId: 'w', stepResults: new Map(), metadata: {}, get: () => undefined, set: () => undefined } as any);
    const branch = context();
    for (let i = 0; i < 4; i++) await chatInScope(a, `turn ${i}`, branch);
    expect(summaries()).toHaveLength(1);
    await chatInScope(a, 'other', context());
    expect(summaries()).toHaveLength(2);
    expect(all(summaries()[1])).not.toContain('SUMMARY 1');
  });

  it('fits a very long conversation into one request, and cuts a summary that is much too long', async () => {
    await serve(() => ({ text: 'ok' }), () => ({ text: `BEGIN${'s'.repeat(50_000)}` }));
    const a = agent();
    a.setHistory(past(200, 3000));
    await a.chat('go');
    expect(server.requests.map(isSummary)).toEqual([true, false]);
    server.requests.forEach((r) => expect(all(r).length).toBeLessThan(2000 * 4 * 1.1));
    expect(all(server.requests[1])).toContain('BEGIN');
  });

  it('works without a system message, and with overlapping turns', async () => {
    await serve(() => ({ text: 'y'.repeat(500) }));
    const a = agent({ templates: { useSystemPrompt: false } });
    a.setHistory(past(10));
    for (let i = 0; i < 4; i++) await Promise.all([1, 2, 3].map((j) => a.chat(`${i}.${j}`)));
    for (const { messages } of turns()) {
      expect(messages.map((m) => m.role).slice(0, 2)).toEqual(['system', 'user']);
      expect(messages[0].content).toContain('SUMMARY');
    }
    expect(a.getHistory()).toHaveLength(34);
  });
});

describe("AgentTeam with context: 'summarize'", () => {
  const team = (tasks: number, context: any) => new AgentTeam({
    agents: [agent({ name: 'Ann', context: undefined })], tasks: Array.from({ length: tasks }, (_, i) => `task-${i}`), context, verbose: false,
  });
  const answers: ModelScript = ({ messages }) => ({ text: `answer-${/task-(\d+)/.exec(messages[1].content)?.[1]} ${'y'.repeat(2000)}` });

  it('hands on a summary of the answers in place of those that do not fit', async () => {
    await serve(answers);
    await team(6, { strategy: 'summarize', maxTokens: 3000 }).start();
    expect(summaries().length).toBeGreaterThan(0);
    expect(all(summaries()[0])).toContain('answer-0');
    const last = all(turns()[5]);
    expect(last).toContain('SUMMARY');
    expect(last).toContain('answer-4');
    expect(last).not.toContain('answer-0');
  });

  it('hands on a summary of one answer that is too long alone, made from all of it', async () => {
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
    const long = `BEGIN ${'word '.repeat(5000)} END`;
    await serve(({ messages }) => ({ text: /task-0/.test(messages[1].content) ? long : 'short' }));
    await team(3, { strategy: 'summarize', maxTokens: 3000 }).start();
    expect(summaries()).toHaveLength(1);
    expect(all(summaries()[0])).toContain('BEGIN');
    expect(all(summaries()[0])).toContain('END');
    for (const turn of turns().slice(1)) expect(all(turn)).toContain('SUMMARY');
    expect(warn).not.toHaveBeenCalled();
    warn.mockRestore();
  });

  it.each([{ strategy: 'summarize', maxTokens: 500 }, { maxTokens: 500 }])('has room for short answers in a small limit: %j', async (context) => {
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
    await serve(() => ({ text: 'a short answer' }));
    await team(2, context).start();
    expect(all(turns()[1])).toContain('a short answer');
    expect(warn).not.toHaveBeenCalled();
    warn.mockRestore();
  });

  it.each(['summarize', 'sliding_window', 'truncate'])('knows the preset %s, and asks for no summary while all fits', async (context) => {
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
    await serve(() => ({ text: 'ok' }));
    const t = team(3, context);
    await t.start();
    expect(t.getContextManager()).toBeDefined();
    expect(summaries()).toHaveLength(0);
    expect(warn).not.toHaveBeenCalled();
  });
});

describe('AgentTeam with context: true', () => {
  const long = 'word '.repeat(9000);
  const team = (llm: string, context: any, tasks = ['Task 1', 'Task 2', 'Task 3']) => new AgentTeam({
    agents: ['a', 'b'].map((name) => agent({ name, llm, context: undefined })), tasks, context, verbose: false,
  });

  it('holds what the model can read, and says which answers it has no room for', async () => {
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
    try {
      const script: ModelScript = (_request, index) => ({ text: index === 0 ? long : 'short' });
      await serve(script);
      const wide = team('gpt-4o-mini', true);
      await wide.start();
      expect(String(server.requests[2].messages.at(-1)!.content)).toContain(long.trim());
      expect(wide.getContextManager()!.getBudget().maxTokens).toBe(128000);
      expect(warn.mock.calls.flat().join(' ')).not.toContain('shared context');

      await server.close();
      await serve(script);
      await team('gpt-4o-mini', { maxTokens: 8000 }).start();
      expect(String(server.requests[1].messages.at(-1)!.content)).not.toContain('word');
      expect(warn.mock.calls.flat().join(' ')).toMatch(/shared context holds 7000 tokens and is full, so later tasks do not get the answer of '/);

      // The limit the warning names is enough.
      const said = warn.mock.calls.flat().join(' ');
      expect(said).toContain("or use context: 'summarize'");
      const enough = Number(/\(now 8000\) to (\d+) or more/.exec(said)![1]);
      warn.mockClear();
      await server.close();
      await serve(script);
      await team('gpt-4o-mini', { maxTokens: enough }, ['Task 1', 'Task 2']).start();
      expect(warn.mock.calls.flat().join(' ')).not.toContain('shared context');
      warn.mockClear();
      await server.close();
      await serve(script, () => ({ status: 400 }) as any);
      await team('gpt-4o-mini', { maxTokens: 8000, strategy: 'summarize' }).start();
      expect(warn.mock.calls.flat().join(' ')).toMatch(/to \d+ or more$/m);
      expect(warn.mock.calls.flat().join(' ')).not.toContain("use context: 'summarize'");

      // The last answer pushes an earlier one out, but no task is left that would read it.
      warn.mockClear();
      await server.close();
      await serve((_request, index) => ({ text: index < 2 ? 'word '.repeat(3000) : 'short' }));
      const narrow = team('gpt-4o-mini', { maxTokens: 6000 }, ['Task 1', 'Task 2']);
      await narrow.start();
      expect(narrow.getContextManager()!.getByRole('assistant')).toHaveLength(1);
      expect(warn.mock.calls.flat().join(' ')).not.toContain('shared context');
    } finally {
      warn.mockRestore();
    }
  });
});
