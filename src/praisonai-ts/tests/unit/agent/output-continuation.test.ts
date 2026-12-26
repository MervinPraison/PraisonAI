/** An answer that the output token limit cut off is asked for further, over a real local server. */
import { startModelServer, type ModelScript, type ModelServer, type RecordedRequest } from '../../helpers/http-model-server';
import { Agent, type SimpleAgentConfig } from '../../../src/agent/simple';

let server: ModelServer;
beforeEach(async () => {
  server = await startModelServer();
  (['log', 'warn', 'error'] as const).forEach((level) => jest.spyOn(console, level).mockImplementation(() => undefined));
});
afterEach(async () => {
  jest.restoreAllMocks();
  await server.close();
});

type Vendor = 'openai' | 'responses' | 'anthropic' | 'gemini';
const MODELS: Record<Vendor, () => Partial<SimpleAgentConfig>> = {
  openai: () => ({ llm: 'gpt-4o-mini', baseURL: server.url }),
  responses: () => ({ llm: { model: 'gpt-6-luna', api: 'responses' }, baseURL: server.url }),
  anthropic: () => ({ llm: 'anthropic/claude-sonnet-4-5', baseURL: server.url }),
  gemini: () => ({ llm: 'google/gemini-3-pro', baseURL: server.geminiUrl }),
};
const VENDORS = Object.keys(MODELS) as Vendor[];
const EACH = VENDORS.flatMap((vendor) => [true, false].flatMap((stream) => [true, false].map((tools) => [vendor, stream, tools] as const)));

const look = () => 'sun';
function agentWith(script: ModelScript, config: Partial<SimpleAgentConfig> = {}, vendor: Vendor = 'openai'): Agent {
  server.setScript(script);
  return new Agent({ instructions: 'x', apiKey: 'test', verbose: false, ...MODELS[vendor](), ...config });
}

/** The conversation of a request as `role: text`, in the words of OpenAI. */
const said = ({ messages }: RecordedRequest): string[] => messages
  .map((m): [string, any] => [m.role === 'model' ? 'assistant' : m.role, m.content ?? m.parts])
  .filter(([role]) => role === 'user' || role === 'assistant')
  .map(([role, content]) => `${role}: ${typeof content === 'string' ? content : content.map((part: any) => part.text ?? '').join('')}`);
const GO_ON = expect.stringMatching(/^user: .*Continue exactly where you left off/);

describe.each(EACH)('%s, stream %s, tools %s', (vendor, stream, tools) => {
  const more = { stream, ...(tools && { tools: [look] }) };

  it('puts the parts together, and remembers one answer', async () => {
    // Each part ends with white space, which Claude refuses at the end of a conversation.
    const agent = agentWith([{ text: 'one ', finish: 'length' }, { text: 'two\n', finish: 'length' }, { text: 'three' }, { text: 'bye' }], more, vendor);
    expect(await agent.chat('hi')).toBe('one two\nthree');
    expect(agent.lastStopReason).toBe('completed');
    expect(said(server.requests[1])).toEqual(['user: hi', 'assistant: one ', GO_ON]);
    expect(said(server.requests[2])).toEqual(['user: hi', 'assistant: one ', GO_ON, 'assistant: two\n', GO_ON]);
    expect(server.requests[1].toolNames).toEqual(tools ? ['look'] : []);

    await agent.chat('again');
    expect(server.requests).toHaveLength(4);
    expect(said(server.requests[3])).toEqual(['user: hi', 'assistant: one two\nthree', 'user: again']);
  });

  it('stops after three more requests, and says that the answer is cut', async () => {
    const agent = agentWith((_, index) => ({ text: `part${index + 1} `, finish: 'length' }), more, vendor);
    expect(await agent.chat('hi')).toBe('part1 part2 part3 part4 ');
    expect(agent.lastStopReason).toBe('length_truncated');
    expect(server.requests).toHaveLength(4);
  });
});

describe('outputContinuation', () => {
  it.each([[false, 1], [0, 1], [-1, 1], [1, 2], [2, 3], [true, 4], [undefined, 4]])('%s: %s requests at most', async (outputContinuation, requests) => {
    const agent = agentWith(() => ({ text: 'a ', finish: 'length' }), { outputContinuation });
    expect(await agent.chat('hi')).toBe('a '.repeat(requests));
    expect(agent.lastStopReason).toBe('length_truncated');
    expect(server.requests).toHaveLength(requests);
  });
});

it('goes to the built-in runtime too', async () => {
  const agent = agentWith(() => ({ text: 'a ', finish: 'length' }), { runtime: true, outputContinuation: false });
  await agent.chat('hi');
  expect(server.requests).toHaveLength(1);
});

it('streams each part as it arrives', async () => {
  const agent = agentWith([{ chunks: ['one ', 'two '], finish: 'length' }, { chunks: ['three ', 'four'] }]);
  const parts: string[] = [];
  for await (const event of agent.streamEvents('hi')) {
    if (event.type === 'text') parts.push(event.delta);
    else if (event.type === 'finish') expect(event.text).toBe('one two three four');
  }
  expect(parts).toEqual(['one ', 'two ', 'three ', 'four']);
});

it('lets the rest of the answer call a tool, with the whole text before the call', async () => {
  for (const vendor of VENDORS) {
    const agent = agentWith((_, index) => [
      { text: 'Let me ', finish: 'length' }, { text: 'look.', tools: [{ name: 'look' }] }, { text: 'It is ', finish: 'length' }, { text: 'sunny.' },
    ][index % 4], { tools: [look], stream: false }, vendor);
    expect(await agent.chat('hi')).toBe('It is sunny.');
    const sent = server.requests[server.requests.length - 2];
    expect(said(sent).slice(0, 2)).toEqual(['user: hi', 'assistant: Let me look.']);
    expect(sent.rawBody).not.toContain('Continue exactly');
  }
});

it('continues the last answer of a run that used up its steps', async () => {
  const agent = agentWith([{ tools: [{ name: 'look' }] }, { text: 'so ', finish: 'length' }, { text: 'far' }], { tools: [look], maxIterations: 1 });
  expect(await agent.chat('hi')).toBe('so far');
  expect(agent.lastStopReason).toBe('max_steps');
  expect(server.requests[2].body.tool_choice).toBe('none');
});

it('leaves a structured answer, a call that was cut and white space alone', async () => {
  const outputSchema = { type: 'object', properties: { a: { type: 'number' } } };
  await agentWith([{ text: '{"a":', finish: 'length' }], { outputSchema }).chat('hi').catch(() => undefined);
  expect(server.requests).toHaveLength(1);

  await agentWith([{ text: 'I ', tools: [{ name: 'look' }], finish: 'length' }, { text: 'sunny' }], { tools: [look] }).chat('hi');
  expect(server.requests).toHaveLength(3);
  expect(server.requests[2].toolMessages).toHaveLength(1);

  await agentWith([{ text: ' \n', finish: 'length' }], { stream: false }).chat('hi');
  expect(server.requests).toHaveLength(4);
});

describe('when the rest cannot be had', () => {
  it.each([true, false])('gives what there is (stream: %s)', async (stream) => {
    const agent = agentWith([{ text: 'half ', finish: 'length' }, { status: 400 }], { stream });
    expect(await agent.chat('hi')).toBe('half ');
    expect(agent.lastStopReason).toBe('length_truncated');
  });

  it('keeps the text that the caller has seen', async () => {
    const agent = agentWith([{ text: 'one ', finish: 'length' }, { chunks: ['two ', 'three '], cutAfter: 1 }]);
    let text = '';
    for await (const token of agent.stream('hi')) text += token;
    expect(text).toBe('one two ');
    expect(agent.lastStopReason).toBe('length_truncated');
    expect(agent.getHistory().at(-1)).toMatchObject({ role: 'assistant', content: 'one two ' });
  });

  it('gives what there is when the model has nothing to add', async () => {
    const agent = agentWith([{ text: 'half', finish: 'length' }, { text: '', finish: 'length' }, { text: 'all', finish: 'length' }, { text: '' }]);
    expect(await agent.chat('hi')).toBe('half');
    expect(agent.lastStopReason).toBe('length_truncated');
    expect(await agent.chat('hi')).toBe('all');
    expect(agent.lastStopReason).toBe('completed');
  });

  it('asks again as `retry` says, only for the rest', async () => {
    const retry = { maxRetries: 1, baseDelay: 0.001, maxDelay: 0.002 };
    const agent = agentWith([{ text: 'one ', finish: 'length' }, { status: 503 }, { text: 'two' }], { retry });
    expect(await agent.chat('hi')).toBe('one two');
    expect(agent.lastStopReason).toBe('completed');
    expect(server.requests).toHaveLength(3);
  });

  it.each([true, false])('asks again for a part that broke off, unless the caller has seen it (seen: %s)', async (seen) => {
    const retry = { maxRetries: 1, baseDelay: 0.001, shouldRetry: () => true };
    const agent = agentWith([{ text: 'one ', finish: 'length' }, { chunks: ['two ', 'three'], cutAfter: 1 }, { text: 'two three' }], { retry });
    let text = '';
    if (seen) for await (const token of agent.stream('hi')) text += token;
    else text = await agent.chat('hi');
    expect(text).toBe(seen ? 'one two ' : 'one two three');
    expect(server.requests).toHaveLength(seen ? 2 : 3);
  });

  it('does not cache what there is, but caches the whole answer', async () => {
    const agent = agentWith([{ text: 'one ', finish: 'length' }, { status: 400 }, { text: 'one ', finish: 'length' }, { text: 'two' }], { cache: true });
    expect(await agent.chat('hi')).toBe('one ');
    expect(await agent.chat('hi')).toBe('one two');
    expect(await agent.chat('hi')).toBe('one two');
    expect(agent.lastStopReason).toBe('completed');
    expect(server.requests).toHaveLength(4);
  });

  it('caches the whole answer that came after a rejected one', async () => {
    const guardrails = (text: string) => text === 'all';
    const agent = agentWith([{ text: 'one ', finish: 'length' }, { status: 400 }, { text: 'all' }], { cache: true, guardrails });
    expect(await agent.chat('hi')).toBe('all');
    expect(await agent.chat('hi')).toBe('all');
    expect(server.requests).toHaveLength(3);
  });

  it('gives what there is when the budget has no room for the rest', async () => {
    const usage = { prompt: 1000, completion: 1000 };
    const agent = agentWith([{ text: 'one ', finish: 'length', usage }, { text: 'two', usage }], { llm: { model: 'gpt-4o', maxTokens: 1000 }, maxBudget: 0.02 });
    expect(await agent.chat('hi')).toBe('one ');
    expect(agent.lastStopReason).toBe('length_truncated');
    expect(server.requests).toHaveLength(1);
  });

  it('throws with the whole text so far when the run is cancelled', async () => {
    const controller = new AbortController();
    const agent = agentWith([{ text: 'one ', finish: 'length' }, { hang: true }]);
    const run = agent.chat('hi', undefined, controller.signal);
    run.catch(() => undefined);
    await server.waitForRequests(2);
    controller.abort();
    await expect(run).rejects.toMatchObject({ code: 'CANCELLED', partialText: 'one ' });
    expect(agent.lastStopReason).toBe('cancelled');
    expect(JSON.stringify(agent.getHistory())).not.toContain('one');
  });

  it('throws with the whole text so far when the budget is spent', async () => {
    const usage = { prompt: 1000, completion: 1000 };
    const agent = agentWith([{ text: 'one ', finish: 'length', usage }, { text: 'two', usage }, { text: 'three' }],
      { llm: { model: 'gpt-4o', maxTokens: 10 }, maxBudget: 0.02 });
    await expect(agent.chat('hi')).rejects.toMatchObject({ name: 'BudgetExceededError', partialText: 'one two' });
    await expect(agent.chat('hi')).rejects.toMatchObject({ name: 'BudgetExceededError' });
    expect(server.requests).toHaveLength(2);
  });
});

it('makes each request a step of the outcome', async () => {
  const agent = agentWith([{ text: 'one ', finish: 'length' }, { text: 'two' }]);
  const { text, steps, messages, reason } = await agent.run('hi', { returnOutcome: true });
  expect({ text, reason }).toEqual({ text: 'one two', reason: 'completed' });
  expect(steps.map((step) => [step.text, step.finishReason])).toEqual([['one ', 'length'], ['two', 'stop']]);
  expect(messages).toEqual([{ role: 'user', content: 'hi' }, { role: 'assistant', content: 'one two' }]);
});
