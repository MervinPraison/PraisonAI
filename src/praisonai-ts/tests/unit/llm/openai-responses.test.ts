/**
 * Models that OpenAI gives tools only through its Responses API. Requests to
 * api.openai.com go to a local server that speaks the format as documented.
 */
import { startModelServer, type ModelServer, type ScriptedReply } from '../../helpers/http-model-server';
import { Agent } from '../../../src/agent/simple';
import { BaseLLM } from '../../../src/llm';
import { OpenAIService } from '../../../src/llm/openai';
import { OpenAIProvider } from '../../../src/llm/providers';
import { quickBackOff } from '../../helpers/quick-back-off';

const RESPONSES_ONLY = ['gpt-6-astra', 'gpt-6.1-sol', 'gpt-6.1-terra', 'gpt-6.2-sol', 'gpt-6.2-astra', 'gpt-6.3-astra'];
const OPENAI = 'https://api.openai.com/v1';

let server: ModelServer;
const viaServer: typeof fetch = (input, init) => fetch(String(input).replace('https://api.openai.com', server.origin), init);
beforeEach(async () => { server = await startModelServer(); });
beforeEach(() => { jest.spyOn(console, 'error').mockImplementation(() => {}); });
afterEach(async () => {
  jest.restoreAllMocks();
  await server.close();
});

const weather = {
  name: 'weather',
  description: 'The weather in a city',
  parameters: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] },
  execute: ({ city }: { city: string }) => `sunny in ${city}`,
};
const agent = (settings: object = {}) => new Agent({
  name: 'a', instructions: 'Be brief.', llm: 'gpt-6-astra', apiKey: 'k', baseURL: OPENAI, fetch: viaServer, tools: [weather], output: 'silent', ...settings,
} as any);
const askWeather = (city: string, id: string): ScriptedReply => ({ tools: [{ name: 'weather', args: { city }, id }] });
const paths = () => server.requests.map((request) => request.path);

describe.each([['streamed', true], ['whole', false]])('an agent with tools, %s', (_name, stream) => {
  it.each(RESPONSES_ONLY)('%s calls them in several rounds, and thinks on where it was', async (llm) => {
    server.setScript([
      { text: 'Let me look.', tools: [{ name: 'weather', args: { city: 'Paris' }, id: 'c1' }, { name: 'weather', args: { city: 'Rome' }, id: 'c2' }] },
      askWeather('Oslo', 'c3'),
      { text: 'Sunny everywhere.' },
    ]);
    expect(await agent({ llm, stream }).chat('Weather?')).toBe('Sunny everywhere.');

    expect(paths()).toEqual(Array(3).fill('/v1/responses'));
    const [first, , last] = server.requests.map((request) => request.body);
    expect(first).toMatchObject({
      model: llm, store: false,
      input: [{ role: 'system', content: expect.stringContaining('Be brief.') }, { role: 'user', content: 'Weather?' }],
      tools: [{ type: 'function', name: 'weather', strict: false, parameters: weather.parameters }],
    });
    expect(last.input.slice(2)).toEqual([
      { id: 'rs_0', type: 'reasoning', summary: [], encrypted_content: 'thought-0' },
      expect.objectContaining({ type: 'message', content: [expect.objectContaining({ type: 'output_text', text: 'Let me look.' })] }),
      expect.objectContaining({ type: 'function_call', call_id: 'c1', arguments: '{"city":"Paris"}' }),
      expect.objectContaining({ type: 'function_call', call_id: 'c2', arguments: '{"city":"Rome"}' }),
      { type: 'function_call_output', call_id: 'c1', output: 'sunny in Paris' },
      { type: 'function_call_output', call_id: 'c2', output: 'sunny in Rome' },
      expect.objectContaining({ type: 'reasoning', encrypted_content: 'thought-1' }),
      expect.objectContaining({ type: 'function_call', call_id: 'c3' }),
      { type: 'function_call_output', call_id: 'c3', output: 'sunny in Oslo' },
    ]);
    // Only fields that the API has.
    const known = ['model', 'store', 'input', 'tools', 'tool_choice', 'stream'];
    for (const { body } of server.requests) expect(Object.keys(body).filter((key) => !known.includes(key))).toEqual([]);
  });

  it('takes the settings of the agent, and counts what it used', async () => {
    server.setScript([askWeather('Paris', 'c1'), { text: 'Blue.' }, { text: '{"sky":"blue"}' }]);
    const a = agent({
      stream, reasoningEffort: 'high', llm: { model: 'gpt-6.2-sol', maxTokens: 500 }, toolConfig: { parallel: false },
      outputSchema: { type: 'object', properties: { sky: { type: 'string' } }, required: ['sky'], additionalProperties: false },
    });
    expect(JSON.parse(await a.chat('Sky?'))).toEqual({ sky: 'blue' });
    const bodies = server.requests.map((request) => request.body);
    for (const body of bodies) {
      expect(body).toMatchObject({ reasoning: { effort: 'high' }, max_output_tokens: 500 });
      expect(body).not.toHaveProperty('reasoning_effort');
      expect(body).not.toHaveProperty('max_completion_tokens');
    }
    expect(bodies.map((body) => body.parallel_tool_calls)).toEqual([false, false, undefined]);
    // The last request shapes the answer. It has no tools, but the thoughts between them.
    expect(paths()).toEqual(Array(3).fill('/v1/responses'));
    expect(bodies[2].text).toMatchObject({ format: { type: 'json_schema', name: 'response', schema: { required: ['sky'] } } });
    expect(bodies[2].input).toContainEqual(expect.objectContaining({ encrypted_content: 'thought-0' }));
    expect(a.lastStopReason).toBe('completed');
    expect(a.costSummary).toMatchObject({ tokensIn: 300, tokensOut: 60 });
  });

  it('tries again after an overload, also one reported inside the answer', async () => {
    quickBackOff();
    server.setScript([
      { status: 503, headers: { 'retry-after-ms': '1' } },
      { failed: { code: 'server_error', message: 'overloaded' } },
      { text: 'Hello.' },
    ]);
    expect(await agent({ stream }).chat('Hi')).toBe('Hello.');
    server.setScript([{ failed: { code: 'invalid_prompt', message: 'Not this one.' } }]);
    await expect(agent({ stream }).chat('Hi')).rejects.toMatchObject({ status: 400, message: expect.stringContaining('Not this one.') });
    expect(server.requests).toHaveLength(4);
  });

  it('can be cancelled', async () => {
    server.setScript([{ hang: true }]);
    const stop = new AbortController();
    const answer = agent({ stream }).chat('Hi', undefined, stop.signal);
    await server.waitForRequests(1);
    stop.abort();
    await expect(answer).rejects.toMatchObject({ code: 'CANCELLED' });
    await server.waitForAborts(1);
  });
});

describe('a streamed answer', () => {
  const service = () => new OpenAIService('gpt-6-astra', { apiKey: 'k', baseURL: OPENAI, fetch: viaServer });
  const tools: any = [{ type: 'function', function: { name: 'weather', description: 'w', parameters: weather.parameters } }];
  const messages = [{ role: 'user' as const, content: 'hi' }];

  it('comes word by word, with why it ended and what it used', async () => {
    server.setScript([{ chunks: ['One ', 'two'], finish: 'length' }]);
    const words: string[] = [];
    const answer = await service().streamChatWithTools(messages, 0.7, tools, (word) => words.push(word));
    expect(words).toEqual(['One ', 'two']);
    expect(answer).toMatchObject({
      content: 'One two', finishReason: 'length',
      usage: { prompt_tokens: 100, completion_tokens: 20, total_tokens: 120, completion_tokens_details: { reasoning_tokens: 7 } },
    });
  });

  it('that is cut off says so, and keeps what came', async () => {
    server.setScript([{ chunks: ['One ', 'two'], cutAfter: 1, cutWith: 'end' }]);
    await expect(service().streamChatWithTools(messages, 0.7, tools)).rejects.toMatchObject({ code: 'INCOMPLETE', partialText: 'One ' });
    expect(server.requests).toHaveLength(1);
  });

  it('keeps two messages of one answer apart', async () => {
    const say = (index: number, delta: string) => `data: ${JSON.stringify({ type: 'response.output_text.delta', output_index: index, delta })}\n\n`;
    const done = `data: ${JSON.stringify({ type: 'response.completed', response: { status: 'completed', output: [], usage: null } })}\n\n`;
    const answer = await new OpenAIService('gpt-6-astra', {
      apiKey: 'k', baseURL: OPENAI, fetch: async () => new Response(say(0, 'I will ') + say(0, 'look.') + say(1, 'Done.') + done),
    }).streamChatWithTools(messages, 0.7, tools);
    expect(answer.content).toBe('I will look.\n\nDone.');
  });
});

it('sends pictures, a forced tool, and a history that another model began', async () => {
  server.setScript([{ text: 'ok' }]);
  const provider = new OpenAIProvider('gpt-6.3-astra', { apiKey: 'k', baseUrl: OPENAI, fetch: viaServer });
  const image = { type: 'image_url', image_url: { url: 'data:image/png;base64,AA==' } };
  await provider.generateText({
    messages: [
      { role: 'user', content: [{ type: 'text', text: 'What is it?' }, image] as any },
      { role: 'assistant', content: null, tool_calls: [{ id: 'old', type: 'function', function: { name: 'weather', arguments: '{}' } }] },
      { role: 'tool', tool_call_id: 'old', content: 'rain' },
    ],
    tools: [weather], toolChoice: { type: 'function', function: { name: 'weather' } },
  });
  expect(server.requests[0].body).toMatchObject({
    input: [
      { role: 'user', content: [{ type: 'input_text', text: 'What is it?' }, { type: 'input_image', image_url: 'data:image/png;base64,AA==', detail: 'auto' }] },
      { type: 'function_call', call_id: 'old', name: 'weather', arguments: '{}' },
      { type: 'function_call_output', call_id: 'old', output: 'rain' },
    ],
    tool_choice: { type: 'function', name: 'weather' },
  });
});

describe('which API is asked', () => {
  it('stays with chat completions without tools, for other models and for other servers', async () => {
    server.setScript(() => ({ text: 'ok' }));
    await agent({ tools: undefined }).chat('Hi');
    await agent({ llm: 'gpt-6-luna' }).chat('Hi');
    await agent({ baseURL: server.url, fetch: undefined }).chat('Hi');
    await agent({ llm: { model: 'gpt-6-astra', api: 'chat' } }).chat('Hi');
    expect(paths()).toEqual(Array(4).fill('/v1/chat/completions'));
  });

  it('is the Responses API when asked for, where GPT-6 Luna can reason with tools', async () => {
    server.setScript(() => ({ text: 'ok' }));
    const llm = { model: 'gpt-6-luna', api: 'responses' as const };
    await agent({ llm, baseURL: server.url, fetch: undefined, reasoningEffort: 'high' }).chat('Hi');
    await agent({ llm, baseURL: server.url, fetch: undefined, tools: undefined }).chat('Hi');
    await new OpenAIProvider('gpt-6-luna', { apiKey: 'k', baseUrl: server.url, api: 'responses' }).generateText({ messages: [{ role: 'user', content: 'Hi' }], tools: [weather] });
    expect(paths()).toEqual(Array(3).fill('/v1/responses'));
    expect(server.requests.map((request) => request.body.reasoning)).toEqual([{ effort: 'high' }, undefined, undefined]);
  });

  it('works for BaseLLM too, also on a client of the `openai` package', async () => {
    const llm = new BaseLLM({ model: 'gpt-6.1-sol', apiKey: 'k', baseURL: server.url, api: 'responses', maxTokens: 50 });
    for (let i = 0; i < 2; i++) {
      server.setScript([askWeather('Paris', 'c1'), { text: 'Sunny.' }]);
      const result = await llm.generate('Weather?', { tools: [weather] });
      expect(result).toMatchObject({ text: 'Sunny.', usage: { promptTokens: 200, completionTokens: 40 } });
      await llm.getClient();
    }
    expect(paths()).toEqual(Array(4).fill('/v1/responses'));
    expect(server.requests[3].body).toMatchObject({ max_output_tokens: 50 });
    expect(server.requests[3].messages.map((item) => item.type ?? item.role)).toEqual(['user', 'reasoning', 'function_call', 'function_call_output']);
  });
});
