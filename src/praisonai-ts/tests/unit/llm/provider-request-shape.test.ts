/** Requests to Claude and Gemini follow the rules their current models enforce. */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { AnthropicProvider } from '../../../src/llm/providers/anthropic';
import { GoogleProvider } from '../../../src/llm/providers/google';

const hi = [{ role: 'user' as const, content: 'hi' }];
const call = (id: string, name: string) => ({ id, type: 'function' as const, function: { name, arguments: '{}' } });
const parallelTurn = (ids: [string, string]) => [
  ...hi,
  { role: 'assistant' as const, content: null, tool_calls: [call(ids[0], 'sun'), call(ids[1], 'rain')] },
  { role: 'tool' as const, tool_call_id: ids[0], name: 'sun', content: 'yes' },
  { role: 'tool' as const, tool_call_id: ids[1], name: 'rain', content: 'no' },
];

describe('provider request shape', () => {
  let server: ModelServer;
  beforeEach(async () => { server = await startModelServer(() => ({ text: 'ok' })); });
  afterEach(() => server.close());

  const claude = (model = 'claude-haiku-4-5') => new AnthropicProvider(model, { apiKey: 'dummy', baseUrl: server.origin });
  const gemini = () => new GoogleProvider('gemini-3.8-flash', { apiKey: 'dummy', baseUrl: server.geminiUrl });
  const sent = () => server.requests[0].body;
  const drain = async (stream: Promise<AsyncIterable<unknown>>) => { for await (const _ of await stream) { /* drain */ } };

  it('sends no default temperature to Claude next to a top_p', async () => {
    await claude().generateText({ messages: hi, topP: 0.9 });
    expect(sent().top_p).toBe(0.9);
    expect(sent()).not.toHaveProperty('temperature');
  });

  it('answers parallel Claude tool calls in one user message', async () => {
    await claude().generateText({ messages: parallelTurn(['a', 'b']) });
    expect(sent().messages).toHaveLength(3);
    expect(sent().messages[2]).toEqual({
      role: 'user',
      content: [
        { type: 'tool_result', tool_use_id: 'a', content: 'yes' },
        { type: 'tool_result', tool_use_id: 'b', content: 'no' },
      ],
    });
  });

  it.each(['generateText', 'generateObject'] as const)('declares the tools of an earlier round to Claude when the turn has none (%s)', async (method) => {
    server.setScript(() => ({ text: '{}' }));
    await (claude()[method] as any)({ messages: parallelTurn(['a', 'b']), schema: {} });
    expect(sent().tools.map((t: any) => t.name)).toEqual(['sun', 'rain']);
    expect(sent().tool_choice).toEqual({ type: 'none' });
    await claude().generateText({ messages: hi });
    expect(server.requests[1].body).not.toHaveProperty('tools');
  });

  it('begins with a user message, as Claude and Gemini ask', async () => {
    const [, ...round] = parallelTurn(['a', 'b']);
    await claude().generateText({ messages: [{ role: 'assistant', content: 'Hello!' }, ...hi] });
    expect(sent().messages.map((m: any) => m.role)).toEqual(['user', 'assistant', 'user']);
    await gemini().generateText({ messages: round });
    expect(server.requests[1].body.contents.map((c: any) => c.role)).toEqual(['user', 'model', 'user']);
    expect(server.requests[1].body.contents[0].parts[0].text).toBeTruthy();
  });

  it('answers parallel Gemini function calls in one content, each with its id', async () => {
    await gemini().generateText({ messages: parallelTurn(['a', 'b']) });
    expect(sent().contents.slice(1)).toEqual([
      { role: 'model', parts: [{ functionCall: { id: 'a', name: 'sun', args: {} } }, { functionCall: { id: 'b', name: 'rain', args: {} } }] },
      { role: 'user', parts: [
        { functionResponse: { id: 'a', name: 'sun', response: { result: 'yes' } } },
        { functionResponse: { id: 'b', name: 'rain', response: { result: 'no' } } },
      ] },
    ]);
  });

  it.each([false, true])('keeps the id Gemini gave a function call (stream: %s)', async (stream) => {
    const reply = { candidates: [{ content: { parts: [{ functionCall: { id: 'fc-1', name: 'sun', args: {} } }] }, finishReason: 'STOP' }] };
    const fetchSpy = jest.spyOn(globalThis, 'fetch').mockImplementation(async () =>
      new Response(stream ? `data: ${JSON.stringify(reply)}\n\n` : JSON.stringify(reply)));
    try {
      let calls: any[] | undefined;
      if (stream) for await (const chunk of await gemini().streamText({ messages: hi })) calls = chunk.toolCalls ?? calls;
      else calls = (await gemini().generateText({ messages: hi })).toolCalls;
      expect(calls?.map((c) => c.id)).toEqual(['fc-1']);
    } finally {
      fetchSpy.mockRestore();
    }
  });

  it('sends no id for a Gemini call that came without one', async () => {
    server.setScript([{ tools: [{ name: 'sun', args: {} }] }, { text: 'ok' }]);
    const { toolCalls } = await gemini().generateText({ messages: hi });
    await gemini().generateText({ messages: [
      ...hi,
      { role: 'assistant', content: null, tool_calls: toolCalls },
      { role: 'tool', tool_call_id: toolCalls![0].id, name: 'sun', content: 'yes' },
    ] });
    const [, asked, answered] = server.requests[1].body.contents;
    expect(asked.parts[0].functionCall).toEqual({ name: 'sun', args: {} });
    expect(answered.parts[0].functionResponse).toEqual({ name: 'sun', response: { result: 'yes' } });
  });

  it('sends stop sequences and top_p when streaming too', async () => {
    await drain(claude().streamText({ messages: hi, stop: ['END'] }));
    expect(sent().stop_sequences).toEqual(['END']);
    await drain(gemini().streamText({ messages: hi, stop: ['END'], topP: 0.5 }));
    expect(server.requests[1].body.generationConfig).toMatchObject({ stopSequences: ['END'], topP: 0.5 });
  });
});
