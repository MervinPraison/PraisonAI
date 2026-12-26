/**
 * An AI SDK model object is called as it is, for text, tools, streams, objects and
 * pictures, and the `ai` package is never loaded.
 *
 * The provider packages installed here belong to AI SDK 6 and run for real over a
 * local server. Small models written to the specification stand in for AI SDK 4, 5 and 7.
 */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { createAnthropic } from '@ai-sdk/anthropic';
import { createGoogleGenerativeAI } from '@ai-sdk/google';
import { createOpenAI } from '@ai-sdk/openai';
import { z } from 'zod';
import { forkAgent } from '../../../src/agent/fork';
import { Agent } from '../../../src/agent/simple';
import { allowModelRequests } from '../../../src/model-harness/guard';

jest.mock('ai', () => { throw new Error('the ai package was loaded'); });

const PNG = 'iVBORw0KGgo=';
const LINK = 'https://example.com/a.webp';
beforeAll(() => { jest.spyOn(console, 'error').mockImplementation(() => undefined); });

const quiet = { instructions: 'You are a test agent.', verbose: false } as const;
const weather = ({ city }: { city: string }): string => `Sunny in ${city}`;
const ASK = [{ text: 'Let me check.', tools: [{ name: 'weather', args: { city: 'Paris' } }] }, { text: 'It is sunny.' }];

describe('AI SDK 6 packages over HTTP', () => {
  let server: ModelServer;
  beforeEach(async () => { server = await startModelServer(); });
  afterEach(() => server.close());

  const MODELS: Array<[string, string, () => any]> = [
    ['OpenAI', 'openai/gpt-4o', () => createOpenAI({ apiKey: 'dummy', baseURL: server.url }).chat('gpt-4o')],
    ['Claude', 'anthropic/claude-x', () => createAnthropic({ apiKey: 'dummy', baseURL: server.url })('claude-x')],
    ['Gemini', 'google/gemini-x', () => createGoogleGenerativeAI({ apiKey: 'dummy', baseURL: server.geminiUrl })('gemini-x')],
  ];

  describe.each(MODELS)('%s', (_vendor, name, model) => {
    it.each(['llm', 'model'])('answers as `%s`, with its own name and settings', async (option) => {
      server.setScript([{ text: 'Hello.' }]);
      const agent = new Agent({ ...quiet, [option]: model(), stream: false });
      expect(await agent.chat('hi')).toBe('Hello.');
      expect(agent.getModel()).toBe(name);
      expect(agent.getBackendSource()).toBe('custom');
      expect(server.requests).toHaveLength(1);
      expect(server.requests[0].rawBody).not.toContain('temperature');
      expect(server.requests[0].rawBody).toContain('You are a test agent.');
    });

    it.each([false, true])('runs a tool and sends back what it said (stream: %s)', async (stream) => {
      server.setScript(ASK);
      const agent = new Agent({ ...quiet, llm: model(), tools: [weather], stream });
      expect(await agent.chat('Weather in Paris?')).toBe('It is sunny.');
      expect(server.requests[0].toolNames).toEqual(['weather']);
      const followUp = JSON.stringify(server.requests[1].messages);
      expect(followUp).toContain('Let me check.');
      expect(followUp).toContain('Sunny in Paris');
      expect(followUp.indexOf('Let me check.')).toBeLessThan(followUp.indexOf('Sunny in Paris'));
    });

    it.each([false, true])('sends the ids of the agent with attribution (stream: %s)', async (stream) => {
      server.setScript(() => ({ text: 'Hello.' }));
      const ids = { name: 'Zoë', runId: 'r' };
      await new Agent({ ...quiet, ...ids, llm: model(), stream, attribution: true }).chat('hi');
      await new Agent({ ...quiet, ...ids, llm: model(), stream }).chat('hi');
      expect(server.requests.map(({ headers }) => [headers['x-agent-id'], headers['x-run-id']])).toEqual([['Zo%C3%AB', 'r'], [undefined, undefined]]);
    });

    it('sends the ids of a copy of the agent, not those of the original', async () => {
      server.setScript(() => ({ text: 'Hello.' }));
      const copy = forkAgent(new Agent({ ...quiet, llm: model(), runId: 'r', attribution: true }), 'other');
      await copy.chat('hi');
      const [{ headers }] = server.requests;
      expect([headers['x-run-id'], headers['x-session-id']]).toEqual([copy.runId, 'other']);
    });

    it('streams piece by piece', async () => {
      server.setScript([{ chunks: ['One ', 'two ', 'three.'] }]);
      const pieces: string[] = [];
      for await (const piece of new Agent({ ...quiet, llm: model() }).stream('count')) pieces.push(piece);
      expect(pieces).toEqual(['One ', 'two ', 'three.']);
    });

    it('gives an object for a zod schema', async () => {
      server.setScript(({ toolNames }) => toolNames.includes('json')
        ? { tools: [{ name: 'json', args: { city: 'Paris' } }] } : { text: '{"city":"Paris"}' });
      const agent = new Agent({ ...quiet, llm: model(), outputSchema: z.object({ city: z.string(), note: z.string().optional() }) as any });
      expect(JSON.parse(await agent.chat('where?'))).toEqual({ city: 'Paris' });
    });

    it('sends pictures', async () => {
      server.setScript([{ text: 'a cat' }]);
      await new Agent({ ...quiet, llm: model(), stream: false })
        .chat('What is this?', undefined, undefined, { attachments: [`data:image/png;base64,${PNG}`, LINK] });
      const sent = JSON.stringify(server.requests[0].messages);
      expect(sent).toContain(PNG);
      expect(sent).toContain(LINK);
    });

    it('reports a dropped stream and a refusal', async () => {
      server.setScript([{ text: 'one two three', cutAfter: 1 }]);
      await expect(new Agent({ ...quiet, llm: model() }).chat('hi')).rejects.toMatchObject({ code: 'INCOMPLETE' });
      server.setScript([{ status: 401, error: { message: 'bad key' } }]);
      await expect(new Agent({ ...quiet, llm: model() }).chat('hi')).rejects.toMatchObject({ status: 401 });
    });
  });

  it('sends temperature and maxTokens when you set them', async () => {
    server.setScript([{ text: 'ok' }]);
    await new Agent({ ...quiet, model: MODELS[0][2](), llm: { temperature: 0, maxTokens: 7 } as any, stream: false }).chat('hi');
    expect(server.requests[0].body).toMatchObject({ temperature: 0, max_tokens: 7 });
  });

  it.each(['llm', 'model'] as const)('takes a model object as the `model` of the settings in `%s`', async (option) => {
    server.setScript([{ status: 404, error: { message: 'no such model' } }, { text: 'ok' }]);
    const model = createOpenAI({ apiKey: 'dummy', baseURL: server.url }).chat('gpt-4o');
    const agent = new Agent({
      ...quiet, stream: false, [option]: { model, temperature: 0, maxTokens: 7, fallbackModels: ['openai/gpt-4o-mini'] },
      apiKey: 'dummy', baseURL: server.url,
    });
    expect(agent.getModel()).toBe('openai/gpt-4o');
    expect(agent.getBackendSource()).toBe('custom');
    expect(await agent.chat('hi')).toBe('ok');
    expect(server.requests.map(({ body }) => body.model)).toEqual(['gpt-4o', 'gpt-4o-mini']);
    expect(server.requests[0].body).toMatchObject({ temperature: 0, max_tokens: 7 });
  });

  it('keeps the model object of the settings in a copy of the agent', async () => {
    server.setScript(() => ({ text: 'ok' }));
    const llm = { model: MODELS[0][2](), maxTokens: 7 };
    await forkAgent(new Agent({ ...quiet, llm, stream: false, runId: 'r', attribution: true }), 'other').chat('hi');
    expect(server.requests[0].body).toMatchObject({ model: 'gpt-4o', max_tokens: 7 });
    expect(server.requests[0].headers['x-session-id']).toBe('other');
  });

  it('names the form for settings when it refuses a value', () => {
    expect(() => new Agent({ ...quiet, llm: { model: { id: 'x' }, promptCaching: true } as any })).toThrow('{ model: anthropic("claude-sonnet-5-5"), promptCaching: true }');
  });

  it('stops the request when the run is cancelled or the reader leaves', async () => {
    server.setScript(() => ({ text: 'one two three', gapMs: 100 }));
    const controller = new AbortController();
    const run = new Agent({ ...quiet, llm: MODELS[0][2]() }).chat('hi', undefined, controller.signal);
    await server.waitForRequests(1);
    controller.abort();
    await expect(run).rejects.toMatchObject({ code: 'CANCELLED' });
    for await (const _ of new Agent({ ...quiet, llm: MODELS[0][2]() }).stream('hi')) break;
    await server.waitForAborts(2);
  });

  it('is blocked by allowModelRequests(false)', async () => {
    allowModelRequests(false);
    try {
      await expect(new Agent({ ...quiet, llm: MODELS[0][2]() }).chat('hi')).rejects.toThrow(/Blocked a real request/);
    } finally {
      allowModelRequests(true);
    }
    expect(server.requests).toHaveLength(0);
  });
});

/** A model that answers from a script of specification-level replies and keeps every call. */
function specModel(version: 'v1' | 'v2' | 'v4', replies: any[][]) {
  const calls: any[] = [];
  const v1 = version === 'v1';
  const usage = v1 ? { promptTokens: 12, completionTokens: 3 }
    : version === 'v2' ? { inputTokens: 12, outputTokens: 3, totalTokens: 15 }
      : { inputTokens: { total: 12 }, outputTokens: { total: 3 } };
  const finish = (parts: any[]) => {
    const reason = parts.some((part) => part.type === 'tool-call') ? 'tool-calls' : 'stop';
    return version === 'v4' ? { unified: reason, raw: reason } : reason;
  };
  const next = (options: any) => { calls.push(options); return replies[calls.length - 1]; };
  const model = {
    specificationVersion: version, provider: 'mock.chat', modelId: 'm', supportedUrls: {},
    async doGenerate(options: any) {
      const parts = next(options);
      if (!v1) return { content: parts, finishReason: finish(parts), usage, warnings: [] };
      return {
        text: parts.filter((part) => part.type === 'text').map((part) => part.text).join(''),
        reasoning: parts.filter((part) => part.type === 'reasoning').map(({ text, signature }) => ({ type: 'text', text, signature })),
        toolCalls: parts.filter((part) => part.type === 'tool-call').map(({ input, ...call }) => ({ ...call, toolCallType: 'function', args: input })),
        finishReason: finish(parts), usage, rawCall: {},
      };
    },
    async doStream(options: any) {
      const parts = next(options);
      const chunks = parts.flatMap((part: any, id: number): any[] => {
        if (part.type === 'tool-call') return [v1 ? { ...part, toolCallType: 'function', args: part.input, input: undefined } : part];
        if (v1) {
          return part.type === 'text' ? [{ type: 'text-delta', textDelta: part.text }]
            : [{ type: 'reasoning', textDelta: part.text }, { type: 'reasoning-signature', signature: part.signature }];
        }
        return [
          { type: `${part.type}-start`, id: `${id}` },
          { type: `${part.type}-delta`, id: `${id}`, delta: part.text },
          { type: `${part.type}-end`, id: `${id}`, providerMetadata: part.providerMetadata },
        ];
      });
      chunks.push({ type: 'finish', finishReason: finish(parts), usage });
      return { stream: new ReadableStream({ start(c) { chunks.forEach((chunk) => c.enqueue(chunk)); c.close(); } }) };
    },
  };
  return { model, calls };
}

describe.each(['v1', 'v2', 'v4'] as const)('specification %s', (version) => {
  const v1 = version === 'v1';

  it.each([false, true])('answers, runs tools and returns the reasoning in order (stream: %s)', async (stream) => {
    const meta = { mock: { signature: 's1' } };
    const { model, calls } = specModel(version, [
      [
        { type: 'reasoning', text: 'Hm.', ...(v1 ? { signature: 's1' } : { providerMetadata: meta }) },
        { type: 'text', text: 'Let me check.' },
        { type: 'tool-call', toolCallId: 'c1', toolName: 'weather', input: '{"city":"Paris"}', ...(v1 ? {} : { providerMetadata: meta }) },
        { type: 'tool-call', toolCallId: 'c2', toolName: 'weather', input: '{"city":"Rome"}' },
      ],
      [{ type: 'text', text: 'It is sunny.' }],
    ]);
    const agent = new Agent({ ...quiet, llm: model, tools: [weather], stream });
    expect(await agent.chat('Weather?')).toBe('It is sunny.');

    const tools = v1 ? calls[0].mode.tools : calls[0].tools;
    expect(tools).toMatchObject([{ type: 'function', name: 'weather', [v1 ? 'parameters' : 'inputSchema']: { type: 'object' } }]);
    expect(calls[0].prompt).toEqual([
      expect.objectContaining({ role: 'system' }),
      { role: 'user', content: [{ type: 'text', text: 'Weather?' }] },
    ]);
    const args = v1 ? 'args' : 'input';
    const result = (text: string) => (v1 ? { result: text } : { output: { type: 'text', value: text } });
    expect(calls[1].prompt.slice(2)).toEqual([
      {
        role: 'assistant',
        content: [
          { type: 'reasoning', text: 'Hm.', ...(v1 ? { signature: 's1' } : { providerOptions: meta }) },
          { type: 'text', text: 'Let me check.' },
          { type: 'tool-call', toolCallId: 'c1', toolName: 'weather', [args]: { city: 'Paris' }, ...(v1 ? {} : { providerOptions: meta }) },
          { type: 'tool-call', toolCallId: 'c2', toolName: 'weather', [args]: { city: 'Rome' } },
        ],
      },
      {
        role: 'tool',
        content: [
          { type: 'tool-result', toolCallId: 'c1', toolName: 'weather', ...result('Sunny in Paris') },
          { type: 'tool-result', toolCallId: 'c2', toolName: 'weather', ...result('Sunny in Rome') },
        ],
      },
    ]);
  });

  it('gets pictures and a schema in its own form', async () => {
    const { model, calls } = specModel(version, [[{ type: 'text', text: 'ok' }], [{ type: 'text', text: '{"a":1}' }]]);
    const attachments = [`data:image/png;base64,${PNG}`, LINK];
    await new Agent({ ...quiet, llm: model, stream: false }).chat('hi', undefined, undefined, { attachments });
    const bytes = new Uint8Array(Buffer.from(PNG, 'base64'));
    const url = new URL(LINK);
    expect(calls[0].prompt[1].content.slice(1)).toEqual({
      v1: [{ type: 'image', image: bytes, mimeType: 'image/png' }, { type: 'image', image: url, mimeType: 'image/webp' }],
      v2: [{ type: 'file', mediaType: 'image/png', data: PNG }, { type: 'file', mediaType: 'image/webp', data: url }],
      v4: [{ type: 'file', mediaType: 'image/png', data: { type: 'data', data: PNG } }, { type: 'file', mediaType: 'image/webp', data: { type: 'url', url } }],
    }[version]);

    const schema = { type: 'object', properties: { a: { type: 'number' } } };
    expect(await new Agent({ ...quiet, llm: model, outputSchema: schema }).chat('hi')).toBe('{"a":1}');
    if (v1) expect(calls[1]).toMatchObject({ mode: { type: 'object-json' }, prompt: [{ content: expect.stringContaining('"a"') }, {}] });
    else expect(calls[1].responseFormat).toMatchObject({ type: 'json', schema });
  });
});

it('refuses a specification it does not know', () => {
  const model: any = { ...specModel('v4', []).model, specificationVersion: 'v9' };
  expect(() => new Agent({ ...quiet, llm: model })).toThrow(/specification v9.*AI SDK 4 to 7/);
});
