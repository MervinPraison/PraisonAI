/** Pictures that a tool returns reach the model, over a real local server. */
import { startModelServer, type ModelScript, type ModelServer, type RecordedRequest } from '../../helpers/http-model-server';
import { Agent, type SimpleAgentConfig } from '../../../src/agent/simple';
import { isPictureNote } from '../../../src/llm/providers/image-parts';
import { splitToolResult } from '../../../src/agent/features/tool-pictures';
import { RouterAgent } from '../../../src/agent/router';
import { HooksManager } from '../../../src/hooks';
import { toolCallOutput } from '../../../src/mcp/result';
import { MemoryDbAdapter } from '../../../src/db/memory-adapter';
import { resetObservabilityAdapter, setObservabilityAdapter } from '../../../src/observability';
import { MemoryObservabilityAdapter } from '../../../src/observability/adapters/memory';
import { tool } from '../../../src/tools/decorator';
import { Logger } from '../../../src/utils/logger';

/** Not a real picture, but it begins like one. Each has other data. */
const png = (n = 0) => `iVBORw0KGgo${String(n).padStart(5, '0')}`;
const shot = (n = 0) => ({ type: 'image', data: png(n), mimeType: 'image/png' });

let server: ModelServer;
let warn: jest.SpyInstance;
beforeEach(async () => {
  server = await startModelServer();
  warn = jest.spyOn(Logger, 'warn').mockImplementation(async () => undefined);
});
afterEach(async () => { warn.mockRestore(); await server.close(); });

const named = (name: string, execute: () => unknown) =>
  tool({ name, description: name, parameters: { type: 'object', properties: {} }, execute: async () => execute() });
const agentWith = (execute: () => unknown, script: ModelScript, config: Partial<SimpleAgentConfig> = {}) => {
  server.setScript(script);
  return new Agent({ name: 'Ann', instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, verbose: false, stream: false, tools: [named('look', execute)], ...config });
};
const once = (calls = 1): ModelScript => [{ tools: Array.from({ length: calls }, () => ({ name: 'look', args: {} })) }, { text: 'I see it.' }];
const url = (n = 0) => `data:image/png;base64,${png(n)}`;
const label = { type: 'text', text: 'Returned by the tool look, not written by the user:' };
const picture = (n = 0) => ({ type: 'image_url', image_url: { url: url(n) } });
const shownIn = (request: RecordedRequest) => request.rawBody.match(/iVBORw0KGgo\d{5}/g) ?? [];

describe('a picture that a tool returns', () => {
  it.each([[1, false], [1, true], [2, false], [2, true]])('follows all results of its round (%s calls, stream: %s)', async (calls, stream) => {
    let n = 0;
    expect(await agentWith(() => [{ type: 'text', text: '10 x 20' }, shot(n++)], once(calls), { stream }).chat('go')).toBe('I see it.');
    const sent = server.requests[1].messages.slice(-1 - calls);
    expect(sent.map((m) => m.role)).toEqual([...Array(calls).fill('tool'), 'user']);
    expect(sent[0].content).toBe('10 x 20\n[image: image/png]');
    expect(sent[calls].content).toEqual(Array.from({ length: calls }, (_, i) => [label, picture(i)]).flat());
  });

  it.each([
    ['Claude', 'anthropic/claude-sonnet-5-6', () => server.url],
    ['Gemini', 'google/gemini-3.8-flash', () => server.geminiUrl],
    ['Responses API', { model: 'gpt-4o-mini', api: 'responses' as const }, () => server.url],
  ])('is sent in the form of %s', async (_, llm, baseURL) => {
    for (const stream of [false, true]) {
      let n = 0;
      expect(await agentWith(() => shot(n++), once(2), { llm, baseURL: baseURL(), stream }).chat('go')).toBe('I see it.');
      const request = server.requests[server.requests.length - 1];
      expect(shownIn(request)).toEqual([png(0), png(1)]);
      expect(request.rawBody.split('[image: image/png]')).toHaveLength(3);
    }
  });

  it.each([
    ['one part', () => shot()],
    ['the part of createImagePart()', () => ({ type: 'image', image: png(), mimeType: 'image/png' })],
    ['bytes', () => [{ type: 'image', image: Buffer.from(png(), 'base64') }]],
    ['the part of OpenAI', () => [picture()]],
    ['the file part of the AI SDK', () => [{ type: 'file', data: png(), mediaType: 'image/png' }]],
  ])('may be written as %s', async (_, result) => {
    await agentWith(result, once()).chat('go');
    expect(shownIn(server.requests[1])).toEqual([png()]);
    expect(server.requests[1].toolMessages[0].content).toBe('[image: image/png]');
  });

  it.each([
    ['a link', [{ type: 'image_url', image_url: { url: 'http://127.0.0.1/x.png' } }]],
    ['search results', [{ type: 'image', url: 'https://example.com/x.png', title: 'X' }]],
    ['text parts', [{ type: 'text', text: 'a' }]],
    ['data that is no base64', { type: 'image', data: '<svg>' }],
    ['a plain object', { width: 1, height: 2 }],
    ['an empty list', []],
  ])('is not made of %s: that stays as it was', async (_, result) => {
    await agentWith(() => result, once()).chat('go');
    expect(server.requests[1].messages[server.requests[1].messages.length - 1]).toMatchObject({ role: 'tool', content: JSON.stringify(result) });
  });

  it('is shown when it stands beside something else, which becomes text', async () => {
    await agentWith(() => [shot(), { id: 1 }, { type: 'image', data: '<svg>' }], once()).chat('go');
    expect(server.requests[1].toolMessages[0].content).toBe('[image: image/png]\n{"id":1}\n[image: not shown]');
    expect(shownIn(server.requests[1])).toEqual([png()]);
  });

  it.each([
    ['audio', { type: 'audio', data: 'AAAA', mimeType: 'audio/wav' }],
    ['audio without a type of data', { type: 'audio', data: 'AAAA' }],
    ['another kind with a type of data', { type: 'blob', data: 'AAAA', mediaType: 'application/pdf' }],
  ])('does not put the data of %s beside it into the text', async (_, other) => {
    await agentWith(() => [shot(), other], once()).chat('go');
    expect(server.requests[1].toolMessages[0].content).toBe('[image: image/png]\n[image: not shown]');
  });

  it('stays when a part beside it cannot be written as JSON', async () => {
    await agentWith(() => [shot(), { data: 'ok', count: BigInt(1) }], once()).chat('go');
    expect(server.requests[1].toolMessages[0].content).toBe('[image: image/png]\n[not shown]');
    expect(shownIn(server.requests[1])).toEqual([png()]);
  });

  it('is only named when no model takes it', async () => {
    const big = 'iVBOR'.padEnd(5_000_000, 'A');
    await agentWith(() => [{ type: 'image', data: 'AAAA', mimeType: 'image/tiff' }, { type: 'image', data: big, mimeType: 'image/png' }], once()).chat('go');
    expect(server.requests[1].messages[server.requests[1].messages.length - 1]).toMatchObject({
      role: 'tool', content: '[image: image/tiff, not shown: use PNG, JPEG, GIF or WebP]\n[image: image/png, not shown: larger than 5 MB as base64]',
    });
  });

  it('may be left out by a tool that is called by something else', async () => {
    const look = tool({
      name: 'look', description: 'look', parameters: { type: 'object', properties: {} },
      execute: async (_args: unknown, context) => {
        context?.addPicture?.(shot() as { type: 'image'; data: string });
        return 'a picture';
      },
    });
    expect(await look.execute({})).toBe('a picture');
    await agentWith(() => 1, once(), { tools: [look] }).chat('go');
    expect(shownIn(server.requests[1])).toEqual([png()]);
    expect(server.requests[1].toolMessages[0].content).toBe('a picture');
  });

  it('is not cut by outputLimit', async () => {
    await agentWith(() => [{ type: 'text', text: 'x'.repeat(500) }, shot()], once(), { toolConfig: { outputLimit: 40 } }).chat('go');
    expect(server.requests[1].toolMessages[0].content.length).toBeLessThan(120);
    expect(shownIn(server.requests[1])).toEqual([png()]);
  });
});

describe('many pictures', () => {
  const looksUntil = (rounds: number): ModelScript => (_, index) => (index < rounds ? { tools: [{ name: 'look', args: { index } }] } : { text: 'done' });

  it('keeps the last three', async () => {
    let n = 0;
    await agentWith(() => shot(n++), looksUntil(5)).chat('go');
    expect(shownIn(server.requests[5])).toEqual([png(2), png(3), png(4)]);
    expect(server.requests[5].messages.map((m) => m.role)).toEqual(['system', 'user', ...Array(5).fill(['assistant', 'tool', 'user']).flat()]);
  });

  it('keeps all of the latest round', async () => {
    let n = 0;
    await agentWith(() => Array.from({ length: 4 }, () => shot(n++)), looksUntil(2)).chat('go');
    expect(shownIn(server.requests[2])).toEqual([png(4), png(5), png(6), png(7)]);
  });

  it('does not take new pictures for a call that repeats itself', async () => {
    let n = 0;
    const always: ModelScript = (_, index) => (index < 12 ? { tools: [{ name: 'look', args: {} }] } : { text: 'done' });
    await agentWith(() => shot(n++), always, { maxIterations: 20 }).chat('go');
    expect(n).toBe(12);
    n = 0;
    server.requests.length = 0;
    await agentWith(() => { n++; return shot(); }, ({ toolNames }) => (toolNames.length ? { tools: [{ name: 'look', args: {} }] } : { text: 'done' }), { maxIterations: 20 }).chat('go').catch(() => undefined);
    expect(n).toBeLessThan(12);
  });
});

describe('a model that cannot read pictures', () => {
  const nvidiaKey = process.env.NVIDIA_API_KEY;
  afterAll(() => {
    if (nvidiaKey === undefined) delete process.env.NVIDIA_API_KEY;
    else process.env.NVIDIA_API_KEY = nvidiaKey;
  });

  const blind = (status: number): ModelScript => {
    let asked = 0;
    return ({ rawBody }) => {
      if (rawBody.includes('iVBOR')) return { status, error: { message: 'image input is not supported' } };
      return asked++ < 2 ? { tools: [{ name: 'look', args: {} }] } : { text: 'I cannot see it.' };
    };
  };

  it.each([
    [400, 'gpt-4o-mini', false], [400, 'gpt-4o-mini', true], [404, 'gpt-4o-mini', false], [422, 'gpt-4o-mini', false],
    [400, 'anthropic/claude-sonnet-5-6', false], [400, 'nvidia-nim/meta/llama-3', true],
  ])('gets the text, with one warning (%s, %s, stream: %s)', async (status, llm, stream) => {
    let ran = 0;
    process.env.NVIDIA_API_KEY = 'test';
    expect(await agentWith(() => { ran++; return shot(); }, blind(status), { llm, stream }).chat('go')).toBe('I cannot see it.');
    // Asked, refused, asked again, and from then on without pictures.
    expect(server.requests.map((r) => shownIn(r).length)).toEqual([0, 1, 0, 0]);
    expect(ran).toBe(2);
    expect(warn.mock.calls.filter(([line]) => String(line).includes('refused the pictures'))).toHaveLength(1);
  });

  it('goes by the model that a tool has switched to', async () => {
    const agent: Agent = agentWith(() => { agent.switchModel('gpt-4o'); return shot(); }, blind(400));
    expect(await agent.chat('go')).toBe('I cannot see it.');
    expect(server.requests.map((r) => shownIn(r).length)).toEqual([0, 1, 0, 0]);
  });

  it('keeps a key that the provider quotes out of the warning', async () => {
    const quoting: ModelScript = ({ rawBody }, index) => (rawBody.includes('iVBOR')
      ? { status: 400, error: { message: 'bad image for key sk-abcdefghijklmnopqrstuvwx' } }
      : index ? { text: 'I cannot see it.' } : { tools: [{ name: 'look', args: {} }] });
    await agentWith(() => shot(), quoting).chat('go');
    const logged = warn.mock.calls.filter(([line]) => String(line).includes('refused the pictures'));
    expect(logged).toHaveLength(1);
    expect(logged.map((call) => call.map((one: unknown) => (one instanceof Error ? one.message : String(one))).join(' ')).join()).not.toContain('sk-abcdefghijklmnop');
  });

  it('is sent once when a tool both adds it and returns it', async () => {
    const both = tool({
      name: 'look', description: 'look', parameters: { type: 'object', properties: {} },
      execute: async (_: any, context?: any) => { context?.addPicture?.(shot()); return shot(); },
    });
    await agentWith(() => null, once(), { tools: [both] }).chat('go');
    expect(shownIn(server.requests[1])).toEqual([png()]);
  });

  it('gets the request without them: nothing stands after the tool results', async () => {
    const strict: ModelScript = (request, index) => {
      const after = request.messages.some((m: any, i: number) => m.role === 'user' && request.messages[i - 1]?.role === 'tool');
      if (after) return { status: 400, error: { message: "Unexpected role 'user' after role 'tool'" } };
      return index ? { text: 'I cannot see it.' } : { tools: [{ name: 'look', args: {} }] };
    };
    expect(await agentWith(() => shot(), strict).chat('go')).toBe('I cannot see it.');
  });

  it('is kept from the pictures when a later request fails for another reason', async () => {
    const script = [{ tools: [{ name: 'look', args: {} }] }, { status: 400, error: { message: 'no pictures' } },
      { tools: [{ name: 'look', args: {} }] }, { status: 400, error: { message: 'bad request' } }];
    await expect(agentWith(() => shot(), script).chat('go')).rejects.toThrow('bad request');
    expect(server.requests.map((r) => shownIn(r).length)).toEqual([0, 1, 0, 0]);
    expect(warn.mock.calls.filter(([line]) => String(line).includes('refused the pictures'))).toHaveLength(1);
  });

  it('leaves the pictures to the next model when it fails later', async () => {
    const calls = { tools: [{ name: 'look', args: {} }] };
    const down = { status: 404, error: { message: 'no such model' } };
    const script = [calls, { status: 400, error: { message: 'no pictures' } }, calls, down, { text: 'I see it.' }];
    const agent = agentWith(() => shot(), script, { llm: { model: 'gpt-4o-mini', fallbackModels: ['gpt-4o'] } } as any);
    expect(await agent.chat('go')).toBe('I see it.');
    expect(shownIn(server.requests[server.requests.length - 1])).not.toEqual([]);
  });

  it('is told that the picture it was promised is not shown', async () => {
    await agentWith(() => shot(), blind(400)).chat('go');
    expect(server.requests[server.requests.length - 1].toolMessages[0].content).toBe('[image: image/png, not shown]');
  });

  it('gets the text from a server that says so with status 500', async () => {
    expect(await agentWith(() => shot(), blind(500)).chat('go')).toBe('I cannot see it.');
  });

  it('is not guessed from a request that fails without pictures too', async () => {
    const agent = agentWith(() => shot(), (_, index) => (index === 0 ? { tools: [{ name: 'look', args: {} }] } : { status: 400, error: { message: 'bad request' } }));
    await expect(agent.chat('go')).rejects.toThrow('bad request');
    expect(server.requests).toHaveLength(3);
    expect(warn.mock.calls.filter(([line]) => String(line).includes('refused the pictures'))).toHaveLength(0);
  });

  it('is made shorter first when it is too long, and keeps its pictures', async () => {
    const tooLong = { status: 400, error: { message: "This model's maximum context length is exceeded", code: 'context_length_exceeded' } };
    // With the picture, the request is taken only without the long first question.
    const agent = agentWith(() => shot(), ({ messages, rawBody }) => {
      if (!messages.some((m: any) => m.content === 'go')) return { text: 'a'.repeat(4000) };
      if (!rawBody.includes('iVBOR')) return { tools: [{ name: 'look', args: {} }] };
      return rawBody.includes('b'.repeat(4000)) ? tooLong : { text: 'I see it.' };
    });
    await agent.chat('b'.repeat(4000));
    expect(await agent.chat('go')).toBe('I see it.');
    expect(shownIn(server.requests[server.requests.length - 1])).toEqual([png()]);
    expect(warn.mock.calls.filter(([line]) => String(line).includes('refused the pictures'))).toHaveLength(0);
  });

  it('does not lose the pictures of the user', async () => {
    const agent = agentWith(() => 1, () => ({ status: 400, error: { message: 'no' } }));
    await expect(agent.chat('go', { attachments: [url()] })).rejects.toThrow();
    expect(server.requests).toHaveLength(1);
  });
});

describe('what is kept of a picture', () => {
  it('is the short text: in the conversation, the store, the events and the trace', async () => {
    const long = 'iVBOR'.padEnd(20_000, 'A');
    const db = new MemoryDbAdapter();
    const trace = new MemoryObservabilityAdapter();
    setObservabilityAdapter(trace);
    try {
      const events: unknown[] = [];
      const agent = agentWith(() => ({ type: 'image', data: long, mimeType: 'image/png' }), once(), { db, sessionId: 's' });
      await agent.start('go', undefined, () => undefined, undefined, (event) => events.push(event));
      expect(server.requests[1].rawBody).toContain(long);
      expect(agent.getHistory().map((m) => [m.role, m.content])).toEqual([
        ['user', 'go'], ['assistant', ''], ['tool', '[image: image/png]'], ['assistant', 'I see it.'],
      ]);
      expect(events).toContainEqual(expect.objectContaining({ type: 'tool_result', ok: true, output: '[image: image/png]' }));
      for (const kept of [await db.getMessages('s'), events, trace.getAllTraces()]) {
        expect(JSON.stringify(kept)).not.toContain('A'.repeat(2000));
      }

      // A chat restored from the store is one that providers accept.
      const restored = agentWith(() => 1, [{ text: 'yes' }], { db, sessionId: 's' });
      await restored.chat('and now?');
      expect(server.requests[2].messages.map((m) => m.role)).toEqual(['system', 'user', 'assistant', 'tool', 'assistant', 'user']);
    } finally {
      resetObservabilityAdapter();
    }
  });

  it('does not change which model a RouterAgent uses', async () => {
    const chosen = jest.fn((_prompt: string) => 'gpt-4o-mini');
    server.setScript(once());
    const router = new RouterAgent({
      models: ['gpt-4o-mini', 'gpt-4o'], modelRouter: { selectModel: chosen, getModelInfo: () => ({ provider: 'openai', costPer1kTokens: 1 }), estimateCost: () => 0, models: [] } as any,
      apiKey: 'test', baseUrl: server.url, instructions: 'x', tools: [named('look', () => shot())],
    } as any);
    expect(await router.agent!.chat('what is on the screen?', undefined, undefined, { stream: false })).toBe('I see it.');
    expect(shownIn(server.requests[1])).toEqual([png()]);
    expect(chosen.mock.calls.map(([prompt]) => prompt)).toEqual(['what is on the screen?', 'what is on the screen?']);
  });

  it('is not in the way of the answer at the step limit', async () => {
    const agent = agentWith(() => shot(), (_, index) => (index === 0 ? { text: 'Let me look.', tools: [{ name: 'look', args: {} }] } : { text: '' }), { maxIterations: 1 });
    expect(await agent.chat('go')).toBe('Let me look.');
  });
});

it('an MCP picture that cannot be read is a marker, and the others are shown', () => {
  const good = { type: 'image', data: png(), mimeType: 'image/png' };
  const addPicture = jest.fn();
  expect(toolCallOutput('look', { content: [good, { type: 'image', data: '<svg>', mimeType: 'image/svg+xml' }] }, addPicture))
    .toBe('[image: image/png]\n[image: image/svg+xml]');
  expect(addPicture.mock.calls).toEqual([[good]]);
});

it.each([
  ['and leaves the picture with it', undefined, [png()]],
  ['and lets them keep the picture back', 'redacted', []],
  ['also by changing the result object', 'edit', []],
])('gives the hooks of a screenshot or MCP tool the text they got before, %s', async (_, replacement, shown) => {
  const seen: unknown[] = [];
  const hooks = new HooksManager();
  const look = tool({
    name: 'look', description: 'look', parameters: { type: 'object', properties: {} },
    execute: async (_args: unknown, context) => {
      context?.addPicture?.(shot() as { type: 'image'; data: string });
      return replacement === 'edit' ? { said: 'text' } : 'text';
    },
  });
  hooks.register('post_tool_call', (context: any) => {
    seen.push(typeof context.result === 'string' ? context.result : context.result.said);
    if (replacement === 'edit') context.result.said = 'redacted';
    else if (replacement) context.result = replacement;
  });
  await agentWith(() => 1, once(), { tools: [look], hooks }).chat('go');
  expect(seen).toEqual(['text']);
  const told = replacement === 'edit' ? '{"said":"redacted"}' : replacement ?? 'text';
  expect(server.requests[1].toolMessages[0].content).toBe(told);
  expect(shownIn(server.requests[1])).toEqual(shown);
});

it('keeps the pictures for the next model when leaving them out did not help', async () => {
  let asked = 0;
  const down = { status: 404, error: { message: 'no such model' } };
  const script = [{ tools: [{ name: 'look', args: {} }] }, down, down, { text: 'I see it.' }];
  const agent = agentWith(() => shot(), () => script[asked++], { llm: { model: 'gpt-4o-mini', fallbackModels: ['gpt-4o'] } } as any);
  expect(await agent.chat('go')).toBe('I see it.');
  expect(shownIn(server.requests[server.requests.length - 1])).toEqual([png()]);
});

it('takes no picture without data, also from a long blank one', () => {
  const addPicture = jest.fn();
  const from = (data: string) => toolCallOutput('look', { content: [{ type: 'image', data, mimeType: 'image/png' }] }, addPicture);
  // A pattern that looks at this twice over would not end within the time of a test.
  for (const data of ['   ', `${' '.repeat(300_000)}!`]) from(data);
  expect(addPicture).not.toHaveBeenCalled();
});

it('reads past its own picture messages only, not past a user who begins the same way', () => {
  expect(isPictureNote('Returned by the tool look, not written by the user:')).toBe(true);
  expect(isPictureNote('Returned by the tool shed, where is the ladder?')).toBe(false);
});

it('shows only the pictures of the attempt that succeeded', async () => {
  let attempt = 0;
  const look = tool({
    name: 'look', description: 'look', parameters: { type: 'object', properties: {} },
    execute: async (_args: unknown, context) => {
      context?.addPicture?.(shot(attempt) as { type: 'image'; data: string });
      if (!attempt++) throw new Error('not yet');
      return 'text';
    },
  });
  await agentWith(() => 1, once(), { tools: [look], toolConfig: { retryPolicy: { maxAttempts: 2, initialDelay: 0.001 } } as any }).chat('go');
  expect(shownIn(server.requests[1])).toEqual([png(1)]);
});

it('calls a jpg a jpeg, which providers know', () => {
  const found = splitToolResult({ type: 'image', data: png(), mimeType: 'image/jpg' });
  expect(found?.pictures[0].url.startsWith('data:image/jpeg;base64,')).toBe(true);
});

it('keeps an object that only has a field called data', () => {
  const found = splitToolResult([shot(), { id: 1, data: 'measured width=10' }]);
  expect(found?.text).toBe('[image: image/png]\n{"id":1,"data":"measured width=10"}');
});

it('shows only the pictures of the attempt of a tool that succeeded, with its own retryPolicy', async () => {
  let attempt = 0;
  const look = tool({
    name: 'look', description: 'look', parameters: { type: 'object', properties: {} },
    retryPolicy: { maxAttempts: 2, initialDelayMs: 1, retryOn: ['unknown'] },
    execute: async (_args: unknown, context) => {
      context?.addPicture?.(shot(attempt) as { type: 'image'; data: string });
      if (!attempt++) throw new Error('not yet');
      return 'text';
    },
  });
  await agentWith(() => 1, once(), { tools: [look] }).chat('go');
  expect(attempt).toBe(2);
  expect(shownIn(server.requests[1])).toEqual([png(1)]);
});

it.each([
  ['refuses', () => ({ success: false, error: 'not allowed' })],
  ['changes', () => ({ success: true, result: 'redacted' })],
])('shows no picture of a result that an output guardrail %s', async (_what, check) => {
  const look = tool({
    name: 'look', description: 'look', parameters: { type: 'object', properties: {} },
    outputGuardrails: check,
    execute: async (_args: unknown, context) => {
      context?.addPicture?.(shot() as { type: 'image'; data: string });
      return 'text';
    },
  });
  await agentWith(() => 1, once(), { tools: [look] }).chat('go');
  expect(shownIn(server.requests[1])).toEqual([]);
});

it('shows the picture of a result that an output guardrail approves', async () => {
  const look = tool({
    name: 'look', description: 'look', parameters: { type: 'object', properties: {} },
    outputGuardrails: () => true,
    execute: async (_args: unknown, context) => {
      context?.addPicture?.(shot() as { type: 'image'; data: string });
      return 'text';
    },
  });
  await agentWith(() => 1, once(), { tools: [look] }).chat('go');
  expect(shownIn(server.requests[1])).toEqual([png()]);
});
