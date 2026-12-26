/**
 * Switching the model takes no option away. One row for each option, one cell
 * for each way to a model: the option works, or the SDK says that this provider
 * has no such thing. Read at a real server, where the model would be.
 */
import { startModelServer, type ModelServer, type RecordedRequest, type ScriptedReply } from '../../helpers/http-model-server';
import { createAnthropic } from '@ai-sdk/anthropic';
import { createOpenAI } from '@ai-sdk/openai';
import { z } from 'zod';
import { Agent } from '../../../src/agent/simple';
import { AnthropicProvider, GoogleProvider, OpenAIProvider } from '../../../src/llm/providers';
import { AISDKModelProvider } from '../../../src/llm/providers/ai-sdk/model-object';
import type { LLMProvider } from '../../../src/llm/providers/types';
import { resetParityNotices } from '../../../src/utils/parity-notice';

const WAYS = ['OpenAI chat', 'OpenAI Responses', 'Claude', 'Gemini', 'AI SDK'] as const;
type Way = (typeof WAYS)[number];

interface Row {
  /** Throws unless the option works here. */
  works(way: Way): Promise<unknown>;
  /** Where the provider has no such thing: what the SDK says. */
  says?: Partial<Record<Way, RegExp>>;
}

let server: ModelServer;
const notices: string[] = [];
const silent = process.env.PRAISONAI_PARITY_SILENT;
beforeAll(async () => {
  // The notices are what is tested.
  delete process.env.PRAISONAI_PARITY_SILENT;
  server = await startModelServer();
});
afterAll(async () => {
  if (silent !== undefined) process.env.PRAISONAI_PARITY_SILENT = silent;
  await server.close();
});
beforeEach(() => {
  resetParityNotices();
  notices.length = 0;
  server.requests.length = 0;
  server.setScript(() => ({ text: 'ok' }));
  jest.spyOn(console, 'warn').mockImplementation((...said) => { notices.push(said.join(' ')); });
});
afterEach(() => jest.restoreAllMocks());

const MODELS: Record<Way, string> = {
  'OpenAI chat': 'gpt-4o-mini', 'OpenAI Responses': 'gpt-6-sol', Claude: 'anthropic/claude-opus-4-8', Gemini: 'google/gemini-3.5-flash', 'AI SDK': 'gpt-4o-mini',
};

/** An Agent on `way`, written as a user writes it. `llm` holds the settings of the model. */
function agentOn(way: Way, llm: Record<string, unknown> = {}, more: Record<string, unknown> = {}, object?: unknown): Agent {
  const { model = MODELS[way], ...settings } = llm;
  const own = way === 'AI SDK'
    ? { model: object ?? createOpenAI({ apiKey: 'k', baseURL: server.url }).chat(model as any), ...(Object.keys(settings).length ? { llm: settings } : {}) }
    : { llm: { model, ...(way === 'OpenAI Responses' ? { api: 'responses' } : {}), ...settings }, apiKey: 'k', baseURL: way === 'Gemini' ? server.geminiUrl : server.url };
  return new Agent({ instructions: 'Be kind.', verbose: false, stream: false, ...own, ...more } as any);
}
const claudeObject = (model: string) => createAnthropic({ apiKey: 'k', baseURL: server.url })(model as any);

/** The first of `paths` that the request has, such as `generationConfig.seed`. */
const field = ({ body }: RecordedRequest, ...paths: string[]): any =>
  paths.map((path) => path.split('.').reduce((value, name) => value?.[name], body)).find((value) => value !== undefined);
const last = () => server.requests[server.requests.length - 1];

const ping = { type: 'function', function: { name: 'ping', description: 'Ping', parameters: { type: 'object', properties: {} } } };
const withPing = { tools: [ping], toolFunctions: { ping: () => 'pong' } };

const PNG = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==';

/** The same counts in the words of each provider: 100 read, 60 of them from the cache; 20 written, 5 of them thoughts. */
const OPENAI = { usage: { prompt_tokens: 100, completion_tokens: 20, total_tokens: 120, prompt_tokens_details: { cached_tokens: 60 }, completion_tokens_details: { reasoning_tokens: 5 } } };
const RESPONSES = {
  id: 'r', status: 'completed', output: [{ type: 'message', role: 'assistant', content: [{ type: 'output_text', text: 'ok' }] }],
  usage: { input_tokens: 100, output_tokens: 20, total_tokens: 120, input_tokens_details: { cached_tokens: 60 }, output_tokens_details: { reasoning_tokens: 5 } },
};
const CLAUDE = { input_tokens: 40, cache_read_input_tokens: 60, cache_creation_input_tokens: 0, output_tokens: 20, output_tokens_details: { thinking_tokens: 5 } };
const GEMINI = {
  candidates: [{ content: { role: 'model', parts: [{ text: 'ok' }] }, finishReason: 'STOP' }],
  usageMetadata: { promptTokenCount: 100, cachedContentTokenCount: 60, candidatesTokenCount: 15, thoughtsTokenCount: 5, totalTokenCount: 120 },
};
const CHAT = {
  whole: { choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }], ...OPENAI },
  events: [{ choices: [{ index: 0, delta: { content: 'ok' }, finish_reason: null }] }, { choices: [{ index: 0, delta: {}, finish_reason: 'stop' }] }, { choices: [], ...OPENAI }],
};
const ANSWERS: Record<Way, { whole: object; events: object[] }> = {
  'OpenAI chat': CHAT,
  'AI SDK': CHAT,
  'OpenAI Responses': {
    whole: RESPONSES,
    events: [{ type: 'response.output_text.delta', output_index: 0, content_index: 0, delta: 'ok' }, { type: 'response.completed', response: RESPONSES }],
  },
  Claude: {
    whole: { type: 'message', role: 'assistant', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: CLAUDE },
    events: [
      { type: 'message_start', message: { usage: { ...CLAUDE, output_tokens: 1 } } },
      { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'ok' } },
      { type: 'message_delta', delta: { stop_reason: 'end_turn' }, usage: { output_tokens: 20, output_tokens_details: { thinking_tokens: 5 } } },
      { type: 'message_stop' },
    ],
  },
  Gemini: { whole: GEMINI, events: [GEMINI] },
};

/** The client below an agent on `way`, where the counts can be read. It is sent `ANSWERS`. */
function clientOn(way: Way): LLMProvider {
  const { whole, events } = ANSWERS[way];
  const fetch: typeof globalThis.fetch = async (url, init) => (/"stream":true/.test(String(init?.body)) || /streamGenerate/.test(String(url))
    ? new Response(events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join(''), { headers: { 'content-type': 'text/event-stream' } })
    : new Response(JSON.stringify(whole), { headers: { 'content-type': 'application/json' } }));
  const model = MODELS[way].split('/').pop()!;
  const config = { apiKey: 'k', fetch };
  if (way === 'AI SDK') return new AISDKModelProvider(createOpenAI(config).chat(model) as any);
  if (way === 'Claude') return new AnthropicProvider(model, config);
  if (way === 'Gemini') return new GoogleProvider(model, config);
  return new OpenAIProvider(model, { ...config, ...(way === 'OpenAI Responses' ? { api: 'responses' } : {}) });
}

const PERSON = {
  type: 'object',
  properties: {
    name: { type: 'string' },
    age: { type: 'integer', minimum: 0, maximum: 150 },
    address: { type: 'object', properties: { city: { type: 'string' }, zip: { type: 'string' } }, required: ['city'] },
    nick: { type: 'string' },
  },
  required: ['name', 'address'],
};
const TREE = {
  type: 'object',
  properties: { value: { type: 'string' }, children: { type: 'array', items: { $ref: '#' } } },
  required: ['value'],
};

/** Refuses a schema as the provider's API does (25 December 2026). */
function refusal({ protocol, body }: RecordedRequest): ScriptedReply | undefined {
  const no = (message: string): ScriptedReply => ({ status: 400, error: { type: 'invalid_request_error', message } });
  const format = protocol === 'openai' ? body.response_format?.json_schema : protocol === 'responses' ? body.text?.format : undefined;
  const all = (schema: any): any[] => (!schema || typeof schema !== 'object' ? [] : [schema, ...Object.values(schema).flatMap(all)]);
  if (format?.strict) {
    for (const each of all(format.schema)) {
      if (each.type !== 'object') continue;
      if (each.additionalProperties !== false) return no("'additionalProperties' is required to be supplied and to be false.");
      if (Object.keys(each.properties ?? {}).some((name) => !each.required?.includes(name))) return no("'required' is required to include every key in properties.");
    }
  }
  if (protocol === 'anthropic' && body.output_config?.format) {
    const { schema } = body.output_config.format;
    const text = JSON.stringify(schema);
    if (/"\$ref":"#"/.test(text)) return no('Recursive schemas are not supported.');
    if (/"(minimum|maximum|oneOf|not)":/.test(text)) return no('This keyword is not supported.');
    if (all(schema).some((each) => each.type === 'object' && each.additionalProperties !== false)) return no("'additionalProperties' must be explicitly set to false.");
  }
  return undefined;
}

async function structured(way: Way, schema: unknown, answer: unknown): Promise<void> {
  server.setScript((request) => refusal(request) ?? { text: JSON.stringify(answer) });
  const given = await agentOn(way, {}, { outputSchema: schema }).chat('Who?');
  expect(typeof given === 'string' ? JSON.parse(given) : given).toEqual(answer);
  expect(server.requests).toHaveLength(1);
  // The model was told what to write.
  const names = Object.keys((answer as object));
  for (const name of names) expect(last().rawBody).toContain(name);
}

const table: Record<string, Row> = {
  'tool choice: some tool': {
    async works(way) {
      server.setScript((_request, index) => (index % 2 ? { text: 'ok' } : { tools: [{ name: 'ping' }] }));
      await agentOn(way, {}, withPing).chat('q', undefined, undefined, { toolChoice: 'required' });
      expect(field(server.requests[0], 'toolConfig.functionCallingConfig.mode', 'tool_choice.type', 'tool_choice')).toMatch(/^(required|any)$/i);
    },
  },
  'tool choice: this tool': {
    async works(way) {
      server.setScript((_request, index) => (index % 2 ? { text: 'ok' } : { tools: [{ name: 'ping' }] }));
      await agentOn(way, {}, withPing).chat('q', undefined, undefined, { toolChoice: 'ping' });
      expect(field(server.requests[0], 'toolConfig.functionCallingConfig.allowedFunctionNames.0', 'tool_choice.function.name', 'tool_choice.name')).toBe('ping');
    },
  },
  'own fetch': {
    async works(way) {
      let used = 0;
      const own: typeof fetch = (...args) => { used++; return fetch(...args); };
      await agentOn(way, {}, { fetch: own }).chat('q');
      expect(used).toBe(1);
    },
    says: { 'AI SDK': /fetch.*Give it to the object: createOpenAI\(\{ fetch \}\)/ },
  },
  'max tokens': {
    async works(way) {
      await agentOn(way, { maxTokens: 321 }).chat('q');
      expect(field(last(), 'max_tokens', 'max_completion_tokens', 'max_output_tokens', 'generationConfig.maxOutputTokens')).toBe(321);
    },
  },
  seed: {
    async works(way) {
      await agentOn(way, { seed: 7 }).chat('q');
      expect(field(last(), 'seed', 'generationConfig.seed')).toBe(7);
    },
    says: { 'OpenAI Responses': /seed/, Claude: /seed.*Claude has no such setting/ },
  },
  'stop words': {
    async works(way) {
      await agentOn(way, { stopPhrases: ['END'] }).chat('q');
      expect(field(last(), 'stop', 'stop_sequences', 'generationConfig.stopSequences')).toEqual(['END']);
    },
    says: { 'OpenAI Responses': /stop/ },
  },
  'thinking kept between tool rounds': {
    async works(way) {
      const thought = { type: 'thinking', thinking: 'Hm.', signature: 'sig-1' };
      const replies: Record<string, unknown> = {
        // OpenAI's own chat keeps its thoughts to itself. Servers like DeepSeek's give them, and want them back.
        openai: { choices: [{ index: 0, message: { role: 'assistant', content: null, reasoning_content: 'sig-1', tool_calls: [{ id: 'c', ...ping, function: { name: 'ping', arguments: '{}' } }] }, finish_reason: 'tool_calls' }] },
        responses: { id: 'r', status: 'completed', output: [
          { type: 'reasoning', id: 'rs', summary: [], encrypted_content: 'sig-1' }, { type: 'function_call', id: 'f', call_id: 'c', name: 'ping', arguments: '{}', status: 'completed' }] },
        anthropic: { type: 'message', role: 'assistant', content: [thought, { type: 'tool_use', id: 'c', name: 'ping', input: {} }], stop_reason: 'tool_use', usage: { input_tokens: 1, output_tokens: 1 } },
        gemini: { candidates: [{ content: { role: 'model', parts: [{ functionCall: { name: 'ping', args: {} }, thoughtSignature: 'sig-1' }] }, finishReason: 'STOP' }] },
      };
      server.setScript(({ protocol }, index) => (index ? { text: 'ok' } : { body: replies[protocol] }));
      // Claude 5 thinks without being asked.
      const model = way === 'Claude' ? { model: 'anthropic/claude-opus-5-6' } : {};
      await agentOn(way, model, withPing, claudeObject('claude-opus-5-6')).chat('q');
      expect(server.requests).toHaveLength(2);
      expect(last().rawBody).toContain('sig-1');
    },
  },
  'prompt caching': {
    async works(way) {
      const model = way === 'AI SDK' ? claudeObject('claude-opus-4-8') : undefined;
      await agentOn(way, { promptCaching: true }, {}, model).chat('q');
      // OpenAI and Gemini cache by themselves; Claude has to be asked.
      if (last().protocol === 'anthropic') expect(last().body.cache_control).toEqual({ type: 'ephemeral' });
      expect(notices).toEqual([]);
    },
  },
  'fallback models': {
    async works(way) {
      const other = way === 'Claude' ? 'anthropic/claude-haiku-5-5' : way === 'Gemini' ? 'google/gemini-3.8-flash' : 'gpt-4.1-mini';
      server.setScript(({ rawBody, path }) => (`${path}${rawBody}`.includes(other.split('/').pop()!) ? { text: 'from the other' } : { status: 404 }));
      // A model object has its key inside; the other model needs its own.
      const key = way === 'AI SDK' ? { apiKey: 'k', baseURL: server.url } : {};
      expect(await agentOn(way, { fallbackModels: [other] }, key).chat('q')).toBe('from the other');
    },
  },
  'retry with Retry-After': {
    async works(way) {
      const soon: ScriptedReply = way === 'Gemini'
        ? { status: 429, body: { error: { code: 429, status: 'RESOURCE_EXHAUSTED', message: 'Quota', details: [{ '@type': 'type.googleapis.com/google.rpc.RetryInfo', retryDelay: '0.023s' }] } } }
        : { status: 429, headers: { 'retry-after': '0.023' } };
      server.setScript([soon, { text: 'ok' }]);
      const timers = jest.spyOn(global, 'setTimeout');
      expect(await agentOn(way).chat('q')).toBe('ok');
      expect(server.requests).toHaveLength(2);
      // The wait that was set, not the time that passed. Unasked, it is between 375 and 500 ms.
      expect(timers.mock.calls.map(([, ms]) => ms)).toContain(23);
    },
  },
  cancel: {
    async works(way) {
      server.setScript(() => ({ hang: true }));
      const before = server.aborted;
      const stop = new AbortController();
      const answer = agentOn(way).chat('q', undefined, stop.signal);
      await server.waitForRequests(1);
      stop.abort();
      await expect(answer).rejects.toMatchObject({ name: 'AbortError' });
      await server.waitForAborts(before + 1);
    },
  },
  pictures: {
    async works(way) {
      await agentOn(way).chat('What is this?', undefined, undefined, { attachments: [`data:image/png;base64,${PNG}`] });
      expect(last().rawBody).toContain(PNG);
      expect(last().rawBody).toMatch(/image\/png/);
    },
  },
  usage: {
    async works(way) {
      const messages = [{ role: 'user' as const, content: 'q' }];
      const counts = { promptTokens: 100, completionTokens: 20, totalTokens: 120, cachedTokens: 60, reasoningTokens: 5 };
      expect((await clientOn(way).generateText({ messages })).usage).toEqual(counts);
      let streamed: unknown;
      for await (const chunk of await clientOn(way).streamText({ messages })) streamed = chunk.usage ?? streamed;
      expect(streamed).toEqual(counts);
    },
  },
  cost: {
    async works(way) {
      server.setScript(() => ({ text: 'ok', usage: { prompt: 1000, completion: 100 } }));
      for (const stream of [false, true]) {
        const agent = agentOn(way, {}, { stream });
        await agent.chat('q');
        expect(agent.costSummary).toMatchObject({ tokensIn: 1000, tokensOut: 100, llmCalls: 1 });
        expect(agent.costSummary.cost).toBeGreaterThan(0);
      }
    },
  },
  'structured answer: nested, with optional fields': {
    works: (way) => structured(way, PERSON, { name: 'Ada', address: { city: 'London' } }),
  },
  'structured answer: recursive': {
    works: (way) => structured(way, TREE, { value: 'a', children: [{ value: 'b' }] }),
  },
  'structured answer: zod, nested, optional and recursive': {
    async works(way) {
      const node: z.ZodType = z.object({ value: z.string(), size: z.number().min(1).optional(), next: z.lazy(() => node).optional() });
      await structured(way, z.object({ head: node, tag: z.enum(['x', 'y']).optional() }), { head: { value: 'a', next: { value: 'b' } } });
    },
  },
};

describe.each(Object.entries(table))('%s', (_option, { works, says = {} }) => {
  it.each(WAYS)('%s', async (way) => {
    const no = says[way];
    if (!no) return void await works(way);
    await works(way).catch(() => undefined);
    expect(notices.join('\n')).toMatch(no);
  });
});

// ------------------------------------------------- what one provider does its own way

it.each(['the client', 'the AI SDK'])('a Claude that cannot be forced to call a tool is asked to, by %s', async (through) => {
  server.setScript((_request, index) => (index % 2 ? { text: 'ok' } : { tools: [{ name: 'ping' }] }));
  const agent = through === 'the client'
    ? agentOn('Claude', { model: 'anthropic/claude-opus-5-6' }, withPing) : agentOn('AI SDK', {}, withPing, claudeObject('claude-opus-5-6'));
  await agent.chat('q', undefined, undefined, { toolChoice: 'ping' });
  const { tool_choice: choice = { type: 'auto' }, system } = server.requests[0].body;
  expect(choice.type).toBe('auto');
  expect(JSON.stringify(system)).toContain('Call the `ping` tool');
});

it('Claude 5 gets its thoughts back from a stream too', async () => {
  const events = [
    { type: 'message_start', message: { usage: { input_tokens: 1, output_tokens: 1 } } },
    { type: 'content_block_start', index: 0, content_block: { type: 'thinking', thinking: '', signature: '' } },
    { type: 'content_block_delta', index: 0, delta: { type: 'thinking_delta', thinking: 'Hm.' } },
    { type: 'content_block_delta', index: 0, delta: { type: 'signature_delta', signature: 'sig-1' } },
    { type: 'content_block_stop', index: 0 },
    { type: 'content_block_start', index: 1, content_block: { type: 'tool_use', id: 'c', name: 'ping', input: {} } },
    { type: 'content_block_stop', index: 1 },
    { type: 'message_delta', delta: { stop_reason: 'tool_use' }, usage: { output_tokens: 9 } },
    { type: 'message_stop' },
  ];
  const own: typeof fetch = async (...args) => (server.requests.length ? fetch(...args)
    : fetch(...args).then(() => new Response(events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join(''))));
  await agentOn('Claude', { model: 'anthropic/claude-opus-5-6' }, { ...withPing, stream: true, fetch: own }).chat('q');
  expect(last().body.messages[1].content[0]).toEqual({ type: 'thinking', thinking: 'Hm.', signature: 'sig-1' });
});

it('what comes from the cache costs less', async () => {
  const cost = async (usage: object) => {
    server.setScript(() => ({ body: { type: 'message', role: 'assistant', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { output_tokens: 0, ...usage } } }));
    const agent = agentOn('Claude');
    await agent.chat('q');
    expect(agent.costSummary.tokensIn).toBe(1000);
    return agent.costSummary.cost;
  };
  const plain = await cost({ input_tokens: 1000 });
  expect(await cost({ input_tokens: 0, cache_read_input_tokens: 1000 })).toBeCloseTo(plain * 0.1, 8);
  expect(await cost({ input_tokens: 0, cache_creation_input_tokens: 1000 })).toBeCloseTo(plain * 1.25, 8);
});
