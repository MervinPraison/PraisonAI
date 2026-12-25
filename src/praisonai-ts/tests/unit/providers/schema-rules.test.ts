/** The schema of a structured answer, as each provider gets it. */
import { startModelServer, type ModelServer, type RecordedRequest } from '../../helpers/http-model-server';
import { createAnthropic } from '@ai-sdk/anthropic';
import { AnthropicProvider, GoogleProvider, OpenAIProvider } from '../../../src/llm/providers';
import { AISDKModelProvider } from '../../../src/llm/providers/ai-sdk/model-object';
import { fitsStrictMode, schemaFor } from '../../../src/llm/providers/schema-rules';
import type { LLMProvider } from '../../../src/llm/providers/types';

const messages = [{ role: 'user' as const, content: 'q' }];
const closed = { type: 'object', properties: { a: { type: 'string' } }, required: ['a'], additionalProperties: false };
const open = { type: 'object', properties: { a: { type: 'string' }, n: { type: 'number', minimum: 1 } }, required: ['a'] };
const tree = { type: 'object', properties: { a: { type: 'string' }, next: { $ref: '#' } }, required: ['a'] };
const record = { type: 'object', properties: { a: { type: 'object', additionalProperties: { type: 'string' } } }, required: ['a'] };

let server: ModelServer;
beforeAll(async () => { server = await startModelServer(); });
afterAll(() => server.close());
beforeEach(() => {
  server.requests.length = 0;
  server.setScript(() => ({ text: '{"a":"x"}' }));
});

const openai = () => new OpenAIProvider('gpt-4o-mini', { apiKey: 'k', baseUrl: server.url });
const claude = (model = 'claude-opus-4-8') => new AnthropicProvider(model, { apiKey: 'k', baseUrl: server.origin });
const gemini = () => new GoogleProvider('gemini-3.5-flash', { apiKey: 'k', baseUrl: server.geminiUrl });
const claudeObject = () => new AISDKModelProvider(createAnthropic({ apiKey: 'k', baseURL: server.url })('claude-opus-4-8') as any);

async function sent(client: LLMProvider, schema: object): Promise<any> {
  expect((await client.generateObject({ messages, schema })).object).toEqual({ a: 'x' });
  return server.requests[server.requests.length - 1].body;
}

it('OpenAI is strict only with a schema that it takes so', async () => {
  expect((await sent(openai(), closed)).response_format.json_schema.strict).toBe(true);
  // Refused before: "'required' is required to include every key in properties".
  expect((await sent(openai(), open)).response_format.json_schema).toMatchObject({ strict: false, schema: open });
  for (const schema of [open, record, { ...closed, properties: { a: { oneOf: [closed] } } }, { type: 'array', items: closed },
    { ...closed, properties: { a: { type: 'string', format: 'uri' } } }, { ...closed, properties: { a: { type: 'string', default: 'x' } } }]) expect(fitsStrictMode(schema)).toBe(false);
});

it('Claude gets a closed schema without limits, and the whole one in words', async () => {
  const body = await sent(claude(), open);
  expect(body.output_config.format).toEqual({
    type: 'json_schema',
    schema: { type: 'object', properties: { a: { type: 'string' }, n: { type: 'number' } }, required: ['a'], additionalProperties: false },
  });
  expect(body.system).toContain('"minimum": 1');
  // Not asked again for the same with an effort.
  await claude().generateObject({ messages, schema: open, reasoningEffort: 'low' });
  expect(server.requests[1].body.output_config).toMatchObject({ effort: 'low', format: { type: 'json_schema' } });
});

it.each([['a schema within itself', tree], ['a record', record], ['a field of any type', { type: 'object', properties: { a: {} } }]])(
  'Claude gets %s in words only', async (_name, schema) => {
    const body = await sent(claude(), schema);
    expect(body).not.toHaveProperty('output_config');
    expect(body.system).toContain('matching this schema');
  });

it('Claude before 4.5, and a model of another name, get the schema in words only', async () => {
  for (const model of ['claude-sonnet-4-0', 'my-proxy']) expect(await sent(claude(model), closed)).not.toHaveProperty('output_config');
});

it('Claude finds a definition within itself, and takes one that is used twice', () => {
  const definitions = { city: closed, list: { type: 'object', properties: { next: { $ref: '#/definitions/list' } } } };
  const using = (...names: string[]) => ({ type: 'object', definitions, properties: Object.fromEntries(names.map((name, i) => [`f${i}`, { $ref: `#/definitions/${name}` }])) });
  expect(schemaFor('claude', { ...using('city', 'city'), definitions: { city: closed } })).toBeDefined();
  expect(schemaFor('claude', using('list'))).toBeUndefined();
  expect(schemaFor('gemini', using('list'))).toBeDefined();
});

it('Gemini gets the schema, also one within itself', async () => {
  expect((await sent(gemini(), tree)).generationConfig).toMatchObject({ responseMimeType: 'application/json', responseJsonSchema: tree });
  expect((await sent(gemini(), open)).generationConfig.responseJsonSchema).toEqual(open);
});

it('your own schema stays as it was', async () => {
  const before = JSON.stringify([open, tree]);
  await sent(claude(), open);
  await sent(gemini(), tree);
  expect(JSON.stringify([open, tree])).toBe(before);
});

const hasSchema = ({ body }: RecordedRequest) => Boolean(body.output_config?.format ?? body.generationConfig?.responseJsonSchema);
it.each([['Claude', claude], ['Gemini', gemini]] as const)('%s is asked again without the schema when it refuses it', async (_name, client) => {
  server.setScript((request) => (hasSchema(request) ? { status: 400, error: { message: 'Schema is too complex.' } } : { text: '{"a":"x"}' }));
  await sent(client(), closed);
  expect(server.requests.map(hasSchema)).toEqual([true, false]);
});

it.each([['Claude', claude], ['Gemini', gemini]] as const)('%s is asked again only when the refusal can be about the schema', async (_name, client) => {
  const requests = async (status: number, message?: string) => {
    server.requests.length = 0;
    server.setScript(() => ({ status, error: message ? { message } : undefined, ...(message === '' ? { body: {} } : {}) }));
    await expect(client().generateObject({ messages, schema: closed })).rejects.toMatchObject({ status });
    return server.requests.length;
  };
  expect(await requests(401)).toBe(1);
  for (const other of ['messages.0.content.0.image.source: Could not process image', 'max_tokens: 900000 > 128000, which is the maximum', 'temperature: may only be set to 1',
    'This model does not support the effort parameter.', 'Unable to submit request because Thinking_config.thinking_level is not supported.']) {
    expect([other, await requests(400, other)]).toEqual([other, 1]);
  }
  for (const schema of ['output_config.format: Extra inputs are not permitted', 'The compiled grammar is too large.', 'structured outputs are not supported by this model',
    'Request contains an invalid argument.', 'Invalid JSON payload received. Unknown name "responseJsonSchema" at \'generation_config\'', '']) {
    expect([schema, await requests(400, schema)]).toEqual([schema, 2]);
  }
});

it('Claude gets a choice beside other rules in words only', () => {
  const choice = { anyOf: [closed, { ...closed, title: 'B' }] };
  expect(schemaFor('claude', { type: 'object', properties: { a: { description: 'One of two', ...choice } } })).toBeDefined();
  expect(schemaFor('claude', { type: 'object', properties: { a: { ...closed, ...choice } } })).toBeUndefined();
});

it('a Claude model object of the AI SDK gets only what Claude takes', async () => {
  expect((await sent(claudeObject(), open)).output_config.format.schema).toMatchObject({ additionalProperties: false });
  expect(JSON.stringify(await sent(claudeObject(), tree))).not.toMatch(/"format":\{"type":"json_schema"/);
});

it('reads a definition once, however often it is used', () => {
  const $defs: Record<string, any> = { D0: { type: 'object', properties: {}, additionalProperties: false } };
  let reads = 0;
  for (let i = 1; i <= 16; i++) {
    const last = { $ref: `#/$defs/D${i - 1}` };
    const properties = { a: last, b: last };
    $defs[`D${i}`] = { type: 'object', additionalProperties: false, get properties() { reads++; return properties; } };
  }
  const schema = { type: 'object', properties: { a: { $ref: '#/$defs/D16' } }, additionalProperties: false, $defs };
  expect(schemaFor('claude', schema)).toMatchObject({ type: 'object' });
  expect(reads).toBeLessThan(500);
  $defs.D0 = { type: 'object', properties: { back: { $ref: '#/$defs/D16' } }, additionalProperties: false };
  expect(schemaFor('claude', schema)).toBeUndefined();
});
