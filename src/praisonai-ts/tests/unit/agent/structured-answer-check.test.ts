import { startModelServer, type ModelScript, type ModelServer } from '../../helpers/http-model-server';
import { processorTime } from '../../helpers/wait';
import { z } from 'zod';
import { z as z4 } from 'zod/v4';
import { Agent, AgentTeam, Task } from '../../../src/index';
import { checkAnswer } from '../../../src/schema/check-answer';

let server: ModelServer;
afterEach(async () => { await server?.close(); });
const serve = async (script: ModelScript) => (server = await startModelServer(script));
const agent = (config: Record<string, unknown> = {}) =>
  new Agent({ instructions: 'Help.', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, verbose: false, stream: false, ...config } as any);

const city = { type: 'object', properties: { city: { type: 'string' }, people: { type: 'integer' } }, required: ['city'], additionalProperties: false };
const zodCity = z.object({ city: z.string(), people: z.number().optional() });

describe('an answer that must fit a schema', () => {
  it.each([
    ['outputSchema', { outputSchema: city }, {}],
    ['outputSchema (zod)', { outputSchema: zodCity }, {}],
    ['outputJson', {}, { outputJson: city }],
    ['outputPydantic', {}, { outputPydantic: zodCity }],
  ])('is rejected with the reason when it does not (%s)', async (_, config, options) => {
    await serve(() => ({ text: '{"city":5}' }));
    const a = agent(config);
    await expect(a.chat('where', undefined, undefined, options as any)).rejects.toMatchObject({
      code: 'INVALID_OUTPUT', partialText: '{"city":5}', message: expect.stringContaining('city'),
    });
    expect(server.requests).toHaveLength(1);
    expect(a.getHistory()).toEqual([]);
  });

  it('is given back as it is when it fits, and without its code fence', async () => {
    await serve([{ text: '{ "city": "Paris" }' }, { text: 'Here:\n```json\n{"city":"Rome"}\n```' }]);
    const a = agent({ outputSchema: city });
    expect(await a.chat('one')).toBe('{ "city": "Paris" }');
    expect(await a.chat('two')).toBe('{"city":"Rome"}');
  });

  it('is asked for again within maxGuardrailRetries', async () => {
    await serve([{ text: '{"town":"Paris"}' }, { text: '{"city":"Paris"}' }]);
    const a = agent({ outputSchema: city, maxGuardrailRetries: 1 });
    expect(await a.chat('where')).toBe('{"city":"Paris"}');
    expect(JSON.stringify(server.requests[1].messages)).toMatch(/rejected: .*city/);
  });

  it('is reported as cut off, not as wrong, when the length limit ended it', async () => {
    await serve(() => ({ text: '{"city":"Par', finish: 'length' }));
    await expect(agent({ outputSchema: city }).chat('where')).rejects.toMatchObject({ code: expect.not.stringMatching('INVALID_OUTPUT') });
  });

  it('is checked after tools ran', async () => {
    await serve([{ tools: [{ name: 'look', args: {} }] }, { text: 'It is Paris.' }, { text: 'Paris' }]);
    await expect(agent({ outputSchema: city, tools: [function look() { return 'Paris'; }] }).chat('where')).rejects.toMatchObject({ code: 'INVALID_OUTPUT' });
  });
});

describe('a schema for a single string', () => {
  const word = { type: 'string', minLength: 3 };

  it('keeps the whole text when JSON is only a part of it', async () => {
    expect(await checkAnswer(z.union([z.string(), z.array(z.number())]), 'see [1]', true)).toEqual({ text: 'see [1]', value: 'see [1]' });
    expect(await checkAnswer(z.string(), 'Use ```"abc"``` here', true)).toEqual({ text: 'Use ```"abc"``` here', value: 'Use ```"abc"``` here' });
    expect(await checkAnswer(z.string(), '', true)).toEqual({ text: '', value: '' });
  });

  it.each(['123', 'true', 'null', 'see [1]', '{"a":1}', 'Paris'])('takes %s when the provider has decoded it', async (text) => {
    expect(await checkAnswer(word, text, true)).toEqual({ text, value: text });
    const a = new Agent({ instructions: 'Help.', llm: 'anthropic/claude-sonnet-4-5', verbose: false, stream: false, outputSchema: word } as any);
    jest.spyOn(a as any, 'getBackend').mockResolvedValue({ generateObject: async () => ({ object: text }) } as any);
    expect(await a.chat('one word')).toBe(text);
  });

  it('still refuses what the model itself wrote as another type, and what is too short', async () => {
    expect(await checkAnswer(word, '123')).toHaveProperty('problem');
    expect(await checkAnswer(word, '12', true)).toHaveProperty('problem');
    expect(await checkAnswer(city, 'Paris', true)).toHaveProperty('problem');
  });
});

describe('on Claude and Gemini, whose built-in clients do not check the answer', () => {
  const providers = ['anthropic/claude-sonnet-4-5', 'google/gemini-2.5-flash'];
  const list = z.array(z.object({ n: z.number() }));

  it.each(providers)('%s: a zod schema is checked, and prose or a wrong answer goes back to the model', async (llm) => {
    await serve([{ text: '{"city":5}' }, { text: 'Sorry.' }, { text: '{"city":"Paris"}' }]);
    expect(await agent({ llm, outputSchema: zodCity, maxGuardrailRetries: 2 }).chat('where')).toBe('{"city":"Paris"}');
    expect(server.requests).toHaveLength(3);
  });

  it.each(providers)('%s: prose is reported with the answer', async (llm) => {
    await serve(() => ({ text: 'Sorry.' }));
    await expect(agent({ llm, outputSchema: city }).chat('where')).rejects.toMatchObject({ code: 'INVALID_OUTPUT', partialText: 'Sorry.' });
  });

  it.each(providers)('%s: a list is not cut down to its first object', async (llm) => {
    await serve([{ text: '[{"n":1},{"n":2}]' }, { text: '```json\n[{"n":1}]\n```' }]);
    const a = agent({ llm, outputSchema: list });
    expect(await a.chat('one')).toBe('[{"n":1},{"n":2}]');
    expect(await a.chat('two')).toBe('[{"n":1}]');
  });
});

describe('outputPydantic of a call and the schemas of a task', () => {
  const node = { type: 'object', properties: { v: { type: 'number' }, next: { $ref: '#/$defs/node' } }, required: ['v'] };
  /** ArkType schemas are functions. */
  const callable = Object.assign(() => undefined, {
    '~standard': {
      version: 1, vendor: 'arktype',
      validate: (value: any) => (typeof value?.v === 'number' ? { value } : { issues: [{ message: 'must be a number', path: ['v'] }] }),
      jsonSchema: { input: () => node },
    },
  });

  it.each<[string, any]>([['a $ref at the top', { $ref: '#/$defs/node', $defs: { node } }], ['a schema that is a function', callable]])(
    'are used with %s', async (_, schema) => {
      await serve(() => ({ text: '{"v":"x"}' }));
      await expect(agent().chat('q', undefined, undefined, { outputPydantic: schema })).rejects.toMatchObject({ code: 'INVALID_OUTPUT' });
      const a = agent();
      const team = new AgentTeam({ agents: [a], tasks: [new Task({ name: 't', description: 'd', agent: a, outputJson: schema, maxRetries: 0 })], verbose: false } as any);
      await expect(team.start()).rejects.toMatchObject({ code: 'INVALID_OUTPUT' });
      expect(server.requests.map((request) => !!request.body.response_format)).toEqual([true, true]);
    });
});

describe('checkAnswer', () => {
  it('takes what JSON cannot hold in the form the model was asked for', async () => {
    const schema = z.object({ day: z.date(), id: z.bigint(), tags: z.set(z.string()), n: z.number() });
    const answer = '{"day":"2026-01-02T00:00:00Z","id":12,"tags":["a"],"n":1}';
    expect(await checkAnswer(schema, answer)).toEqual({
      text: answer, value: { day: new Date('2026-01-02T00:00:00Z'), id: 12n, tags: new Set(['a']), n: 1 },
    });
    // The answer is given back as it is, so a number has to be one.
    expect(await checkAnswer(schema, answer.replace('"n":1', '"n":"1"'))).toEqual({ problem: expect.stringMatching(/^n: /) });
    expect(await checkAnswer(schema, answer.replace('2026', 'x'))).toEqual({ problem: expect.stringMatching(/^day: /) });
  });

  const problem = async (schema: any, value: unknown) => {
    const checked = await checkAnswer(schema, JSON.stringify(value));
    return 'problem' in checked ? checked.problem : undefined;
  };

  it.each([
    [{ type: 'integer' }, 1, 1.5],
    [{ type: ['string', 'null'] }, null, 1],
    [{ type: 'string', nullable: true }, null, 1],
    [{ enum: ['a', 'b'] }, 'a', 'c'],
    [{ const: { a: 1, b: 2 } }, { b: 2, a: 1 }, { a: 2, b: 2 }],
    [{ type: 'number', minimum: 1, maximum: 3 }, 3, 4],
    [{ type: 'number', minimum: 1, exclusiveMinimum: true }, 2, 1],
    [{ type: 'number', minimum: 1, exclusiveMinimum: false }, 1, 0],
    [{ type: 'number', exclusiveMaximum: 3 }, 2, 3],
    [{ type: 'string', minLength: 2, maxLength: 2 }, '👍👍', '👍'],
    [{ type: 'string', pattern: '^a' }, 'ab', 'b'],
    [{ type: 'array', items: { type: 'number' }, minItems: 1 }, [1], ['1']],
    [{ type: 'array', prefixItems: [{ type: 'string' }], items: { type: 'number' } }, ['a', 1], [1, 1]],
    [{ type: 'object', additionalProperties: { type: 'number' } }, { a: 1 }, { a: 'x' }],
    [{ anyOf: [{ type: 'string' }, { type: 'number' }] }, 1, true],
    [{ allOf: [{ required: ['a'] }, { required: ['b'] }] }, { a: 1, b: 1 }, { a: 1 }],
    [{ $defs: { n: { type: 'object', properties: { next: { $ref: '#/$defs/n' }, v: { type: 'number' } } } }, $ref: '#/$defs/n' }, { next: { v: 1 } }, { next: { v: 'x' } }],
    [{ type: 'object', required: ['toString'] }, { toString: 1 }, {}],
  ])('%j takes %j and not %j', async (schema, good, bad) => {
    expect(await problem(schema, good)).toBeUndefined();
    expect(await problem(schema, bad)).toEqual(expect.any(String));
  });

  it('leaves alone what it does not know', async () => {
    expect(await problem({ type: 'string', format: 'email' }, 'x')).toBeUndefined();
    expect(await problem({ type: 'string', pattern: '(?<bad' }, 'x')).toBeUndefined();
    expect(await problem({ type: 'date' }, 'x')).toBeUndefined();
  });

  it('says where the problem is', async () => {
    expect(await problem({ type: 'array', items: city }, [{ city: 'a' }, { city: 1 }])).toBe('1.city: expected string, received number');
  });
});

describe('an answer with more than its JSON', () => {
  const person = z.object({ name: z.string(), age: z.number() });
  const example = '{"name":"x","age":1}';
  const ada = '{"name":"Ada","age":36}';

  it.each([
    ['after a thought with braces', `<think>is {a} ok?</think>${ada}`],
    ['after a thought with a draft', `<think>maybe ${example}</think>\n${ada}`],
    ['after a thought that is only closed', `maybe ${example}</think>${ada}`],
    ['after an example', `Example: ${example}. Final: ${ada}`],
    ['in the second code fence', `\`\`\`python\nx={}\n\`\`\`\n\`\`\`json\n${ada}\n\`\`\``],
    ['before an object that does not fit', `${ada} (not {"name":"Bob"})`],
    ['before a note', `Use [1 or { "as is": ${ada} See [1] and [[2]].`.replace('{ "as is":', '{ like this:')],
    ['in a fence, before a sketch of the form', `\`\`\`json\n${ada}\n\`\`\`\nAs asked: {"name": ..., "age": ...}`],
  ])('is found %s', async (_, text) => {
    await serve(() => ({ text }));
    expect(await agent().chat('who', undefined, undefined, { output: person } as any)).toEqual({ name: 'Ada', age: 36 });
    expect(await agent({ llm: 'anthropic/claude-sonnet-4-5' }).chat('who', undefined, undefined, { output: person } as any)).toEqual({ name: 'Ada', age: 36 });
  });

  it.each([
    ['only in a thought', `<think>maybe ${example}</think>I do not know.`],
    ['only in a thought that never ends', `<think>maybe ${example} or`],
    ['only as an example, and the answer is broken', `Example: ${example}. Final: {"name":"Ada","age":36,}`],
    ['only as an example, and the answer is cut', `Example: ${example}. Final: {"name":"Ada`],
    ['only within an object that is broken', `{"name":"Bob","child":${example},}`],
    ['only within a list that is cut', `[${example}, {"name":"Ada`],
    ['nowhere', 'First {"a":1}, then {"name":"Ada"}'],
  ])('does not fit when JSON that would is %s', async (_, text) => {
    await serve(() => ({ text }));
    await expect(agent().chat('who', undefined, undefined, { output: person } as any)).rejects.toMatchObject({ code: 'INVALID_OUTPUT', partialText: text });
  });

  it('says what is wrong with the last one', async () => {
    expect(await checkAnswer(person, 'First {"a":1}, then {"name":"Ada"}')).toEqual({ problem: expect.stringMatching(/^age: /) });
  });

  it('keeps text for a schema of a string, and finds other values in a fence', async () => {
    expect(await checkAnswer(z.string(), 'From {"a":1} to {"b":2}')).toHaveProperty('value', 'From {"a":1} to {"b":2}');
    expect(await checkAnswer(z.number(), 'So:\n```json\n42\n```')).toEqual({ text: '42', value: 42 });
    expect(await checkAnswer(z.array(z.number()), 'Not [1, "a"] but [1, 2]')).toHaveProperty('value', [1, 2]);
  });

  it('reads a long text with many open braces in one go', async () => {
    expect(await processorTime(async () => {
      expect(await checkAnswer(person, `${'{ [ x '.repeat(100_000)} ${ada}`)).toHaveProperty('value', { name: 'Ada', age: 36 });
    })).toBeLessThan(5000);
  });
});

describe('oneOf', () => {
  const problem = async (schema: any, value: unknown) => {
    const checked = await checkAnswer(schema, JSON.stringify(value));
    return 'problem' in checked ? checked.problem : undefined;
  };
  const form = (properties: object, required: string[]) => ({ type: 'object', properties, required });
  const card = form({ card: { type: 'string' } }, ['card']);
  const iban = form({ iban: { type: 'string' } }, ['iban']);

  it('wants exactly one form', async () => {
    const pay = { type: 'object', properties: { by: { oneOf: [card, iban] } } };
    expect(await problem(pay, { by: { card: '1' } })).toBeUndefined();
    expect(await problem(pay, { by: { card: '1', iban: '2' } })).toBe('by: fits more than one of the forms of which it may be only one');
    expect(await problem({ anyOf: [card, iban] }, { card: '1', iban: '2' })).toBeUndefined();
    await serve(() => ({ text: '{"by":{"card":"1","iban":"2"}}' }));
    await expect(agent({ outputSchema: pay }).chat('q')).rejects.toMatchObject({ code: 'INVALID_OUTPUT' });
  });

  it('takes a discriminated union, also within itself', async () => {
    const node = { oneOf: ['a', 'b', 'c', 'd', 'e'].map((kind) => form({ kind: { const: kind }, left: { $ref: '#' }, right: { $ref: '#' } }, ['kind'])) };
    let tree: any = { kind: 'a' };
    for (let i = 0; i < 12; i++) tree = { kind: 'a', left: tree };
    expect(await problem(node, tree)).toBeUndefined();
    expect(await problem(node, { kind: 'x' })).toEqual(expect.any(String));
  });

  it.each([
    [{ oneOf: [{ type: 'string', format: 'date' }, { type: 'string', format: 'email' }] }, '2026-01-02'],
    [{ oneOf: [{ type: 'object', not: { required: ['b'] } }, { type: 'object', required: ['b'] }] }, { b: 1 }],
    [{ oneOf: [{ $ref: '#/$defs/a' }, card], $defs: { a: { type: 'object', minProperties: 2 } } }, { card: '1' }],
    [{ oneOf: [card, { ...card, title: 'other' }], discriminator: { propertyName: 'kind' } }, { card: '1' }],
  ])('leaves %j alone, where only a rule that is not checked tells the forms apart', async (schema, value) => {
    expect(await problem(schema, value)).toBeUndefined();
  });
});

describe('null for a field that may be left out', () => {
  const zod = z.object({ a: z.string(), b: z.string().optional() });
  const zodFour = z4.object({ a: z4.string(), b: z4.string().optional() });
  const json = { type: 'object', properties: { a: { type: 'string' }, b: { type: 'string' } }, required: ['a'] };
  const problemOf = async (schema: unknown, value: unknown) => ((await checkAnswer(schema, JSON.stringify(value))) as { problem?: string }).problem;

  it.each([['zod 3', zod], ['zod 4', zodFour], ['JSON Schema', json]])('is left out (%s)', async (_, schema: any) => {
    await serve(() => ({ text: '{"a":"x","b":null}' }));
    expect(await agent().run('q', { output: schema })).toEqual({ a: 'x' });
    const options = typeof schema.parse === 'function' ? { outputPydantic: schema } : { outputJson: schema };
    const text = await agent().chat('q', undefined, undefined, options as any);
    expect(text).toBe('{"a":"x"}');
    if (typeof schema.parse === 'function') expect(schema.parse(JSON.parse(text))).toEqual({ a: 'x' });
    expect(await problemOf(schema, { a: null, b: null })).toMatch(/^a: .*(received null|expected string)/);
    expect(await problemOf(schema, { a: 5 })).toEqual(expect.any(String));
  });

  it.each([z, z4] as any[])('is left out deep inside, and what may be null stays', async (zz: typeof z) => {
    const inner = zz.object({ id: zz.number(), note: zz.string().optional() });
    const schema = zz.object({
      list: zz.array(inner), one: zz.union([inner, zz.string()]), none: zz.string().nullable(), either: zz.number().nullish(),
      day: zz.date(), size: zz.string().default('M'),
    });
    const wrote = {
      list: [{ id: 1, note: null }, { id: 2, note: 'n' }], one: { id: 3, note: null }, none: null, either: null, day: '2026-01-02', size: null,
    };
    const checked: any = await checkAnswer(schema, JSON.stringify(wrote));
    expect(checked.problem).toBeUndefined();
    expect(checked.value).toEqual({
      list: [{ id: 1 }, { id: 2, note: 'n' }], one: { id: 3 }, none: null, either: null, day: new Date('2026-01-02'), size: 'M',
    });
    expect(JSON.parse(checked.text)).toEqual({ list: [{ id: 1 }, { id: 2, note: 'n' }], one: { id: 3 }, none: null, either: null, day: '2026-01-02' });
  });

  it('is an error in a list', async () => {
    expect(await problemOf(z.array(z.number()), [1, null])).toEqual(expect.any(String));
    expect(await problemOf(z.object({ a: z.array(z.number()) }), { a: [1, null] })).toContain('a.1');
  });
});

it('reflection asks for the improved answer in the schema, and keeps the first one when that is cut', async () => {
  const critique = (satisfactory: string) => ({ text: JSON.stringify({ reflection: 'make it Rome', satisfactory }) });
  for (const llm of ['gpt-4o-mini', 'anthropic/claude-sonnet-4-5']) {
    const ask = () => agent({ llm, reflection: { minIterations: 1, maxIterations: 2 } }).chat('where', undefined, undefined, { output: zodCity } as any);
    await serve([{ text: '{"city":"Paris"}' }, critique('no'), { text: '{"city":"Rome"}' }, critique('yes')]);
    expect(await ask()).toEqual({ city: 'Rome' });
    const formats = server.requests.map(({ body }) => JSON.stringify(body.response_format ?? body.output_config?.format));
    expect(formats[2]).toBe(formats[0]);
    expect(formats[2]).toContain('city');
    server.setScript([{ text: '{"city":"Paris"}' }, critique('no'), { text: '{"city":"Ro', finish: 'length' }, critique('yes')]);
    expect(await ask()).toEqual({ city: 'Paris' });
    await server.close();
  }
});
