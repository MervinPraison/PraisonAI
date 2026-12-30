/** A schema given as `output` of one call: the caller gets the checked value, everything else keeps the text. */
import { startModelServer, type ModelScript, type ModelServer } from '../../helpers/http-model-server';
import { createAnthropic } from '@ai-sdk/anthropic';
import { createGoogleGenerativeAI } from '@ai-sdk/google';
import { createOpenAI } from '@ai-sdk/openai';
import { jsonSchema } from 'ai';
import { z as z3 } from 'zod';
import { z as z4 } from 'zod/v4';
import { Agent, AgentTeam, Task, type AgentEvent } from '../../../src/index';
import { EnhancedAgent } from '../../../src/agent/enhanced';
import { runScopeOf, withRunScope } from '../../../src/agent/run-scope';
import { withTypedOutput } from '../../../src/agent/loop/typed-output';

let server: ModelServer;
beforeEach(async () => { server = await startModelServer(); });
afterEach(() => server.close());
const serve = (script: ModelScript) => server.setScript(script);
const agent = (config: Record<string, unknown> = {}) =>
  new Agent({ instructions: 'Extract.', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, verbose: false, ...config } as any);

const Person = z4.object({ name: z4.string(), age: z4.number(), tags: z4.array(z4.string()).default([]) });
const ADA = '{"name":"Ada Lovelace","age":36}';
const ada = { name: 'Ada Lovelace', age: 36, tags: [] };
const json = { type: 'object', properties: { name: { type: 'string' }, age: { type: 'integer' } }, required: ['name', 'age'] };
const wrong = { code: 'INVALID_OUTPUT', name: 'ModelAnswerError', partialText: '{"name":5}', message: expect.stringMatching(/does not fit the output schema: .*name/) };

async function eventsOf(events: AsyncIterable<AgentEvent>): Promise<AgentEvent[]> {
  const all: AgentEvent[] = [];
  for await (const event of events) all.push(event);
  return all;
}

type Seen = { name: string; age: number; seen: number };

/** An ArkType schema is a function. `seen` counts the runs of this one. */
function countedSchema() {
  let seen = 0;
  const validate = (value: any) => (typeof value?.age === 'number'
    ? { value: { ...value, seen: ++seen } }
    : { issues: [{ message: 'must be a number', path: ['age'] }] });
  const types = undefined as { input: object; output: Seen } | undefined;
  return Object.assign(() => undefined, { '~standard': { version: 1, vendor: 'arktype', validate, types, jsonSchema: { input: () => json } } });
}

describe.each<[string, () => Record<string, unknown>]>([
  ['the OpenAI path', () => ({})],
  ['Claude', () => ({ llm: 'anthropic/claude-sonnet-4-5' })],
  ['Gemini', () => ({ llm: 'google/gemini-2.5-flash' })],
  ['an AI SDK model of OpenAI', () => ({ llm: createOpenAI({ apiKey: 'dummy', baseURL: server.url }).chat('gpt-4o') })],
  ['an AI SDK model of Claude', () => ({ llm: createAnthropic({ apiKey: 'dummy', baseURL: server.url })('claude-x') })],
  ['an AI SDK model of Gemini', () => ({ llm: createGoogleGenerativeAI({ apiKey: 'dummy', baseURL: server.geminiUrl })('gemini-x') })],
])('on %s', (_, model) => {
  it.each([['zod 4', Person], ['zod 3', z3.object({ name: z3.string(), age: z3.number(), tags: z3.array(z3.string()).default([]) })]] as const)('gives the value of a %s schema', async (_version, schema) => {
    serve(() => ({ text: ADA }));
    const a = agent(model());
    const person = await a.start('Ada Lovelace, 36', { output: schema as typeof Person });
    expect(person.age + 1).toBe(37);
    expect(person).toEqual(ada);
    expect(await a.chat('again', { output: schema as typeof Person })).toEqual(ada);
    expect(JSON.stringify(server.requests[0].body)).toMatch(/"age\\*"/); // the model was given the schema
    expect(a.getResult()).toBe(ADA);
    expect(a.getHistory().map(({ content }) => content)).toEqual(['Ada Lovelace, 36', ADA, 'again', ADA]);
  });

  it('applies transforms, and makes the dates that the schema asks for', async () => {
    serve(() => ({ text: '{"born":"1815-12-10T00:00:00Z","size":"12"}' }));
    const schema = z4.object({ born: z4.date(), size: z4.string().transform(Number) });
    const answer = await agent(model()).start('x', { output: schema });
    expect(answer).toEqual({ born: new Date('1815-12-10T00:00:00Z'), size: 12 });
    expect(answer.born.getUTCFullYear()).toBe(1815);
  });

  it('sends a wrong answer back with the reason, then throws what outputJson throws', async () => {
    serve([{ text: '{"name":5}' }, { text: ADA }]);
    expect(await agent({ ...model(), maxGuardrailRetries: 1 }).start('x', { output: Person })).toEqual(ada);
    expect(JSON.stringify(server.requests[1].messages)).toMatch(/rejected: .*name/);
    serve(() => ({ text: '{"name":5}' }));
    const a = agent(model());
    await expect(a.start('x', { output: Person })).rejects.toMatchObject(wrong);
    await expect(a.chat('x', { output: json })).rejects.toMatchObject(wrong);
    expect(await a.chat('x', { output: Person, errorsAsNull: true })).toBeNull();
    expect(a.getHistory()).toEqual([]);
  });

  it('gives the value after tools ran, and in the finish event of a stream', async () => {
    const script = [{ text: 'Let me look.', tools: [{ name: 'look', args: { q: 'Ada' } }] }, { text: 'She is 36.' }, { text: ADA }];
    const look = ({ q }: { q: string }) => `${q} is 36`;
    serve(script);
    expect(await agent({ ...model(), tools: [look] }).start('x', { output: Person })).toEqual(ada);
    serve(script);
    const events = await eventsOf(agent({ ...model(), tools: [look] }).streamEvents('x', { output: Person }));
    expect(events[events.length - 1]).toEqual({ type: 'finish', text: ADA, output: ada });
    expect(events.map(({ type }) => type)).toEqual(expect.arrayContaining(['text', 'tool_call', 'tool_result']));
    expect(events.filter((event) => event.type === 'text' && !event.provisional)).toEqual([]);
  });
});

it('takes a plain JSON Schema and a schema that is a function, and runs the schema once', async () => {
  serve(() => ({ text: ADA }));
  const schema = countedSchema();
  expect(await agent().start<{ age: number }>('x', { output: json })).toEqual({ name: 'Ada Lovelace', age: 36 });
  expect(await agent({ tools: [() => 'x'], templates: { response: 'Answer: {response}.' } }).start('x', { output: schema })).toEqual({ ...JSON.parse(ADA), seen: 1 });
  expect(await agent({ reflection: false, runtime: true }).chat('x', { output: schema })).toHaveProperty('seen', 2);
  const [finish] = (await eventsOf(agent({ stream: false }).streamEvents('x', { output: schema }))).slice(-1);
  expect(finish).toMatchObject({ output: { seen: 3 } });
  serve([{ text: '1. look\n2. write' }, { text: 'She is 36.' }, { text: 'Written.' }, { text: ADA }]);
  expect(await agent({ planning: true, stream: false }).start('x', { output: schema })).toHaveProperty('seen', 4); // the steps are text
});

it('gives the value of a run of several turns', async () => {
  serve(() => ({ text: ADA }));
  const tools = [function look() { return 'x'; }];
  expect(await agent({ autonomy: { level: 'full_auto', maxIterations: 2 }, tools, stream: false }).start('x', { output: Person })).toEqual(ada);
});

it('gives the value of the answer that reflection has improved', async () => {
  serve([{ text: '{"name":"Ada","age":1}' }, { text: '{"reflection":"The age is wrong.","satisfactory":"no"}' }, { text: ADA }, { text: '{"reflection":"Good.","satisfactory":"yes"}' }]);
  const a = agent({ reflection: { minIterations: 1, maxIterations: 2 }, stream: false });
  const person = await a.start('x', { output: Person });
  expect(person).toEqual(ada);
  expect(a.getResult()).toBe(ADA);
});

it('gives the value of a schema that is no object', async () => {
  serve([{ text: '[1,2]' }, { text: '"Paris"' }, { text: '7' }]);
  const a = agent();
  expect(await a.start('x', { output: z4.array(z4.number()) })).toEqual([1, 2]);
  expect(await a.start('x', { output: z4.string() })).toBe('Paris');
  expect(await a.start('x', { output: { type: 'integer' } })).toBe(7);
});

describe('a schema that is no object, on a server that takes only objects', () => {
  /** OpenAI's rule: https://developers.openai.com/api/docs/guides/structured-outputs#supported-schemas */
  const strict = (answers: unknown[]): ModelScript => ({ body, messages }) => {
    const { schema } = body.response_format?.json_schema ?? body.text?.format ?? {};
    if (!schema) return { text: 'Let me see.' };
    if (schema.type !== 'object' || schema.anyOf) return { status: 400, error: { message: `Invalid schema for response_format 'response': schema must be a JSON Schema of 'type: "object"', got 'type: "${schema.type}"'.` } };
    expect(JSON.stringify(messages)).not.toContain('final_answer');
    return { text: JSON.stringify({ final_answer: answers.shift() }) };
  };
  const Fruit = z4.enum(['apple', 'pear']);
  const Either = z4.union([z4.object({ a: z4.string() }), z4.object({ b: z4.number() })]);

  it.each([{}, { api: 'responses' }])('gives the value, and shows nobody the wrapper (%j)', async (llm) => {
    serve(strict([['x', 'y'], 'pear', true, { b: 2 }]));
    const hooked: unknown[] = [];
    const a = agent({ llm: { model: 'gpt-4o-mini', ...llm }, hooks: { post_llm_call: ({ response }: any) => { hooked.push(response); } } });
    const events = await eventsOf(a.streamEvents('1', { output: z4.array(z4.string()) }));
    expect(events).toEqual([{ type: 'partial', partial: ['x', 'y'] }, { type: 'finish', text: '["x","y"]', output: ['x', 'y'] }]);
    expect(await a.start('2', { output: Fruit })).toBe('pear');
    expect(await a.chat('3', { output: z4.boolean() })).toBe(true);
    expect(await a.chat('4', { outputPydantic: Either })).toBe('{"b":2}');
    expect(a.getHistory().map(({ content }) => content)).toEqual(['1', '["x","y"]', '2', '"pear"', '3', 'true', '4', '{"b":2}']);
    expect(hooked).toEqual(['["x","y"]', '"pear"', 'true', '{"b":2}']);
  });

  it('also after tools, in stream(), in a task, and in an EnhancedAgent', async () => {
    serve(strict([['x'], ['y'], ['z'], ['w'], 'pear']));
    const output = z4.array(z4.string());
    expect(await agent({ tools: [function look() { return 'x'; }] }).start('x', { output })).toEqual(['x']);
    const pieces: string[] = [];
    for await (const piece of agent().stream('x', { output })) pieces.push(piece);
    expect(pieces).toEqual(['["y"]']);

    const task = new Task({ description: 'List them.', agent: agent(), output });
    const [result] = await new AgentTeam({ agents: [task.agent as any], tasks: [task], verbose: false } as any).start();
    expect(task.value).toEqual(['z']);
    expect(result).toBe('["z"]');

    const enhanced = new EnhancedAgent({ instructions: 'x', llm: 'openai/gpt-4o-mini', apiKey: 'test', baseURL: server.url, outputSchema: output } as any);
    const shown: string[] = [];
    expect(await enhanced.chat('x', { stream: true, onToken: (token) => shown.push(token) })).toMatchObject({ text: '["w"]', structured: ['w'] });
    expect(shown).toEqual(['["w"]']);
    expect(await enhanced.chat('x', { outputSchema: Fruit })).toMatchObject({ text: '"pear"', structured: 'pear' });
  });

  it('says what is wrong with the answer itself', async () => {
    serve(strict([['x', 1]]));
    await expect(agent().start('x', { output: z4.array(z4.string()) })).rejects.toMatchObject({ code: 'INVALID_OUTPUT', partialText: '["x",1]' });
  });
});

it('stream() yields the checked text in one piece', async () => {
  serve(() => ({ text: `Here:\n\`\`\`json\n${ADA}\n\`\`\`` }));
  const pieces: string[] = [];
  for await (const piece of agent().stream('x', { output: Person })) pieces.push(piece);
  expect(pieces).toEqual([ADA]);
});

it('takes the schema in the place of the last argument too', async () => {
  serve(() => ({ text: ADA }));
  const options = { output: Person } as any;
  expect(await agent().chat('x', undefined, undefined, options)).toEqual(ada);
  expect(await agent().start('x', undefined, undefined, undefined, undefined, options)).toEqual(ada);
});

it('keeps the scope of a run that is not part of the conversation', async () => {
  serve(() => ({ text: ADA }));
  const a = agent();
  expect(await a.chat('x', undefined, undefined, withRunScope({ output: Person } as any, {}))).toEqual(ada);
  expect(a.getHistory()).toEqual([]);
  expect(runScopeOf(withTypedOutput(withRunScope({ output: Person }, { branch: true })))).toEqual({ branch: true });
});

it('hooks, guardrails, memory and tokens see the text, and what they change is what the value is made of', async () => {
  serve(() => ({ text: ADA }));
  const seen: unknown[] = [];
  const guard = { name: 'hide', check: (text: string) => { seen.push(text); return { status: 'passed' as const, modifiedContent: text.replace('Ada Lovelace', '[name]') }; } };
  const a = agent({ guardrails: [guard], hooks: { agent_complete: (context: any) => { seen.push(context.response); return context; } } });
  const tokens: string[] = [];
  const person = await a.start('x', { output: Person });
  const hidden = ADA.replace('Ada Lovelace', '[name]');
  expect(seen).toEqual([ADA, hidden]);
  expect(person).toEqual({ ...ada, name: '[name]' });
  expect(a.getResult()).toBe(hidden);
  await a.start('x', undefined, (token) => tokens.push(token), undefined, undefined, { output: Person } as any);
  expect(tokens.every((token) => typeof token === 'string')).toBe(true);
});

it('throws, and keeps nothing, when a hook leaves an answer that does not fit', async () => {
  serve(() => ({ text: ADA }));
  const a = agent({ hooks: { agent_complete: (context: any) => ({ ...context, response: '{"name":5}' }) } });
  await expect(a.start('x', { output: Person })).rejects.toMatchObject(wrong);
  expect(a.getHistory()).toEqual([]);
  expect(a.lastStopReason).toBe('error');
});

it.each<[string, unknown, unknown]>([['"Paris"', z4.string(), 'Paris'], ['7', z4.number(), 7], [ADA, Person, ada]])(
  'a response template around %s does not get into the value, also from the cache', async (text, output, value) => {
    serve(() => ({ text }));
    const a = agent({ cache: true, templates: { response: '{note} {response}, see {response}. {"ok":true}' } });
    for (let i = 0; i < 2; i++) expect(await a.start('x', { output } as any)).toEqual(value);
    expect(a.getResult()).toBe(`{note} ${text}, see ${text}. {"ok":true}`);
    expect(server.requests).toHaveLength(1);
  });

describe('an answer that a guardrail has spoiled', () => {
  const spoil = (modifiedContent: string) => [{ name: 'spoil', check: () => ({ status: 'passed' as const, modifiedContent }) }];

  it('is neither remembered nor printed', async () => {
    serve(() => ({ text: ADA }));
    const printed = jest.spyOn(console, 'log').mockImplementation(() => undefined);
    try {
      const a = agent({ guardrails: spoil('{"name":5}'), memory: true, output: 'json' });
      await expect(a.start('x', { output: Person })).rejects.toMatchObject(wrong);
      expect(await a.getMemory()!.search('x')).toEqual([]);
      expect(printed.mock.calls.join('\n')).not.toContain('"event":"output"');
    } finally {
      printed.mockRestore();
    }
  });

  it('is checked within the time limit', async () => {
    serve(() => ({ text: '{"n":1}' }));
    let release = (_: boolean) => {};
    const held = new Promise<boolean>((resolve) => { release = resolve; });
    const schema = z4.object({ n: z4.number() }).refine(({ n }) => n === 1 || held);
    const run = agent({ guardrails: spoil('{"n":2}'), maxExecutionTime: 0.1 }).start('x', { output: schema });
    await expect(run).rejects.toMatchObject({ code: 'TIME_LIMIT' });
    release(true);
  });
});

it.each([
  ['beside the JSON', [], [{ text: `${ADA} <promise>DONE</promise>` }]],
  ['before the JSON is asked for', [function look() { return 'x'; }], [{ text: 'I looked. <promise>DONE</promise>' }, { text: ADA }]],
])('an autonomous run hears the completion promise %s', async (_, tools, script) => {
  serve(script);
  const a = agent({ autonomy: { mode: 'iterative', maxIterations: 3, completionPromise: 'DONE' }, tools, stream: false });
  expect(await a.start('x', { output: Person })).toEqual(ada);
  expect(a.lastAutonomyResult).toMatchObject({ completionReason: 'promise', iterations: 1 });
});

it('an autonomous run hears the completion promise in the answer that reflection wrote', async () => {
  serve([{ text: '{"name":"A","age":1}' }, { text: '{"reflection":"meh","satisfactory":"no"}' }, { text: `${ADA} <promise>DONE</promise>` }, { text: '{"reflection":"good","satisfactory":"yes"}' }]);
  const a = agent({ autonomy: { mode: 'iterative', maxIterations: 1, completionPromise: 'DONE' }, reflection: { minIterations: 1, maxIterations: 2 }, stream: false });
  expect(await a.start('x', { output: Person })).toEqual(ada);
  expect(a.lastAutonomyResult).toMatchObject({ completionReason: 'promise', iterations: 1 });
});

it('takes jsonSchema() of the AI SDK, for the call and for the Agent', async () => {
  serve(() => ({ text: ADA }));
  const schema = jsonSchema<{ age: number }>(json as any);
  expect(await agent().start('x', { output: schema })).toEqual(JSON.parse(ADA));
  expect(await agent({ outputSchema: schema }).start('x')).toBe(ADA);
  for (const { body } of server.requests) expect(body.response_format.json_schema.schema).toEqual(json);
});

it('says that the model refused when a filter ended the answer', async () => {
  serve(() => ({ text: 'I cannot', finish: 'content_filter' }));
  const a = agent({ maxGuardrailRetries: 1 });
  await expect(a.start('x', { output: Person })).rejects.toMatchObject({ code: 'REFUSED', partialText: 'I cannot' });
  expect(server.requests).toHaveLength(1);
});

describe('with the response cache', () => {
  it.each(['start', 'chat'] as const)('%s() gives every caller a value of their own, transforms applied', async (method) => {
    serve(() => ({ text: '{"born":"1815-12-10","n":1}' }));
    const a = agent({ cache: true });
    const schema = z4.object({ born: z4.string().transform((day) => new Date(day)), n: z4.number() });
    const ask = () => a[method]('x', { output: schema } as any) as Promise<any>;
    const first = await ask();
    first.n = 99;
    const second = await ask();
    expect(second).toEqual({ born: new Date('1815-12-10'), n: 1 });
    expect(server.requests).toHaveLength(1);
    expect(a.getResult()).toBe('{"born":"1815-12-10","n":1}');
  });

  it('asks again for a schema that the cached answer does not fit, and for text', async () => {
    serve([{ text: '{"n":1}' }, { text: '{"n":5}' }, { text: 'one' }]);
    const a = agent({ cache: true });
    expect(await a.chat('x', { output: z4.object({ n: z4.number() }) })).toEqual({ n: 1 });
    expect(await a.chat('x', { output: z4.object({ n: z4.number().refine((n) => n > 3) }) })).toEqual({ n: 5 });
    expect(await a.chat('x')).toBe('one');
  });

  it('gives a string back that looks like something else', async () => {
    const a = agent({ cache: true, llm: createOpenAI({ apiKey: 'dummy', baseURL: server.url }).chat('gpt-4o') });
    serve([{ text: '"123"' }]);
    expect(await a.chat('x', { output: z4.string() })).toBe('123');
    expect(await a.chat('x', { output: z4.string() })).toBe('123');
  });
});

it('a managed backend gets the schema as JSON, and its answer is checked', async () => {
  const execute = jest.fn(async (_prompt: string, _options: any): Promise<string> => ADA);
  const a = agent({ backend: { execute } });
  expect(await a.start('x', { output: Person })).toEqual(ada);
  expect(execute.mock.calls[0][1].outputJson).toMatchObject({ type: 'object', required: ['name', 'age'] });
  execute.mockResolvedValue('{"name":5}');
  await expect(a.chat('x', { output: Person })).rejects.toMatchObject(wrong);
  expect(a.getHistory()).toHaveLength(2);
});

it('a runtime gets the schema as JSON, and its answer is checked', async () => {
  serve([{ text: ADA }, { text: '{"name":5}' }]);
  const a = agent({ runtime: true });
  expect(await a.start('x', { output: Person })).toEqual(ada);
  await expect(a.start('x', { output: Person })).rejects.toThrow(/does not fit the output schema: .*name/);
  expect(server.requests[0].body.response_format.json_schema.schema).toMatchObject({ type: 'object' });
});

it('overlapping calls each get their own value', async () => {
  serve((request) => ({ text: JSON.stringify({ n: Number(/n=(\d)/.exec(request.rawBody)![1]) }), delayMs: 5 }));
  const a = agent({ stream: false });
  const answers = await Promise.all([1, 2, 3].map((n) => a.start(`n=${n}`, { output: z4.object({ n: z4.number().transform((value) => value * 10) }) })));
  expect(answers).toEqual([{ n: 10 }, { n: 20 }, { n: 30 }]);
});

describe('what `output` of a call may be', () => {
  it('still is a preset name, a boolean or a file name', async () => {
    serve(() => ({ text: ADA }));
    for (const output of ['silent', false, undefined]) expect(await agent().start('x', { output })).toBe(ADA);
    await expect(agent().start('x', { output: 'verbos' })).rejects.toThrow('Unknown output "verbos"');
  });

  it.each<[string, unknown, RegExp]>([
    ['settings', { verbose: true }, /must be a schema .* a preset name or a file name\. Give settings .* to the Agent/],
    ['nothing', {}, /must be a schema/],
    ['a list', [Person], /must be one schema|must be a schema/],
    ['a plain function', () => 1, /must be a schema/],
    ['a response_format', { type: 'json_schema', json_schema: { name: 'x', schema: json } }, /must be a schema/],
    ['zod fields without z.object', { name: z4.string() }, /wrap the fields, as in z\.object/],
    ['a schema without a JSON form', { '~standard': { version: 1, vendor: 'valibot', validate: () => ({}) } }, /output: cannot turn the schema into JSON Schema: wrap the Valibot schema/],
    ['a value that JSON cannot hold', z4.object({ f: z4.symbol() }), /cannot turn the schema into JSON Schema/],
  ])('is refused before the model is asked when it is %s', async (_what, output, message) => {
    const a = agent();
    const options = { output } as any;
    await expect(a.start('x', options)).rejects.toThrow(message);
    await expect(a.chat('x', { ...options, errorsAsNull: true })).rejects.toThrow(message);
    expect(await eventsOf(a.streamEvents('x', options))).toEqual([{ type: 'error', error: expect.objectContaining({ message: expect.stringMatching(message) }) }]);
    expect(server.requests).toHaveLength(0);
  });

  it('is one schema, not two', async () => {
    await expect(agent().start('x', { output: Person, outputJson: json } as any)).rejects.toThrow('Give a call one schema');
  });

  it.each([['zod', Person], ['JSON', json]])('of the Agent itself is not a %s schema', (_kind, output) => {
    expect(() => agent({ output })).toThrow(/Give a schema to the call.*or use outputSchema/);
  });

  it('wins over the outputSchema of the Agent, whose other answers stay JSON text', async () => {
    serve([{ text: '{"n":1}' }, { text: ADA }]);
    const a = agent({ outputSchema: json });
    expect(await a.start('x', { output: z4.object({ n: z4.number() }) })).toEqual({ n: 1 });
    expect(await a.start('x')).toBe(ADA);
  });
});
