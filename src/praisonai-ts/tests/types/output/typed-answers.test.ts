/**
 * The types of a call that gives a schema as `output`. Compiling this file is
 * the test (`npx tsc -p tsconfig.test.json`): each `@ts-expect-error` has to fail
 * to compile, and everything else has to compile. The code in `uses` never runs.
 */
import { z as z3 } from 'zod';
import { z as z4 } from 'zod/v4';
import { Agent, type AgentEvent, type AgentStreamOptions, type Infer, type PartialAnswer, type Schema } from '../../../src/index';
import type { Infer as InferOfCore, Schema as SchemaOfCore } from '../../../src/core';

type Equal<A, B> = (<T>() => T extends A ? 1 : 2) extends (<T>() => T extends B ? 1 : 2) ? true : false;
declare function is<_Check extends true>(): void;

type Input = { name: string; age?: number | undefined };
type Person = { name: string; age: number };
const zod3 = z3.object({ name: z3.string(), age: z3.number().default(1) });
const zod4 = z4.object({ name: z4.string(), age: z4.number().default(1) });
const changed = z4.object({ born: z4.date(), size: z4.string().transform(Number) });
/** What Valibot and other libraries give: only the Standard Schema part. */
declare const standard: { '~standard': { version: 1; vendor: string; validate: (value: unknown) => unknown; types?: { input: Input; output: Person } } };
/** An ArkType schema is a function. */
declare const callable: ((value: unknown) => Person) & typeof standard;
/** zod before 3.24 has no Standard Schema part. */
declare const oldZod: { _def: { typeName: string }; _input: Input; _output: Person };
const json = { type: 'object', properties: { name: { type: 'string' } }, required: ['name'] };
declare const generated: Record<string, any>;
interface Declared { type: string; properties: Record<string, unknown> }
declare const declared: Declared;
declare const agent: Agent;
declare const signal: AbortSignal;

async function uses(): Promise<unknown> {
  // The value has the type that the schema gives: defaults filled in, transforms applied.
  const person = await agent.start('Ada Lovelace, 36', { output: zod4 });
  person.age + 1;
  is<Equal<typeof person, Person>>();
  for (const answer of [
    await agent.start('x', { output: zod3 }), await agent.start('x', { output: standard }),
    await agent.start('x', { output: callable }), await agent.start('x', { output: oldZod }), await agent.start(undefined, { output: zod3 }),
    await agent.chat('x', { output: zod3 }), await agent.chat('x', { output: zod4 }), await agent.chat('x', { output: standard }),
    await agent.chat('x', { output: callable }), await agent.chat('x', { output: oldZod, temperature: 0, signal, previousResult: 'y' }),
    await agent.chat([{ type: 'text', text: 'x' }], { output: zod4, errorsAsNull: false } as { output: typeof zod4 }),
  ]) is<Equal<typeof answer, Person>>();
  const dates = await agent.start('x', { output: changed });
  is<Equal<typeof dates, { born: Date; size: number }>>();
  const list = await agent.chat('x', { output: z4.array(z4.string()) });
  is<Equal<typeof list, string[]>>();
  const maybe = await agent.chat('x', { output: zod4, errorsAsNull: true });
  is<Equal<typeof maybe, Person | null>>();

  // A function that takes any schema.
  const extract = <TSchema extends Schema>(schema: TSchema) => agent.start('x', { output: schema });
  is<Equal<Awaited<ReturnType<typeof extract<typeof zod4>>>, Person>>();
  const only = (schema: Schema<Person>) => agent.start('x', { output: schema });
  only(zod3); only(zod4); only(standard); only(oldZod);
  // @ts-expect-error that is not the schema of a person
  only(changed);
  is<Equal<Infer<typeof zod3>, Person>>();
  is<Equal<InferOfCore<SchemaOfCore<Person>>, Person>>();

  // A plain JSON Schema has no type: the caller writes it, or gets `unknown`.
  const untyped = [
    await agent.start('x', { output: json }), await agent.start('x', { output: generated }), await agent.start('x', { output: declared }),
    await agent.chat('x', { output: { type: 'object', properties: {} } as const }), await agent.chat('x', { output: json, errorsAsNull: true }),
  ] as const;
  is<Equal<typeof untyped, readonly [unknown, unknown, unknown, unknown, unknown]>>();
  const written = await agent.start<Person>('x', { output: json });
  const writtenMaybe = await agent.chat<Person>('x', { output: json, errorsAsNull: true });
  is<Equal<typeof written, Person>>();
  is<Equal<typeof writtenMaybe, Person | null>>();
  // @ts-expect-error nobody said that it is a person
  const guessed: Person = await agent.start('x', { output: json });

  // The events: `finish` has the value. The other calls keep their text.
  for await (const event of agent.streamEvents('x', { output: zod4 })) {
    if (event.type === 'finish') { is<Equal<typeof event.output, Person>>(); is<Equal<typeof event.text, string>>(); }
    if (event.type === 'text') is<Equal<typeof event.delta, string>>();
    const plain: AgentEvent = event;
    void plain;
  }
  // `partial` has what is written so far: under another name than the answer, and never of its type.
  for await (const event of agent.streamEvents('x', { output: zod4 })) {
    // @ts-expect-error only `finish` has a checked value
    if (event.type === 'partial') event.output;
    if (event.type !== 'partial') continue;
    is<Equal<typeof event.partial.name, string | undefined>>();
    is<Equal<typeof event.partial.age, number | undefined>>();
    // @ts-expect-error it is not a person yet
    const early: Person = event.partial;
    void early;
  }
  // As the model writes it: before a default or a transform, and a date is text.
  for await (const event of agent.streamEvents('x', { output: changed })) {
    if (event.type === 'partial') is<Equal<typeof event.partial, { born?: string; size?: string }>>();
    if (event.type === 'finish') is<Equal<typeof event.output, { born: Date; size: number }>>();
  }
  type Deep = PartialAnswer<{ kind: 'a' | 'b'; list: { x: number; y: string[] }[]; maybe: { z: boolean } | null; any: any; open: unknown }>;
  is<Equal<Deep, { kind?: 'a' | 'b'; list?: { x?: number; y?: string[] }[]; maybe?: { z?: boolean } | null; any?: any; open?: unknown }>>();
  for await (const event of agent.streamEvents('x', { output: json })) if (event.type === 'partial') is<Equal<typeof event.partial, unknown>>();
  for await (const event of agent.streamEvents<Person>('x', { output: json })) if (event.type === 'partial') is<Equal<typeof event.partial.age, number | undefined>>();
  for await (const event of agent.streamEvents('x', { output: json })) if (event.type === 'finish') is<Equal<typeof event.output, unknown>>();
  for await (const event of agent.streamEvents('x')) if (event.type === 'finish') is<Equal<typeof event.output, unknown>>();
  for await (const token of agent.stream('x', { output: zod4 })) is<Equal<typeof token, string>>();
  for await (const token of agent.stream('x', { output: json })) is<Equal<typeof token, string>>();

  // Everything else stays text.
  const options: AgentStreamOptions = { output: 'silent' };
  for (const answer of [
    await agent.start(), await agent.start('x'), await agent.start('x', 'before', undefined, signal), await agent.start('x', { output: 'silent' }),
    await agent.start('x', { output: 'answer.md' }), await agent.start('x', { output: false }), await agent.start('x', options), await agent.start('x', {}),
    await agent.start('x', { outputJson: json }), await agent.start('x', { outputPydantic: zod4 }), await agent.start('x', undefined, undefined, undefined, undefined, { outputJson: json }),
    await agent.start('x', {} as any),
    await agent.chat('x'), await agent.chat('x', 'before', signal, { output: 'json' }), await agent.chat('x', { output: true }), await agent.chat('x', options),
    await agent.chat('x', { outputPydantic: zod4 }), await agent.chat('x', undefined, undefined, { errorsAsNull: false }),
  ]) is<Equal<typeof answer, string>>();
  const none = await agent.chat('x', { outputJson: json, errorsAsNull: true });
  is<Equal<typeof none, string | null>>();
  is<Equal<ReturnType<Agent['start']>, Promise<string>>>();
  is<Equal<Parameters<Agent['start']>['length'], 0 | 1 | 2 | 3 | 4 | 5 | 6>>();
  for (const method of ['start', 'chat'] as const) is<Equal<ReturnType<typeof agent[typeof method]>, Promise<string> | Promise<string | null>>>();
  const either = agent['start' as 'start' | 'chat'];
  is<Equal<Awaited<ReturnType<typeof either>>, string | null>>();
  await agent['start' as 'start' | 'chat']('x');
  await agent['start' as 'start' | 'chat']('x', { seed: 7 });

  // Classes and helpers written for the methods as they were.
  class Mine extends Agent {
    async start(prompt?: string): Promise<string> { return super.start(prompt); }
    async chat(prompt: any): Promise<string> { return prompt; }
    async *streamEvents(): AsyncIterable<AgentEvent> { yield { type: 'finish', text: 'x' }; }
    async *stream(): AsyncIterable<string> { yield 'x'; }
  }
  const runs: { start(prompt: string): Promise<string>; chat(prompt: string): Promise<string> } = agent;
  const ask: (prompt: string) => Promise<string> = (prompt) => agent.start(prompt);

  // Wrong uses.
  // @ts-expect-error age is a number
  (await agent.start('x', { output: zod4 })).age.toUpperCase();
  // @ts-expect-error there is no town
  (await agent.chat('x', { output: standard })).town;
  // @ts-expect-error it may be null
  (await agent.chat('x', { output: zod4, errorsAsNull: true })).age;
  // @ts-expect-error settings belong to the agent
  await agent.start('x', { output: { verbose: true } });
  // @ts-expect-error a number is neither
  await agent.start('x', { output: 42 });
  // @ts-expect-error one schema is enough
  await agent.start('x', { output: zod4, outputJson: json });
  // @ts-expect-error a misspelled option
  await agent.start('x', { output: zod4, temprature: 1 });
  // @ts-expect-error a misspelled option
  await agent.start('x', { temprature: 1 });
  // @ts-expect-error the output of an agent says what it prints
  new Agent({ output: zod4 });
  return [guessed, Mine, runs, ask];
}

it('types the answer of a call from the schema in its output, and leaves the other calls as they were', () => {
  expect(uses).toBeDefined();
});
