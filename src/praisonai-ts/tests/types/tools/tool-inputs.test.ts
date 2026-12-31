/**
 * The types of tool() and of an Agent's `tools`. ts-jest compiles this file with
 * full type checks, and that is the test: each `@ts-expect-error` is a mistake
 * that has to fail to compile, and everything else has to compile. The code in
 * `uses` never runs.
 */
import { z as z3 } from 'zod';
import { z as z4 } from 'zod/v4';
import { Agent } from '../../../src/agent/simple';
import { MCP } from '../../../src/tools/mcp';
import { createTool, tool, FunctionTool, type ToolConfig } from '../../../src/tools';

type Equal<A, B> = (<T>() => T extends A ? 1 : 2) extends (<T>() => T extends B ? 1 : 2) ? true : false;
declare function is<_Check extends true>(): void;

/** What Valibot, ArkType and other libraries give: only the Standard Schema part. */
interface StandardSchema<Input, Output> {
  kind: 'schema';
  '~standard': { version: 1; vendor: string; validate: (value: unknown) => unknown; types?: { input: Input; output: Output } };
}
/** zod before 3.24 has no Standard Schema part. */
interface OldZod<Input, Output> { _def: { typeName: string }; _input: Input; _output: Output }

type Input = { city: string; days?: number | undefined };
type Args = { city: string; days: number };
const zod3 = z3.object({ city: z3.string(), days: z3.number().default(1) });
const zod4 = z4.object({ city: z4.string(), days: z4.number().default(1) });
declare const valibot: StandardSchema<Input, Args>;
declare const oldZod: OldZod<Input, Args>;
interface Schema { type: string; properties: Record<string, unknown> }
declare const declared: Schema;
declare const mcp: MCP;

function uses(): unknown {
  // The arguments of execute() follow from the schema. A caller may leave out what has a default.
  const from3 = tool({ name: 't', parameters: zod3, execute: async (args, context) => { is<Equal<typeof args, Args>>(); return context?.toolCallId; } });
  const from4 = tool({ name: 't', parameters: zod4, execute: ({ city, days }) => { is<Equal<typeof days, number>>(); return city; } });
  const fromValibot = tool({ name: 't', parameters: valibot, execute: args => { is<Equal<typeof args, Args>>(); return 1; } });
  const fromOldZod = tool({ name: 't', parameters: oldZod, execute: args => { is<Equal<typeof args, Args>>(); return 1; } });
  is<Equal<typeof from3, FunctionTool<Input, string | undefined>>>();
  is<Equal<typeof from4, FunctionTool<Input, string>>>();
  is<Equal<typeof fromValibot, FunctionTool<Input, number>>>();
  is<Equal<typeof fromOldZod, FunctionTool<Input, number>>>();
  createTool({ name: 't', description: 'd', parameters: zod3, run: args => { is<Equal<typeof args, Args>>(); } });
  createTool({ name: 't', description: 'd', parameters: valibot, execute: (args, context) => { is<Equal<typeof args, Args>>(); return context?.signal?.aborted; } });
  from4.execute({ city: 'Paris' });

  // Wrong uses.
  // @ts-expect-error days is a number
  tool({ name: 't', parameters: zod3, execute: ({ days }) => days.toUpperCase() });
  // @ts-expect-error there is no town
  tool({ name: 't', parameters: zod4, execute: ({ town }) => town });
  // @ts-expect-error there is no town
  tool({ name: 't', parameters: valibot, execute: ({ town }) => town });
  // @ts-expect-error there is no town
  tool({ name: 't', parameters: oldZod, execute: ({ town }) => town });
  // @ts-expect-error the schema says that city is a string
  tool({ name: 't', parameters: zod4, execute: (args: { city: number }) => args.city });
  // @ts-expect-error the schema says that city is a string
  createTool({ name: 't', description: 'd', parameters: zod4, run: (args: { city: number }) => args.city });
  // @ts-expect-error city is a string
  from4.execute({ city: 42 });

  // Calls that compiled before.
  const json = { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] };
  const untyped = tool({ name: 't', parameters: { type: 'object', properties: { city: { type: 'string' } } }, execute: async ({ city }) => city });
  const annotated = tool({ name: 't', parameters: json, execute: async ({ city }: { city: string }) => city });
  is<Equal<typeof untyped, FunctionTool<any, any>>>();
  is<Equal<typeof annotated, FunctionTool<{ city: string }, string>>>();
  tool({ name: 't', parameters: declared, execute: ({ city }) => city });
  tool({ name: 't', parameters: zod3 as any, execute: (args: { city: string }) => args.city });
  tool({ name: 't', execute: () => 'x' });
  tool<{ city: string }, string>({ name: 't', parameters: zod3, execute: ({ city }) => city });
  tool<{ city: string }>({ name: 't', parameters: json, execute: ({ city }) => city });
  createTool<{ city: string }, string>({ name: 't', description: 'd', parameters: zod4, run: ({ city }) => city });
  createTool({ name: 't', description: 'd', run: (args: { name: string }) => args.name }).run({ name: 'x' });
  const config: ToolConfig = { name: 't', parameters: zod3, execute: () => 1 };
  const anyTools: FunctionTool[] = [from3, from4, annotated, tool(config)];
  const wrap = <P, R>(given: ToolConfig<P, R>): FunctionTool<P, R> => tool(given);

  // An Agent takes any kind of tool, and nothing else.
  const definition = { type: 'function', function: { name: 'x', parameters: json } };
  new Agent({ instructions: 'x', tools: [...anyTools, (city: string) => city, definition, { name: 'x', execute: async () => 1 }] });
  new Agent({ instructions: 'x', tools: { weather: { description: 'd', inputSchema: zod4, execute: async () => 1 } } });
  new Agent({ instructions: 'x', tools: mcp });
  new Agent({ instructions: 'x', tools: [mcp, (city: string) => city] });
  // @ts-expect-error a number is not a tool
  new Agent({ instructions: 'x', tools: [42] });
  // @ts-expect-error a string is not a tool
  new Agent({ instructions: 'x', tools: ['weather'] });
  // @ts-expect-error null is not a tool
  new Agent({ instructions: 'x', tools: [null] });
  return wrap;
}

it('types the arguments of a tool from its schema, and refuses wrong uses', () => {
  expect(uses).toBeDefined();
});
