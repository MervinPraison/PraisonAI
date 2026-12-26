/**
 * The types of checked answers in teams, flows and handoffs. The compiler is the
 * test (`tsc -p tsconfig.test.json`): each `@ts-expect-error` is a mistake that has
 * to fail to compile, and everything else has to compile. `uses` never runs.
 */
import { z as z3 } from 'zod';
import { z as z4 } from 'zod/v4';
import { Agent, AgentFlow, AgentTeam, Handoff, Task, handoff, parallelHandoffs, type HandoffContext, type Schema, type TeamTask } from '../../../src';
import { Task as InnerTask, type TaskConfig, type TaskOutput } from '../../../src/agent/types';
import { Task as CoreTask } from '../../../src/core';

type Equal<A, B> = (<T>() => T extends A ? 1 : 2) extends (<T>() => T extends B ? 1 : 2) ? true : false;
declare function is<_Check extends true>(): void;

/** What Valibot, ArkType and other libraries give: only the Standard Schema part. */
interface StandardSchema<Input, Output> {
  kind: 'schema';
  '~standard': { version: 1; vendor: string; validate: (value: unknown) => unknown; types?: { input: Input; output: Output } };
}
/** zod before 3.24 has no Standard Schema part. */
interface OldZod<Input, Output> { _def: { typeName: string }; _input: Input; _output: Output }

type Person = { name: string; age: number };
const zod3 = z3.object({ name: z3.string(), age: z3.number().default(1) });
const zod4 = z4.object({ name: z4.string(), age: z4.number().default(1) });
declare const valibot: StandardSchema<{ name: string }, Person>;
declare const oldZod: OldZod<{ name: string }, Person>;
declare const agent: Agent;
declare const context: HandoffContext;
declare const anything: unknown;
const json = { type: 'object', properties: { name: { type: 'string' } } };

async function uses(): Promise<void> {
  // The type of `value` follows from the schema.
  const from3 = new Task({ description: 'd', agent, output: zod3 });
  const from4 = new Task({ description: 'd', agent, output: zod4 });
  const fromValibot = new Task({ description: 'd', output: valibot });
  const fromOldZod = new Task({ description: 'd', output: oldZod });
  const byJson = new Task({ description: 'd', outputJson: zod3 });
  const byPydantic = new CoreTask({ description: 'd', outputPydantic: zod4 });
  const inner = new InnerTask({ description: 'd', output: z3.array(zod3) });
  is<Equal<typeof from3, TeamTask<Person>>>();
  is<Equal<typeof from3.value, Person>>();
  is<Equal<typeof from4.value, Person>>();
  is<Equal<typeof fromValibot.value, Person>>();
  is<Equal<typeof fromOldZod.value, Person>>();
  is<Equal<typeof byJson.value, Person>>();
  is<Equal<typeof byPydantic.value, Person>>();
  is<Equal<typeof inner.value, Person[]>>();
  // @ts-expect-error there is no email
  from3.value.email;
  // @ts-expect-error age is a number
  from4.value.age.toUpperCase();

  // A plain JSON Schema has no type of its own: say it.
  const said: TeamTask<Person> = new Task({ description: 'd', agent, output: json });
  is<Equal<typeof said.value, Person>>();

  // So do the callbacks and guardrails.
  new Task({
    description: 'd', output: zod4,
    guardrails: (answer) => { is<Equal<typeof answer.value, Person | undefined>>(); return [answer.value!.age > 0, 'too young']; },
    onTaskComplete: ({ value }) => { is<Equal<typeof value, Person | undefined>>(); },
  });

  // What one run of a team or a flow returned.
  const team = new AgentTeam({ tasks: [from3, from4, byJson, 'a prompt'] });
  const result = await team.start('x', { returnResult: true });
  is<Equal<ReturnType<typeof from3.valueIn>, Person>>();
  from3.valueIn(result).age + 1;
  const flow = new AgentFlow().addStep(from3).addSteps([from4, inner]);
  from4.valueIn(await flow.run('x')).age + 1;
  // @ts-expect-error the answers alone do not say whose they are
  from3.valueIn(await team.start('x'));

  // Handoffs.
  const transfer = handoff({ agent, output: zod4 });
  is<Equal<Awaited<ReturnType<typeof transfer.execute>>['value'], Person>>();
  is<Equal<Awaited<ReturnType<Handoff<Person>['execute']>>['value'], Person>>();
  const nested = new Handoff({ agent, config: { output: zod3 } });
  is<Equal<Awaited<ReturnType<typeof nested.execute>>['value'], Person>>();
  new Handoff<Person>({ agent, output: json });
  // @ts-expect-error nothing makes the answer a Person
  new Handoff<Person>({ agent });
  // @ts-expect-error nor here
  handoff<Person>({ agent });
  const toAny = <T>(output: Schema<T>) => handoff({ agent, output });
  is<Equal<ReturnType<typeof toAny<Person>>, Handoff<Person>>>();
  const [first] = await parallelHandoffs(agent, [[agent, 'x']], { config: { allowParallel: true, output: zod3 } });
  is<Equal<typeof first.value, Person | undefined>>();
  new Agent({ instructions: 'x', handoffs: [transfer, handoff({ agent })] });
  const plain = await handoff({ agent, output: json }).execute(context);
  is<Equal<typeof plain.value, any>>();

  // Calls that compiled before.
  const untyped: InnerTask = new InnerTask({ description: 'd', outputJson: json, output: anything });
  const tasks: InnerTask[] = [from3, from4, untyped, inner];
  const teamTasks: TeamTask[] = [from3, new Task({ description: 'd', output: 'report.md' })];
  const config: TaskConfig = { description: 'd', output: zod3, outputConfig: { file: 'x' } };
  const text: string = new Task(config).value;
  const kept: TaskOutput | string | null = from3.result;
  new InnerTask({ description: 'd', output: zod3, onTaskComplete: (output: TaskOutput) => output.raw, guardrail: (output: TaskOutput) => output.raw !== '' });
  new Task({ description: 'd', output: { file: 'x.json', json: zod3 } });
  new Task({ name: 's', execute: (input: string) => input.length, output: { outputVariable: 'x' } });
  class Mine extends InnerTask { constructor(given: TaskConfig) { super(given); } }
  void [tasks, teamTasks, text, kept, Mine];
}

it('compiles', () => expect(uses).toBeDefined());
