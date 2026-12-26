/**
 * An Agent's typed answers: what schema the model is given, and which one wins.
 * The same over real HTTP, on every provider: tests/contract/core/output.test.ts.
 */
import { z } from 'zod';
import { Agent } from '../../../src/agent';
import { toToolParameters } from '../../../src/schema/to-json-schema';
import { mockModel } from '../../../src/testing';

const Text = z.object({ text: z.string() });
const Person = z.object({ name: z.string(), age: z.number().int().positive(), email: z.string().email().optional() });
const Order = z.object({
  status: z.enum(['pending', 'approved']),
  items: z.array(z.object({ name: z.string(), price: z.number() })),
  address: z.object({ city: z.string() }),
});

const run = async (config: object, options: object | undefined, answer: object) => {
  const model = mockModel(JSON.stringify(answer));
  const agent = new Agent({ instructions: 'Extract.', llm: model, verbose: false, ...config } as any);
  const reply = await agent.chat('John is 30', undefined, undefined, options as any);
  model.assertComplete();
  return { reply: JSON.parse(reply), schema: model.requests[0].params.schema };
};

const john = { name: 'John', age: 30 };

it.each([
  ['JSON', { type: 'object', properties: { name: { type: 'string' } }, required: ['name'] }],
  ['zod', Person],
])('gives the model the %s schema of the agent, and returns the object as JSON', async (_kind, schema) => {
  const result = await run({ outputSchema: schema }, undefined, john);
  expect(result.reply).toEqual(john);
  expect(result.schema).toBe(schema);
});

it('returns nested objects, lists and enums unchanged', async () => {
  const order = { status: 'approved', items: [{ name: 'pen', price: 1.5 }, { name: 'ink', price: 4 }], address: { city: 'Rome' } };
  expect(Order.parse((await run({ outputSchema: Order }, undefined, order)).reply)).toEqual(order);
});

it.each(['outputJson', 'outputPydantic'])('takes a schema for one call as `%s`, which wins over the one of the agent', async (option) => {
  for (const config of [{}, { outputSchema: Text }]) {
    const { schema } = await run(config, { [option]: Person }, john);
    expect(toToolParameters(schema, 'sent')).toEqual(toToolParameters(Person, 'expected'));
  }
});

it('uses the schema of one call for that call only', async () => {
  const model = mockModel([JSON.stringify(john), 'Hello.']);
  const agent = new Agent({ instructions: 'Extract.', llm: model, verbose: false });
  await agent.chat('John is 30', undefined, undefined, { outputJson: Person });
  expect(await agent.chat('hi')).toBe('Hello.');
  expect(model.requests[1].params.schema).toBeUndefined();
});

it('can be checked by a guardrail that asks again, up to a limit', async () => {
  const guardrails = (answer: string) => JSON.parse(answer).age < 150 ? [true, answer] : [false, 'nobody is that old'];
  const wrong = '{"name":"John","age":300}'; // fits the schema, which is checked first
  const make = (...answers: string[]) => {
    const model = mockModel(answers);
    return { model, agent: new Agent({ instructions: 'x', llm: model, verbose: false, outputSchema: Person, guardrails, maxGuardrailRetries: 1 } as any) };
  };
  const good = make(wrong, JSON.stringify(john));
  expect(JSON.parse(await good.agent.chat('John is 30'))).toEqual(john);
  expect(good.model.requests[1].prompt).toContain('nobody is that old');
  const bad = make(wrong, wrong);
  await expect(bad.agent.chat('John is 30')).rejects.toThrow('nobody is that old');
  bad.model.assertComplete();
});
