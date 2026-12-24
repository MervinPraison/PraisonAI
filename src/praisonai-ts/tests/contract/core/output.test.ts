/** Typed answers, checked answers, and what a run costs. */
import { z } from 'zod';
import { inspect } from 'node:util';
import { contractCase, outcome, PATHS, readScreen, sdk, type CaseContext } from './support';
import type { ScriptedReply } from '../../helpers/http-model-server';

const jsonSchema = {
  type: 'object',
  properties: { city: { type: 'string' }, days: { type: 'integer' } },
  required: ['city', 'days'],
  additionalProperties: false,
};
const zodSchema = z.object({ city: z.string(), days: z.number().int() });
const good = { city: 'Paris', days: 1 };

interface Provider { llm: string; base: 'url' | 'geminiUrl' }
const nvidia: Provider = { llm: PATHS[1].llm, base: 'url' };
const claude: Provider = { llm: 'anthropic/claude-sonnet-5-6', base: 'url' };
const gemini: Provider = { llm: 'google/gemini-2.5-flash', base: 'geminiUrl' };

contractCase('Every provider uses the address it is given', async ({ serve, agent }) => {
  for (const { llm, base } of [nvidia, claude, gemini]) {
    const server = await serve(() => ({ text: 'ok' }));
    const result = await outcome(agent(server, { llm, baseURL: server[base] }).chat('go'));
    expect({ llm, value: result.value, requests: server.requests.length }).toEqual({ llm, value: 'ok', requests: 1 });
  }
});

const asObject = (value: unknown) => (typeof value === 'string' ? JSON.parse(value) : value);

contractCase('JSON Schema output is requested and returned', async ({ serve, agent }) => {
  const server = await serve([{ text: JSON.stringify(good) }]);
  const reply = await agent(server, { outputSchema: jsonSchema }).chat('go');
  expect(server.requests[0].body.response_format).toMatchObject({
    type: 'json_schema',
    json_schema: { schema: { properties: jsonSchema.properties } },
  });
  expect(asObject(reply)).toEqual(good);
});

contractCase('A reply that does not fit the schema is not accepted', async ({ serve, agent }) => {
  const server = await serve(() => ({ text: '{"city":5}' }));
  const result = await outcome(agent(server, { outputSchema: jsonSchema }).chat('go'));
  expect(result.status).toBe('rejected');
});

const typedAnswer = (providers: Provider[], outputSchema: unknown) => async ({ serve, agent }: CaseContext) => {
  for (const { llm, base } of providers) {
    // Some providers take the answer as text, some as a call to a "json" tool.
    const server = await serve(({ toolNames }): ScriptedReply =>
      toolNames.length ? { tools: [{ name: toolNames[0], args: good }] } : { text: JSON.stringify(good) },
    );
    const a = agent(server, { llm, baseURL: server[base], stream: false, outputSchema });
    const result = await outcome(a.chat('go'));
    expect({ llm, status: result.status, error: result.error?.message }).toEqual({ llm, status: 'resolved', error: undefined });
    expect(asObject(result.value)).toEqual(good);
  }
};

contractCase('JSON Schema output works on other providers', typedAnswer([nvidia, claude, gemini], jsonSchema));

contractCase('A zod schema on the agent works on NVIDIA and Claude', typedAnswer([nvidia, claude], zodSchema));

contractCase('A zod schema on the agent works on Gemini', typedAnswer([gemini], zodSchema));

contractCase('A zod schema on the agent works', async ({ serve, agent }) => {
  const server = await serve([{ text: JSON.stringify(good) }]);
  const result = await outcome(agent(server, { outputSchema: zodSchema }).chat('go'));
  expect(server.requests[0]?.body.response_format).toMatchObject({
    json_schema: { schema: { type: 'object', properties: { city: { type: 'string' }, days: { type: expect.stringMatching(/^(integer|number)$/) } } } },
  });
  expect(asObject(result.value)).toEqual(good);
});

const mustSayGood = (answer: string): [boolean, string] =>
  answer.includes('good') ? [true, answer] : [false, 'must say good'];

contractCase('A guardrail retry tells the model what was wrong', async ({ serve, agent }) => {
  for (const mode of [{}, { stream: false }, { tools: [function look(q: string) { return q; }] }]) {
    const server = await serve((_, index) => ({ text: index === 0 ? 'bad' : 'good' }));
    const a = agent(server, { ...mode, maxGuardrailRetries: 2, guardrails: mustSayGood });
    const result = await outcome(a.chat('go'));
    expect({ mode, value: result.value, requests: server.requests.length }).toEqual({ mode, value: 'good', requests: 2 });
    expect(JSON.stringify(server.requests[1].messages)).toContain('must say good');
  }
});

contractCase('A stream retried by a guardrail ends with the final text', async ({ serve, agent }) => {
  const server = await serve((_, index) => ({ text: index === 0 ? 'bad ' : 'good' }));
  const a = agent(server, { maxGuardrailRetries: 2, guardrails: mustSayGood });
  const screen = await readScreen(a.streamEvents('go'));
  expect(a.getResult()).toBe('good');
  expect(screen).toBe('good');
});

contractCase('A stream improved by reflection ends with the final text', async ({ serve, agent }) => {
  const critique = (satisfactory: string) => ({ text: JSON.stringify({ reflection: 'add detail', satisfactory }) });
  const server = await serve([{ text: 'DRAFT ' }, critique('no'), { text: 'BETTER' }, critique('yes')]);
  const a = agent(server, { reflection: { maxIterations: 2, minIterations: 1 } });
  const screen = await readScreen(a.streamEvents('go'));
  expect(a.getResult()).toBe('BETTER');
  expect(screen).toBe('BETTER');
});

contractCase('A run reports the tokens it used', async ({ serve, agent }) => {
  const server = await serve(() => ({ text: 'ok', usage: { prompt: 1234, completion: 567 } }));
  const a: any = agent(server);
  const reply = await a.chat('go');
  // Any public place will do until the name is settled; then assert that name.
  const places = [reply?.usage, a.usage, a.lastUsage, a.getUsage?.(), a.getResult()?.usage, a.lastRun?.usage];
  expect(inspect(places, { depth: 4 })).toMatch(/1234[\s\S]*567/);
});

contractCase('maxBudget stops further calls', async ({ serve, agent }) => {
  const server = await serve(() => ({ text: 'ok' }));
  const a = agent(server, { maxBudget: 0.00004 });
  const results = [];
  for (let i = 0; i < 4; i++) results.push((await outcome(a.chat('go'))).status);
  expect(results.at(-1)).toBe('rejected');
  expect(server.requests.length).toBeLessThan(4);
});

contractCase('An agent used as a tool answers', async ({ serve, agent }) => {
  const server = await serve(({ body, toolMessages }) => {
    if (body.messages[0].content.startsWith('INNER')) return { text: 'inner answer' };
    return toolMessages.length ? { text: `outer: ${toolMessages[0].content}` } : { tools: [{ name: 'ask', args: { q: 'x' } }] };
  });
  const inner = agent(server, { name: 'Inner', instructions: 'INNER' });
  const ask = async (q: string) => inner.chat(q);
  expect(await agent(server, { tools: [ask] }).chat('go')).toBe('outer: inner answer');
});

contractCase('With verbose off nothing is written to stdout', async ({ serve, agent, stdout }) => {
  const server = await serve(() => ({ text: 'ok' }));
  await agent(server).chat('go');
  await new sdk.AgentTeam({ agents: [agent(server)], tasks: ['t'], verbose: false }).start();
  expect(stdout()).toBe('');
});
