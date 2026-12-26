/** The tool loop: what the model is told, and what reaches a tool. */
import { z as zod3 } from 'zod';
import { z as zod4 } from 'zod/v4';
import { contractCase, outcome, PATHS, sdk, together } from './support';

/** Calls the tools on the first request, then answers with what it was told. */
const callThenReport = (...tools: Array<{ name: string; args?: unknown }>) => (request: any) =>
  request.toolMessages.length
    ? { text: request.toolMessages.map((m: any) => m.content).join('|') }
    : { tools };

contractCase('Several rounds of tools lead to an answer', async ({ serve, agent }) => {
  for (const { path, llm } of PATHS) {
    for (const stream of [true, false]) {
      const server = await serve((request) => {
        const round = request.toolMessages.length;
        return round < 3 ? { text: 'step', tools: [{ name: 'add', args: { a: round, b: 1 } }] } : { text: 'done' };
      });
      const add = (a: number, b: number) => a + b;
      const result = await outcome(agent(server, { llm, stream, tools: [add] }).chat('go'));
      expect({ path, stream, value: result.value }).toEqual({ path, stream, value: 'done' });
      expect(server.requests).toHaveLength(4);
      expect(server.requests[3].toolMessages.map((m) => m.content)).toEqual(['1', '2', '3']);
    }
  }
});

contractCase('Tools asked for in one round run together', async ({ serve, agent }) => {
  const server = await serve(callThenReport(...[1, 2, 3].map((n) => ({ name: 'slow', args: { n } }))));
  let running = 0;
  let most = 0;
  const all = together(3);
  const slow = async (n: number) => {
    most = Math.max(most, ++running);
    await all();
    running--;
    return n;
  };
  expect(await agent(server, { tools: [slow] }).chat('go')).toBe('1|2|3');
  expect(most).toBe(3);
});

contractCase('A tool that throws is reported to the model', async ({ serve, agent }) => {
  const server = await serve(callThenReport({ name: 'boom' }));
  const boom = () => { throw new Error('kaput'); };
  expect(await agent(server, { tools: [boom] }).chat('go')).toContain('kaput');
});

contractCase('An unknown tool is reported to the model', async ({ serve, agent }) => {
  const server = await serve(callThenReport({ name: 'nope' }));
  expect(await agent(server, { tools: [(city: string) => city] }).chat('go')).toMatch(/nope/);
});

contractCase('Broken JSON arguments are reported and the tool does not run', async ({ serve, agent }) => {
  for (const { path, llm } of PATHS) {
    const server = await serve(callThenReport({ name: 'look', args: '{"q": 1,' }));
    let ran = 0;
    const look = (q: string) => { ran++; return `found ${q}`; };
    const result = await outcome(agent(server, { llm, tools: [look] }).chat('go'));
    expect({ path, ran, status: result.status }).toEqual({ path, ran: 0, status: 'resolved' });
    expect(result.value).toMatch(/error|invalid/i);
  }
});

contractCase('Empty arguments call a tool that takes none', async ({ serve, agent }) => {
  const server = await serve(callThenReport({ name: 'now', args: '' }));
  const now = () => '12:00';
  expect(await agent(server, { tools: [now] }).chat('go')).toBe('12:00');
});

contractCase('Arguments that do not fit the schema are rejected', async ({ serve, agent }) => {
  const server = await serve(callThenReport({ name: 'weather', args: { city: 5 } }));
  let ran = 0;
  const weather = sdk.tool({
    name: 'weather',
    description: 'Weather for a city',
    parameters: zod3.object({ city: zod3.string(), days: zod3.number().int() }) as any,
    execute: async () => { ran++; return 'sunny'; },
  });
  const result = await outcome(agent(server, { tools: [weather] }).chat('go'));
  expect({ ran, status: result.status }).toEqual({ ran: 0, status: 'resolved' });
  expect(result.value).toMatch(/city/);
});

contractCase('An optional argument gets the default of the schema', async ({ serve, agent }) => {
  const server = await serve(callThenReport({ name: 'greet', args: { name: 'World' } }));
  const greet = sdk.tool({
    name: 'greet',
    parameters: zod3.object({ name: zod3.string(), greeting: zod3.string().default('Hello') }) as any,
    execute: async ({ name, greeting }: any) => `${greeting}, ${name}!`,
  });
  expect(await agent(server, { tools: [greet] }).chat('go')).toBe('Hello, World!');
});

contractCase('A tool knows its agent and session, and hears a cancel', async ({ serve, agent }) => {
  const server = await serve(callThenReport({ name: 'look' }));
  const cancel = new AbortController();
  const heard: any[] = [];
  const look = sdk.tool({
    name: 'look',
    execute: async (_args: any, context: any) => {
      cancel.abort();
      heard.push(context?.agentName, context?.sessionId, context?.signal?.aborted);
    },
  });
  await outcome(agent(server, { name: 'scout', sessionId: 's1', tools: [look] }).chat('go', undefined, cancel.signal));
  expect(heard).toEqual(['scout', 's1', true]);
});

const expectWeatherSchema = (request: any) => {
  const { parameters } = request.body.tools[0].function;
  expect(parameters).toMatchObject({
    type: 'object',
    properties: {
      city: { type: 'string', description: 'City name' },
      days: { type: expect.stringMatching(/^(integer|number)$/) },
      unit: { type: 'string' },
    },
  });
  expect([...parameters.required].sort()).toEqual(['city', 'days']);
};

contractCase('A tool built with zod 3 sends its parameters', async ({ serve, agent }) => {
  const server = await serve([{ text: 'ok' }]);
  const parameters = zod3.object({
    city: zod3.string().describe('City name'),
    days: zod3.number().int(),
    unit: zod3.string().optional(),
  });
  const weather = sdk.tool({ name: 'weather', description: 'd', parameters: parameters as any, execute: async () => 1 });
  await agent(server, { tools: [weather] }).chat('go');
  expectWeatherSchema(server.requests[0]);
});

contractCase('A tool built with zod 4 sends its parameters', async ({ serve, agent }) => {
  const server = await serve([{ text: 'ok' }]);
  const parameters = zod4.object({
    city: zod4.string().describe('City name'),
    days: zod4.number().int(),
    unit: zod4.string().optional(),
  });
  const weather = sdk.tool({ name: 'weather', description: 'd', parameters: parameters as any, execute: async () => 1 });
  await agent(server, { tools: [weather] }).chat('go');
  expectWeatherSchema(server.requests[0]);
});

contractCase('Every call in a very large round gets an answer', async ({ serve, agent }) => {
  for (const { path, llm } of PATHS) {
    const calls = Array.from({ length: 12 }, (_, i) => ({ name: 'look', args: { q: String(i) } }));
    const server = await serve(callThenReport(...calls));
    let ran = 0;
    const look = (q: string) => { ran++; return q; };
    await outcome(agent(server, { llm, tools: [look] }).chat('go'));
    // At most 10 run in one round; the model is told about the ones that did not.
    expect({ path, answered: server.requests[1]?.toolMessages.length }).toEqual({ path, answered: 12 });
    expect({ path, capped: ran <= 10 }).toEqual({ path, capped: true });
  }
});

contractCase('The step limit ends with an answer and the reason', async ({ serve, agent }) => {
  for (const { path, llm } of PATHS) {
    const server = await serve(({ body, toolNames }) =>
      toolNames.length && body.tool_choice !== 'none'
        ? { text: 'thinking', tools: [{ name: 'look', args: { q: 'x' } }] }
        : { text: 'best answer so far' },
    );
    const a = agent(server, { llm, maxIterations: 3, tools: [(function look(q: string) { return q; })] });
    const result = await outcome(a.chat('go'));
    expect({ path, value: result.value, stop: a.lastStopReason }).toEqual({
      path, value: 'best answer so far', stop: 'max_steps',
    });
    expect(server.requests.length).toBeLessThanOrEqual(4);
  }
});
