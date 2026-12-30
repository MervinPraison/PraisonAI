/** An agent with tools and a schema for its answer: OpenAI is asked for both in one request, other servers one after the other. */
import { startModelServer, type ModelScript, type ModelServer } from '../../helpers/http-model-server';
import { z } from 'zod/v4';
import { Agent, type AgentEvent } from '../../../src/index';

let server: ModelServer;
const env = { ...process.env };
beforeEach(async () => {
  server = await startModelServer();
  delete process.env.OPENAI_BASE_URL;
  // Claude too is the local server: nothing may leave the machine.
  Object.assign(process.env, { ANTHROPIC_API_KEY: 'test', ANTHROPIC_BASE_URL: server.origin });
  for (const level of ['log', 'warn', 'error'] as const) jest.spyOn(console, level).mockImplementation(() => undefined);
});
afterEach(async () => {
  process.env = { ...env };
  jest.restoreAllMocks();
  await server.close();
});

const Trip = z.object({ city: z.string(), days: z.number() });
const ROME = '{"city":"Rome","days":3}';
const rome = { city: 'Rome', days: 3 };
const LOOK = { tools: [{ name: 'look', args: { city: 'Rome' } }] };
function look({ city }: { city: string }) { return `sunny in ${city}`; }

/** For the SDK this is OpenAI. Every request goes to the local server. */
const toServer = ((url: string, init: RequestInit) => {
  const local = String(url).replace('https://api.openai.com/v1', server.url);
  if (!local.startsWith(server.origin)) throw new Error(`The test called ${url}`);
  return fetch(local, init);
}) as typeof fetch;
const agentOn = (openAI: boolean, script: ModelScript, config: object = {}) => {
  server.setScript(script);
  return new Agent({
    instructions: 'Plan.', llm: 'gpt-4o-mini', apiKey: 'test', verbose: false, tools: [look], ...(openAI ? { fetch: toServer } : { baseURL: server.url }), ...config,
  } as any);
};
async function eventsOf(agent: Agent, output: any = Trip): Promise<AgentEvent[]> {
  const all: AgentEvent[] = [];
  for await (const event of agent.streamEvents('a trip', { output })) all.push(event);
  return all;
}
/** For each request: whether it had tools, a schema, and was a stream. */
const sent = () => server.requests.map(({ body, stream }) => [Boolean(body.tools), Boolean(body.response_format ?? body.text?.format), stream]);

describe.each([[true, 'OpenAI'], [false, 'another server']])('%#: on %s %s', (openAI) => {
  const answers = openAI ? [{ text: ROME }] : [{ text: 'Three days in Rome.' }, { text: ROME }];
  /** The requests of `rounds` with tools, and the one after them for a server that does not take both. */
  const expected = (rounds: number, stream: boolean, events = false) =>
    [...Array(rounds).fill([true, openAI, stream]), ...(openAI ? [] : [[false, true, events]])];

  it.each([true, false])('chat() (stream: %s)', async (stream) => {
    const agent = agentOn(openAI, [LOOK, ...answers], { stream });
    expect(await agent.chat('a trip', { output: Trip })).toEqual(rome);
    expect(sent()).toEqual(expected(2, stream));
    expect(agent.getHistory().at(-1)!.content).toBe(ROME);
  });

  it('streamEvents()', async () => {
    const events = await eventsOf(agentOn(openAI, [{ ...LOOK, text: 'Let me look.' }, ...answers]));
    expect(events.at(-1)).toEqual({ type: 'finish', text: ROME, output: rome });
    expect(events.map(({ type }) => type)).toEqual(expect.arrayContaining(['text', 'tool_call', 'tool_result']));
    expect(sent()).toEqual(expected(2, true, true));
  });

  it('at the step limit', async () => {
    const agent = agentOn(openAI, [LOOK, ...answers], { maxIterations: 1 });
    expect(await agent.chat('a trip', { output: Trip })).toEqual(rome);
    expect(agent.lastStopReason).toBe('max_steps');
    expect(server.requests[1].body.tool_choice).toBe('none');
    expect(sent()).toEqual(expected(2, true));
  });
});

describe('on OpenAI', () => {
  it('sends the schema with the tools over the Responses API too', async () => {
    const agent = agentOn(true, [LOOK, { text: ROME }], { llm: { model: 'gpt-4o-mini', api: 'responses' } });
    expect(await agent.chat('a trip', { output: Trip })).toEqual(rome);
    expect(server.requests.map(({ protocol }) => protocol)).toEqual(['responses', 'responses']);
    expect(sent()).toEqual([[true, true, true], [true, true, true]]);
  });

  it('runs several calls of one reply, and leaves it to the model how many it makes', async () => {
    const agent = agentOn(true, [{ tools: [...LOOK.tools, { name: 'look', args: { city: 'Oslo' } }] }, { text: ROME }]);
    expect(await agent.chat('a trip', { output: Trip })).toEqual(rome);
    expect(server.requests[1].toolMessages.map(({ content }) => content)).toEqual(['sunny in Rome', 'sunny in Oslo']);
    expect(server.requests[0].body).not.toHaveProperty('parallel_tool_calls');
  });

  it('asks again without tools for an answer that has no JSON in it', async () => {
    const agent = agentOn(true, [LOOK, { text: 'Three days in Rome.' }, { text: ROME }]);
    expect(await agent.chat('a trip', { output: Trip })).toEqual(rome);
    expect(sent()).toEqual([[true, true, true], [true, true, true], [false, true, false]]);
  });

  it('sends an answer that does not fit back with the reason', async () => {
    const agent = agentOn(true, [LOOK, { text: '{"city":"Rome"}' }, { text: ROME }], { maxGuardrailRetries: 1 });
    expect(await agent.chat('a trip', { output: Trip })).toEqual(rome);
    expect(JSON.stringify(server.requests[2].messages.at(-1))).toMatch(/rejected: .*days/);
    await expect(agentOn(true, [{ text: '{"city":"Rome"}' }]).chat('x', { output: Trip })).rejects.toMatchObject({ code: 'INVALID_OUTPUT' });
  });

  it('shows nobody the object around an answer that is a list', async () => {
    const agent = agentOn(true, [LOOK, { text: '{"final_answer":["Rome","Oslo"]}' }]);
    const events = await eventsOf(agent, z.array(z.string()));
    expect(events.at(-1)).toEqual({ type: 'finish', text: '["Rome","Oslo"]', output: ['Rome', 'Oslo'] });
    expect(JSON.stringify(events)).not.toContain('final_answer');
    for (const { body } of server.requests) expect(body.response_format.json_schema.schema.type).toBe('object');
  });

  it.each([true, false])('does not ask again for an answer that was cut or filtered (stream: %s)', async (stream) => {
    const cut = agentOn(true, [LOOK, { text: '{"city":"Ro', finish: 'length' }], { stream });
    await expect(cut.chat('a trip', { output: Trip })).rejects.toMatchObject({ code: 'TOKEN_LIMIT', partialText: '{"city":"Ro' });
    expect(cut.lastStopReason).toBe('length_truncated');
    const filtered = agentOn(true, [{ text: 'I cannot', finish: 'content_filter' }], { stream });
    await expect(filtered.chat('a trip', { output: Trip })).rejects.toMatchObject({ code: 'REFUSED', partialText: 'I cannot' });
    expect(server.requests).toHaveLength(3);
  });

  it.each([true, false])('reports a refusal in words, and does not ask again (stream: %s)', async (stream) => {
    const words = stream ? { delta: { refusal: 'I cannot do that.' }, finish_reason: null } : { message: { role: 'assistant', content: null, refusal: 'I cannot do that.' }, finish_reason: 'stop' };
    const refuse = jest.fn(async () => (stream
      ? new Response([{ choices: [{ index: 0, ...words }] }, { choices: [{ index: 0, delta: {}, finish_reason: 'stop' }] }].map((chunk) => `data: ${JSON.stringify(chunk)}\n\n`).join('') + 'data: [DONE]\n\n',
        { headers: { 'content-type': 'text/event-stream' } })
      : Response.json({ choices: [{ index: 0, ...words }] })));
    const agent = agentOn(true, [], { stream, fetch: refuse, maxGuardrailRetries: 1 });
    await expect(agent.chat('a trip', { output: Trip })).rejects.toMatchObject({ code: 'REFUSED', partialText: 'I cannot do that.' });
    expect(agent.lastStopReason).toBe('content_filtered');
    expect(refuse).toHaveBeenCalledTimes(1);
  });

  it('asks another model, which a tool chose, in its own way', async () => {
    const agent: Agent = agentOn(true, [{ tools: [{ name: 'switchModel', args: {} }] }, { text: 'Three days in Rome.' }, { text: ROME }], {
      tools: [function switchModel() { agent.switchModel('anthropic/claude-sonnet-5-5'); return 'done'; }],
    });
    expect(await agent.chat('a trip', { output: Trip })).toEqual(rome);
    expect(server.requests.map(({ protocol }) => protocol)).toEqual(['openai', 'anthropic', 'anthropic']);
  });

  it('an autonomous run still hears its completion promise, which has no place in the JSON', async () => {
    const agent = agentOn(true, [LOOK, { text: 'I looked. <promise>DONE</promise>' }, { text: ROME }], {
      autonomy: { mode: 'iterative', maxIterations: 3, completionPromise: 'DONE' }, stream: false,
    });
    expect(await agent.start('a trip', { output: Trip })).toEqual(rome);
    expect(agent.lastAutonomyResult).toMatchObject({ completionReason: 'promise', iterations: 1 });
    expect(sent()).toEqual([[true, false, false], [true, false, false], [false, true, false]]);
  });
});
