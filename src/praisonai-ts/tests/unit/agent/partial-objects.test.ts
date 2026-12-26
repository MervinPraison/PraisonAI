/** `partial` events: the answer to a schema as data, while the model still writes it. */
import { startModelServer, type ModelScript, type ModelServer, type ScriptedReply } from '../../helpers/http-model-server';
import { z } from 'zod/v4';
import { Agent, AgentTeam, Task, toUIMessageStreamResponse, type AgentEvent } from '../../../src/index';
import { OpenAIService } from '../../../src/llm/openai-service';

let server: ModelServer;
beforeEach(async () => { server = await startModelServer(); });
afterEach(() => server.close());
const serve = (script: ModelScript) => server.setScript(script);
const agent = (config: Record<string, unknown> = {}) =>
  new Agent({ instructions: 'Extract.', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, verbose: false, ...config } as any);

const Trip = z.object({ city: z.string(), days: z.array(z.string()).default([]) });
const PARIS = '{"city":"Paris","days":["sunny","rain"]}';
const paris = { city: 'Paris', days: ['sunny', 'rain'] };
const finish = { type: 'finish', text: PARIS, output: paris };

/** A reply whose pieces are sent one by one, each after a call of `next()`. */
function stepByStep(pieces: string[], reply: ScriptedReply = {}) {
  let next = () => {};
  async function* chunks() {
    for (const [i, piece] of pieces.entries()) {
      const asked = new Promise<void>((resolve) => { next = resolve; });
      yield piece;
      if (i < pieces.length - 1) await asked;
    }
  }
  return { reply: { ...reply, chunks: chunks() }, next: () => next() };
}

async function eventsOf(events: AsyncIterable<any>): Promise<any[]> {
  const all: any[] = [];
  for await (const event of events) all.push(event);
  return all;
}
const partialsOf = (events: any[]) => events.filter(({ type }) => type === 'partial').map(({ partial }) => partial);

it.each([{}, { api: 'responses' }])('gives the object as far as it is written, then the checked one (%j)', async (llm) => {
  const steps = stepByStep(['{"', 'city":"Pa', 'ris","days":["su', 'nny","rain"', ']}']);
  serve([steps.reply]);
  const events: AgentEvent[] = [];
  for await (const event of agent({ llm: { model: 'gpt-4o-mini', ...llm } }).streamEvents('hi', { output: Trip })) {
    events.push(event);
    steps.next();
  }
  expect(events).toEqual([
    { type: 'partial', partial: {} },
    { type: 'partial', partial: { city: 'Pa' } },
    { type: 'partial', partial: { city: 'Paris', days: ['su'] } },
    { type: 'partial', partial: paris },
    finish,
  ]);
  expect(server.requests).toHaveLength(1);
  expect(server.requests[0].stream).toBe(true);
  expect(JSON.stringify(server.requests[0].body)).toContain('"json_schema"');
});

it('gives them after tools ran, and does not take the text beside the tools for the object', async () => {
  serve([{ text: 'Let me {look}.', tools: [{ name: 'look', args: {} }] }, { text: 'It is {"city":"Rome"}.' }, { text: PARIS }]);
  const events = await eventsOf(agent({ tools: [function look() { return 'x'; }] }).streamEvents('hi', { output: Trip }));
  const partials = partialsOf(events);
  expect(partials.length).toBeGreaterThan(0);
  expect(partials[partials.length - 1]).toEqual(paris);
  expect(JSON.stringify(partials)).not.toContain('Rome');
  expect(events[events.length - 1]).toEqual(finish);
  expect(events.map(({ type }) => type).lastIndexOf('tool_result')).toBeLessThan(events.findIndex(({ type }) => type === 'partial'));
});

it('begins again with a second attempt', async () => {
  serve([{ text: '{"city":5,"days":["a","b"]}' }, { chunks: ['{"city":"Pa', PARIS.slice(11)] }]);
  const events = await eventsOf(agent({ maxGuardrailRetries: 1 }).streamEvents('hi', { output: Trip }));
  const retry = events.findIndex(({ type }) => type === 'retry');
  // What does not fit is shown too: a partial value is not checked.
  expect(partialsOf(events.slice(0, retry)).pop()).toEqual({ city: 5, days: ['a', 'b'] });
  const second = partialsOf(events.slice(retry));
  expect(second[0].city).toMatch(/^Pa/);
  expect(second.pop()).toEqual(paris);
  expect(events[events.length - 1]).toEqual(finish);
});

it.each(['reset', 'end'] as const)('asks for the whole answer when the connection breaks (%s), as it does without a stream', async (cutWith) => {
  serve([{ chunks: ['{"city":"Lon', 'don","days":['], cutAfter: 2, cutWith }, { text: PARIS }]);
  const events = await eventsOf(agent().streamEvents('hi', { output: Trip }));
  expect(partialsOf(events).pop()).toEqual({ city: 'London', days: [] });
  expect(events.pop()).toEqual(finish);
  expect(events.every(({ type }) => type === 'partial')).toBe(true);
  expect(server.requests.map(({ stream }) => stream)).toEqual([true, false]);
});

it('gives an error, and no answer, when the connection breaks and nothing may be sent again', async () => {
  serve([{ chunks: ['{"city":"Lon', 'don","days":['], cutAfter: 2 }]);
  const events = await eventsOf(agent({ retry: { maxRetries: 0 } }).streamEvents('hi', { output: Trip }));
  expect(partialsOf(events).pop()).toEqual({ city: 'London', days: [] });
  expect(events.pop()).toMatchObject({ type: 'error', error: { partialText: '{"city":"London","days":[' } });
  expect(events.every(({ type }) => type === 'partial')).toBe(true);
});

it('ends with the error of an answer that does not fit, is cut or is refused', async () => {
  serve([{ text: '{"town":"Paris"}' }]);
  let events = await eventsOf(agent().streamEvents('hi', { output: Trip }));
  expect(partialsOf(events).pop()).toEqual({ town: 'Paris' });
  expect(events[events.length - 1]).toMatchObject({ type: 'error', error: { code: 'INVALID_OUTPUT' } });

  serve([{ text: '{"city":"Par', finish: 'length' }]);
  events = await eventsOf(agent().streamEvents('hi', { output: Trip }));
  expect(partialsOf(events).pop()).toEqual({ city: 'Par' });
  expect(events[events.length - 1]).toMatchObject({ type: 'error', error: { code: 'TOKEN_LIMIT' } });
  expect(events.some(({ type }) => type === 'finish')).toBe(false);
});

it('says that the model refused, as it does without a stream', async () => {
  const chunk = (delta: object, finish_reason: string | null) => `data: ${JSON.stringify({ choices: [{ index: 0, delta, finish_reason }] })}\n\n`;
  const fetch = async () => new Response(`${chunk({ refusal: 'I cannot help.' }, null)}${chunk({}, 'stop')}data: [DONE]\n\n`, { headers: { 'content-type': 'text/event-stream' } });
  expect(await eventsOf(agent({ fetch }).streamEvents('hi', { output: Trip }))).toMatchObject([{ type: 'error', error: { code: 'REFUSED', partialText: 'I cannot help.' } }]);
});

it('stops with the caller', async () => {
  const stop = new AbortController();
  const steps = stepByStep(['{"city":"Pa', 'ris"', '}']);
  serve([steps.reply]);
  const events: AgentEvent[] = [];
  for await (const event of agent().streamEvents('hi', { output: Trip, signal: stop.signal })) {
    events.push(event);
    stop.abort();
  }
  expect(events).toMatchObject([{ type: 'partial', partial: { city: 'Pa' } }, { type: 'error', error: { code: 'CANCELLED' } }]);
  await server.waitForAborts(1);
  steps.next();

  const again = stepByStep(['{"city":"Pa', 'ris"', '}']);
  serve([again.reply]);
  for await (const event of agent().streamEvents('hi', { output: Trip })) { expect(event.type).toBe('partial'); break; }
  await server.waitForAborts(2);
  again.next();
});

it('gives a slow reader the newest value, not every one', async () => {
  const words = Array.from({ length: 200 }, (_, i) => `w${i} `);
  serve([{ chunks: ['{"city":"', ...words, '"}'] }]);
  let written = () => {};
  const whole = new Promise<void>((resolve) => { written = resolve; });
  const partials: unknown[] = [];
  for await (const event of agent({ hooks: { post_llm_call: () => { written(); } } }).streamEvents('hi', { output: Trip })) {
    if (event.type !== 'partial') continue;
    partials.push(event.partial);
    await whole;
  }
  expect(partials.length).toBeLessThan(4);
  expect(partials.pop()).toEqual({ city: words.join('') });
});

it.each<[string, Record<string, unknown>, ModelScript]>([
  ['stream: false', { stream: false }, () => ({ text: PARIS })],
  ['Claude, which gives the object whole', { llm: 'anthropic/claude-sonnet-4-5' }, () => ({ text: PARIS })],
])('gives only `finish` with %s', async (_, config, script) => {
  serve(script);
  expect(await eventsOf(agent(config).streamEvents('hi', { output: Trip }))).toEqual([finish]);
});

it('does not stream for a caller that sees only the whole answer', async () => {
  serve(() => ({ text: PARIS }));
  expect(await eventsOf(agent().stream('hi', { output: Trip }))).toEqual([PARIS]);
  expect(await agent().start('hi', { output: Trip })).toEqual(paris);
  await eventsOf(agent().streamEvents('hi', { outputJson: z.toJSONSchema(Trip) }));
  expect(server.requests.map(({ stream }) => stream)).toEqual([false, false, false]);

  const task = new Task({ description: 'Plan.', agent: agent(), output: Trip });
  const events = await eventsOf(new AgentTeam({ agents: [task.agent as any], tasks: [task], verbose: false } as any).streamEvents());
  expect(events.map(({ type }) => type)).not.toContain('partial');
  expect(task.value).toEqual(paris);
});

it('asks a server that cannot stream a structured answer for the whole one, and remembers it', async () => {
  serve(({ stream }) => (stream
    ? { status: 400, error: { message: 'Streaming is not supported with structured outputs.' } }
    : { text: PARIS }));
  const a = agent();
  expect(await eventsOf(a.streamEvents('hi', { output: Trip }))).toEqual([{ type: 'partial', partial: paris }, finish]);
  await eventsOf(a.streamEvents('again', { output: Trip }));
  expect(server.requests.map(({ stream }) => stream)).toEqual([true, false, false]);

  serve(() => ({ status: 400, error: { message: 'No such model.' } }));
  expect(await eventsOf(agent().streamEvents('hi', { output: Trip }))).toMatchObject([{ type: 'error', error: { message: expect.stringContaining('No such model') } }]);
  expect(server.requests).toHaveLength(4);
});

it.each<[string, ScriptedReply]>([
  ['says so with another status', { status: 501, error: { message: 'Streaming is not implemented.' } }],
  ['sends the answer in one piece all the same', { body: { choices: [{ index: 0, message: { role: 'assistant', content: PARIS }, finish_reason: 'stop' }] } }],
])('gives the answer of a server that cannot stream and %s', async (_, refusal) => {
  serve(({ stream }) => (stream ? { ...refusal, headers: { 'retry-after-ms': '1' } } : { text: PARIS }));
  const a = agent();
  expect((await eventsOf(a.streamEvents('hi', { output: Trip }))).pop()).toEqual(finish);
  const { length } = server.requests;
  expect((await eventsOf(a.streamEvents('again', { output: Trip }))).pop()).toEqual(finish);
  expect(server.requests.slice(length).map(({ stream }) => stream)).toEqual([false]);
});

it('streams again after a server was down that speaks of streams', async () => {
  let down = true;
  serve(() => (down ? { status: 503, error: { message: 'Streaming backend temporarily unavailable' } } : { text: PARIS }));
  const a = agent({ retry: { maxRetries: 0 } });
  expect((await eventsOf(a.streamEvents('hi', { output: Trip }))).pop()).toMatchObject({ type: 'error' });
  expect(server.requests).toHaveLength(1);
  down = false;
  await eventsOf(a.streamEvents('hi', { output: Trip }));
  expect(server.requests[1].stream).toBe(true);
});

it('takes no error of a gateway for a server that cannot stream', async () => {
  serve(() => ({ status: 400, error: { message: 'The upstream model is gone.' } }));
  expect(await eventsOf(agent().streamEvents('hi', { output: Trip }))).toMatchObject([{ type: 'error' }]);
  expect(server.requests).toHaveLength(1);
});

it('takes a list out of the object that OpenAI needs around it, also for hooks and history', async () => {
  serve([{ chunks: ['{"final_answer":["x",', '"y"', ']}'] }]);
  const hooked: unknown[] = [];
  const a = agent({ hooks: { post_llm_call: ({ response }: any) => { hooked.push(response); } } });
  const events = await eventsOf(a.streamEvents('hi', { output: z.array(z.string()) }));
  expect(partialsOf(events).pop()).toEqual(['x', 'y']);
  expect(JSON.stringify(events)).not.toContain('final_answer');
  expect(events[events.length - 1]).toEqual({ type: 'finish', text: '["x","y"]', output: ['x', 'y'] });
  expect(server.requests[0].body.response_format.json_schema.schema).toMatchObject({ type: 'object', required: ['final_answer'] });
  expect(hooked).toEqual(['["x","y"]']);
  expect(a.getHistory().map(({ content }) => content)).toEqual(['hi', '["x","y"]']);
});

it('sends useChat no event that it does not know, and shows the answer', async () => {
  serve([{ text: PARIS }]);
  const body = await toUIMessageStreamResponse(agent().streamEvents('hi', { output: Trip })).text();
  const chunks = body.split('\n\n').filter((line) => line.startsWith('data: {')).map((line) => JSON.parse(line.slice(6)));
  expect(chunks.map(({ type }) => type)).toEqual(['start', 'start-step', 'text-start', 'text-delta', 'text-end', 'finish-step', 'finish']);
  expect(chunks[3].delta).toBe(PARIS);
});

it('keeps the wrapper in the pieces of the service itself, and out of its answer', async () => {
  serve([{ text: '{"final_answer":7}' }]);
  const service = new OpenAIService('gpt-4o-mini', { apiKey: 'test', baseURL: server.url });
  const pieces: string[] = [];
  const { content } = await service.streamChatWithTools([{ role: 'user', content: 'hi' }], undefined, undefined, (piece) => pieces.push(piece), undefined,
    { type: 'json_schema', json_schema: { name: 'n', schema: { type: 'integer' } } });
  expect(content).toBe('7');
  expect(pieces.join('')).toBe('{"final_answer":7}');
});
