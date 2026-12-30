/**
 * What has to work with the real services of OpenAI, Claude and Gemini.
 *
 * They compare facts, such as a name in the answer, and never whole sentences: a
 * model words an answer anew each time. Never print a key, a header or a request
 * here. The log of a workflow is public.
 */
import { inspect } from 'node:util';
import { deflateSync } from 'node:zlib';
import { createOpenAI } from '@ai-sdk/openai';
import {
  AgentTeam, aiGenerateObject, aiGenerateText, aiStreamText, LLMError, tool,
  type Agent, type AgentEvent, type AgentOptions, type LLMConfig,
} from '../../src';
import { ANSWER_TOKENS, clientsAsked, isReady, liveAgent } from './live-agent';
import { NO_SUCH_MODEL, PROVIDERS, type ProviderId } from './spending';

const WRONG_KEY = 'sk-wrong-key-of-a-live-test';

const Person = {
  type: 'object', additionalProperties: false, required: ['name', 'age'],
  properties: { name: { type: 'string' }, age: { type: 'integer' } },
};
const Weather = {
  type: 'object', additionalProperties: false, required: ['city', 'degrees'],
  properties: { city: { type: 'string' }, degrees: { type: 'integer' } },
};

/** The tool that most cases use, and the cities it was asked for. */
function thermometer() {
  const cities: string[] = [];
  const get_temperature = tool({
    name: 'get_temperature',
    description: 'The temperature in one city now.',
    parameters: { type: 'object', additionalProperties: false, required: ['city'], properties: { city: { type: 'string', description: 'Name of the city, such as Rome' } } },
    execute: async ({ city }: { city: string }) => {
      cities.push(city);
      return `It is ${/oslo/i.test(city) ? 5 : 21} degrees in ${city}.`;
    },
  });
  return { cities, get_temperature };
}

/** A picture of one colour, as a data URI. */
function picture(red: number, green: number, blue: number, size = 64): string {
  const crc = (bytes: Buffer) => {
    let sum = ~0;
    for (const byte of bytes) {
      sum ^= byte;
      for (let bit = 0; bit < 8; bit++) sum = (sum >>> 1) ^ (sum & 1 ? 0xedb88320 : 0);
    }
    return ~sum >>> 0;
  };
  const part = (name: string, content: Buffer) => {
    const named = Buffer.concat([Buffer.from(name), content]);
    const [length, sum] = [Buffer.alloc(4), Buffer.alloc(4)];
    length.writeUInt32BE(content.length);
    sum.writeUInt32BE(crc(named));
    return Buffer.concat([length, named, sum]);
  };
  const head = Buffer.alloc(13);
  head.writeUInt32BE(size, 0);
  head.writeUInt32BE(size, 4);
  head.set([8, 2], 8); // 8 bits for each of three colours
  const row = Buffer.concat([Buffer.from([0]), ...Array.from({ length: size }, () => Buffer.from([red, green, blue]))]);
  const png = Buffer.concat([
    Buffer.from('89504e470d0a1a0a', 'hex'), part('IHDR', head),
    part('IDAT', deflateSync(Buffer.concat(Array.from({ length: size }, () => row)))), part('IEND', Buffer.alloc(0)),
  ]);
  return `data:image/png;base64,${png.toString('base64')}`;
}

async function piecesOf(stream: AsyncIterable<string>): Promise<string[]> {
  const pieces: string[] = [];
  for await (const piece of stream) pieces.push(piece);
  return pieces;
}

/** The error of a call that has to fail. */
async function failureOf(call: Promise<unknown>): Promise<LLMError & { status?: number }> {
  return call.then(() => { throw new Error('The call did not fail.'); }, (error) => {
    expect(error).toBeInstanceOf(LLMError);
    return error;
  });
}

export function testProvider(provider: ProviderId): void {
  const { label, model } = PROVIDERS[provider];

  (isReady(provider) ? describe : describe.skip)(label, () => {
    describe('own client', () => {
      const agent = (options: AgentOptions = {}, settings: Partial<LLMConfig> = {}) =>
        liveAgent(provider, { llm: { model: `${provider}/${model}`, maxTokens: ANSWER_TOKENS, ...settings }, ...options });

      afterEach(() => expect(clientsAsked()).toEqual(['own']));
      basics(provider, agent, `${provider}/${NO_SUCH_MODEL}`);
      more(provider, agent);
    });

    describe('AI SDK', () => {
      // An agent asks OpenAI through the AI SDK only when it is given a model object.
      const named = (id: string, apiKey?: string): LLMConfig['model'] | object =>
        (provider === 'openai' ? createOpenAI({ ...(apiKey ? { apiKey } : {}) })(id) : `${provider}/${id}`);
      const agent = ({ apiKey, ...options }: AgentOptions = {}, settings: Partial<LLMConfig> = {}) =>
        liveAgent(provider, {
          llm: { model: named(model, apiKey), maxTokens: ANSWER_TOKENS, ...settings } as AgentOptions['llm'],
          ...(apiKey && provider !== 'openai' ? { apiKey } : {}), ...options,
        });

      beforeAll(() => { process.env.PRAISONAI_BACKEND = 'ai-sdk'; });
      afterAll(() => { delete process.env.PRAISONAI_BACKEND; });
      afterEach(() => expect(clientsAsked()).toEqual(['ai-sdk']));
      basics(provider, agent, named(NO_SUCH_MODEL) as string);
      functions(`${provider}/${model}`);
    });
  });
}

type MakeAgent = (options?: AgentOptions, settings?: Partial<LLMConfig>) => Agent;

/** What both ways to a model have to do. */
function basics(provider: ProviderId, agent: MakeAgent, noSuchModel: string): void {
  it('answers, and counts the tokens and the cost', async () => {
    const calm = agent({ instructions: 'Be very brief.', stream: false });
    expect(await calm.chat('What is 2 + 2? Answer with the number only.')).toMatch(/\b4\b/);
    expect(calm.lastStopReason).toBe('completed');
    const { tokensIn, tokensOut, cost, llmCalls } = calm.costSummary;
    expect(llmCalls).toBe(1);
    expect(Math.min(tokensIn, tokensOut, cost)).toBeGreaterThan(0);
  });

  it('streams the answer in pieces', async () => {
    const quick = agent({ instructions: 'Follow the request exactly.' });
    const pieces = await piecesOf(quick.stream('Write the numbers from 1 to 60 in digits, separated by spaces, and nothing else.'));
    expect(pieces.length).toBeGreaterThan(1);
    expect(pieces.join('')).toBe(quick.getResult());
    expect(pieces.join('').match(/\d+/g)).toEqual(Array.from({ length: 60 }, (_, i) => String(i + 1)));
    expect(quick.costSummary.tokensOut).toBeGreaterThan(0);
  });

  it('calls a tool and uses its result', async () => {
    const { cities, get_temperature } = thermometer();
    const helper = agent({ instructions: 'Use get_temperature for temperatures.', tools: [get_temperature], stream: false });
    expect(await helper.chat('How many degrees is it in Paris?')).toMatch(/\b21\b/);
    expect(cities).toEqual([expect.stringMatching(/paris/i)]);
  });

  it('calls a tool while it streams', async () => {
    const { cities, get_temperature } = thermometer();
    const helper = agent({ instructions: 'Use get_temperature for temperatures.', tools: [get_temperature] });
    const events: AgentEvent[] = [];
    for await (const event of helper.streamEvents('How many degrees is it in Oslo?')) events.push(event);
    const types = events.map(({ type }) => type);
    expect(events.find(({ type }) => type === 'tool_call')).toMatchObject({ name: 'get_temperature', args: { city: expect.stringMatching(/oslo/i) } });
    expect(events.find(({ type }) => type === 'tool_result')).toMatchObject({ ok: true, output: expect.stringContaining('5 degrees') });
    expect(types.indexOf('tool_result')).toBeGreaterThan(types.indexOf('tool_call'));
    expect(types.lastIndexOf('text')).toBeGreaterThan(types.indexOf('tool_result'));
    expect(events[events.length - 1]).toMatchObject({ type: 'finish', text: expect.stringMatching(/\b5\b/) });
    expect(cities).toHaveLength(1);
  });

  it('gives an object that fits a schema', async () => {
    const reader = agent({ instructions: 'Read out the person.' });
    expect(await reader.start('Ada Lovelace was 36 years old.', { output: Person })).toEqual({ name: 'Ada Lovelace', age: 36 });
  });

  it('calls a tool and gives its result as an object', async () => {
    const { cities, get_temperature } = thermometer();
    const helper = agent({ instructions: 'Use get_temperature for temperatures.', tools: [get_temperature] });
    const answer = await helper.start('How many degrees is it in Paris?', { output: Weather });
    expect(answer).toEqual({ city: expect.stringMatching(/paris/i), degrees: 21 });
    expect(cities).toHaveLength(1);
  });

  it('stops in the middle of a stream, and answers again', async () => {
    const stop = new AbortController();
    const counter = agent({ instructions: 'Follow the request exactly.' });
    let text = '';
    const error = await failureOf((async () => {
      for await (const piece of counter.stream('Write the numbers from 1 to 400 in digits, separated by spaces, and nothing else.', { signal: stop.signal })) {
        text += piece;
        stop.abort();
      }
    })());
    expect(error).toMatchObject({ name: 'AbortError', code: 'CANCELLED' });
    expect(counter.lastStopReason).toBe('cancelled');
    expect(text).toMatch(/\d/);
    expect(await counter.chat('What is 2 + 2? Answer with the number only.')).toMatch(/\b4\b/);
  });

  it('says that a key is wrong, without the key', async () => {
    const error = await failureOf(agent({ apiKey: WRONG_KEY, stream: false }).chat('Hello'));
    expect(error.errorCategory).toMatch(/^auth/);
    // Google answers a wrong key with 400 and "API key not valid".
    expect(provider === 'google' ? [400, 401, 403] : [401]).toContain(error.status);
    expect(`${error.message} ${error.stack} ${JSON.stringify(error)} ${inspect(error, { depth: 8 })}`).not.toContain(WRONG_KEY);
  });

  it('says that there is no such model', async () => {
    const error = await failureOf(agent({ stream: false }, { model: noSuchModel }).chat('Hello'));
    expect(error.errorCategory).toBe('model_not_found');
    // OpenAI may say it with 400 on /v1/responses.
    expect(provider === 'openai' ? [400, 404] : [404]).toContain(error.status);
    expect(error.message).toContain(NO_SUCH_MODEL);
  });
}

/** What the package itself adds. One way to the model is enough. */
function more(provider: ProviderId, agent: MakeAgent): void {
  it('remembers the conversation', async () => {
    const friend = agent({ instructions: 'Be very brief.', stream: false });
    await friend.chat('My name is Ana. Answer with OK.');
    expect(await friend.chat('What is my name? Answer with the name only.')).toMatch(/\bAna\b/);
  });

  it('streams other scripts and emoji intact', async () => {
    const line = 'வணக்கம் உலகம் · こんにちは世界 · Привет, мир · مرحبا · 👩‍🚀 🇮🇳 👍🏽 · naïve café';
    const parrot = agent({ instructions: 'Follow the request exactly.' });
    const pieces = await piecesOf(parrot.stream(`Repeat exactly this line, and nothing else:\n${line}`));
    expect(pieces.join('').normalize()).toContain(line.normalize());
    expect(pieces.join('')).not.toContain('\uFFFD');
    expect(pieces.join('')).toBe(parrot.getResult());
  });

  it('calls two tools in one step', async () => {
    const { cities, get_temperature } = thermometer();
    const helper = agent({
      instructions: 'Use get_temperature for temperatures. When you need several cities, call it for all of them in the same step.',
      tools: [get_temperature], stream: false,
    });
    const outcome = await helper.run('How many degrees is it in Paris, and how many in Oslo?', { returnOutcome: true });
    const calls = outcome.steps![0].toolCalls;
    expect(calls).toHaveLength(2);
    expect(new Set(calls.map(({ callId }) => callId)).size).toBe(2);
    expect(cities.map((city) => city.toLowerCase()).sort()).toEqual(['oslo', 'paris']);
    expect(outcome.text).toMatch(/\b21\b/);
    expect(outcome.text).toMatch(/\b5\b/);
  });

  it('reads a long tool result to its end', async () => {
    const orders = Array.from({ length: 160 }, (_, i) => `Order ${i + 1}: 3 boxes of tea for the shop in street ${i * 7 + 2}, state ${i + 1 === 150 ? 'LOST-77' : 'SENT-10'}.`);
    const list_orders = tool({ name: 'list_orders', description: 'All orders of this week.', parameters: { type: 'object', properties: {} }, execute: async () => orders.join('\n') });
    const clerk = agent({ instructions: 'Use list_orders for questions about orders.', tools: [list_orders], stream: false });
    expect(await clerk.chat('What is the state of order 150? Answer with the state only.')).toContain('LOST-77');
  });

  it('says that the token limit cut the answer', async () => {
    // Gemini may think a little all the same, and end within 16 tokens before the first word.
    const outcome = await agent({ reasoningEffort: 'off', stream: false }, { maxTokens: provider === 'google' ? 64 : 16 })
      .run('Write the numbers from 1 to 200 in digits, separated by spaces.', { returnOutcome: true });
    expect(outcome.stopReason).toBe('length_truncated');
  });

  it('thinks first, and goes on after a tool call', async () => {
    const { cities, get_temperature } = thermometer();
    const sent: string[] = [];
    const thinker = agent({
      instructions: 'Use get_temperature for temperatures.', tools: [get_temperature], reasoningEffort: 'low',
      fetch: (input, init) => { sent.push(String(init?.body)); return fetch(input, init); },
      // On Chat Completions, GPT-6 Luna takes no tools while it thinks.
    }, { maxTokens: 1500, ...(provider === 'openai' ? { api: 'responses' as const } : {}) });
    expect(await thinker.chat('How many degrees warmer is it in Paris than in Oslo?')).toMatch(/\b16\b/);
    expect(cities).toHaveLength(2);
    expect(sent.every((body) => /"(effort|thinkingLevel)":"low"/.test(body))).toBe(true);
  });

  it('sees a picture', async () => {
    const answer = await agent({ stream: false }).chat('Which colour fills this picture? Answer with one word.', { attachments: [picture(230, 20, 20)] });
    expect(answer).toMatch(/\bred\b/i);
  });

  it('answers from its knowledge, without embeddings', async () => {
    const clerk = agent({
      instructions: 'Answer from what you are given.', stream: false,
      knowledge: ['The office dog of Fennwick Ltd is called Biscuit.', 'The canteen of Fennwick Ltd closes at three.'],
    });
    expect(await clerk.chat('What is the name of the office dog of Fennwick Ltd?')).toContain('Biscuit');
  });

  it('passes the answer on in a team of two', async () => {
    const [first, second] = ['Counter', 'Multiplier'].map((name) => agent({ name, instructions: 'Answer with one number and nothing else.', stream: false }));
    const team = new AgentTeam({
      agents: [first, second], verbose: false,
      tasks: ['How many days does one week have?', 'Multiply the number of the previous task by 6.'],
    });
    const answers = await team.start();
    expect(answers).toEqual([expect.stringMatching(/\b7\b/), expect.stringMatching(/\b42\b/)]);
  });

  it('hands the conversation to another agent', async () => {
    // The goal describes the transfer to Desk. Without one its text would be the instructions, with the code.
    const booking = agent({
      name: 'Booking', goal: 'Answer questions about bookings.', stream: false,
      instructions: 'You answer questions about bookings. The booking code is KX-417.',
    });
    const askedByDesk: string[] = [];
    const desk = agent({
      name: 'Desk', instructions: 'You know nothing about bookings. Transfer such questions to Booking, and pass on its answer.',
      handoffs: [booking], stream: false,
      fetch: (input, init) => { askedByDesk.push(String(init?.body)); return fetch(input, init); },
    });
    const outcome = await desk.run('What is my booking code?', { returnOutcome: true });
    expect(outcome.steps!.flatMap(({ toolCalls }) => toolCalls.map(({ name }) => name))).toEqual(['transfer_to_booking']);
    // Desk could not have known the code without the transfer.
    expect(['transfer_to_booking', 'KX-417'].map((words) => askedByDesk[0].includes(words))).toEqual([true, false]);
    expect(outcome.text).toContain('KX-417');
    expect(booking.costSummary.llmCalls).toBe(1);
  });
}

/** The functions of `praisonai/ai`. */
function functions(model: string): void {
  it('aiGenerateText answers', async () => {
    const { text, usage } = await aiGenerateText({ model, maxTokens: ANSWER_TOKENS, prompt: 'What is 2 + 2? Answer with the number only.' });
    expect(text).toMatch(/\b4\b/);
    expect(usage.completionTokens).toBeGreaterThan(0);
  });

  it('aiStreamText streams', async () => {
    const { textStream } = await aiStreamText({ model, maxTokens: ANSWER_TOKENS, prompt: 'Write the numbers from 1 to 60 in digits, separated by spaces, and nothing else.' });
    const pieces = await piecesOf(textStream);
    expect(pieces.length).toBeGreaterThan(1);
    expect(pieces.join('')).toMatch(/^\W*1\D+2\D+3\D[^]*\D60\W*$/);
  });

  it('aiGenerateObject gives an object', async () => {
    const { object } = await aiGenerateObject({ model, maxTokens: ANSWER_TOKENS, schema: Person, prompt: 'Read out the person: Ada Lovelace was 36 years old.' });
    expect(object).toEqual({ name: 'Ada Lovelace', age: 36 });
  });
}
