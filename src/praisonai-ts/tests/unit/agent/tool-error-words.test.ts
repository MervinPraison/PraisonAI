/** What a tool that failed tells the model and the log, when an agent inside it could not reach its own model. */
import { createOpenAI } from '@ai-sdk/openai';
import { generateText } from 'ai';
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { Agent } from '../../../src/agent/simple';
import { toModelError } from '../../../src/llm/model-error';
import { Logger } from '../../../src/utils/logger';

const KEY = 'sk-test-0123456789abcdefghij';
let outer: ModelServer;
let inner: ModelServer;
let lines: string[];
beforeEach(async () => {
  outer = await startModelServer();
  inner = await startModelServer(() => ({ status: 400, error: { message: `Engine room 7 refused ${KEY}` } }));
  lines = [];
  for (const stream of ['log', 'warn', 'error'] as const) {
    jest.spyOn(console, stream).mockImplementation((...args: unknown[]) => { lines.push(args.map(String).join(' ')); });
  }
});
afterEach(async () => {
  jest.restoreAllMocks();
  Logger.setLevel('info');
  await outer.close();
  await inner.close();
});

const make = (url: string, more: object) => new Agent({ instructions: 'x', llm: 'gpt-4o-mini', apiKey: KEY, baseURL: url, stream: false, verbose: false, ...more } as any);
const toolMessage = () => outer.requests[1].messages.at(-1)!.content as string;

it.each([['asTool()', (a: Agent) => ({ tools: [a.asTool()] })], ['handoffs', (a: Agent) => ({ handoffs: [a] })]])('the model reads one plain sentence (%s)', async (_way, how) => {
  Logger.setLevel('debug');
  const helper = make(inner.url, { name: 'Helper' });
  const agent = make(outer.url, how(helper));
  outer.setScript((r) => (r.messages.at(-1)!.role === 'tool' ? { text: 'ok' }
    : { tools: [{ name: r.body.tools[0].function.name, args: { input: 'the secret plan', message: 'the secret plan' } }] }));
  await expect(agent.chat('hi')).resolves.toBe('ok');
  expect(toolMessage()).toBe('Error: The model call failed: format error (status 400).');
  expect(lines.join('\n')).toContain('Engine room 7'); // the log says all of it
  expect(lines.join('\n')).not.toContain(KEY);
});

it('a key in the words of any other tool is taken out for both', async () => {
  const agent = make(outer.url, { tools: [function lookup() { throw new Error(`Cannot open https://bob:hunter22@db.local with ${KEY}`); }] });
  outer.setScript([{ tools: [{ name: 'lookup', args: {} }] }, { text: 'ok' }]);
  await agent.chat('hi');
  expect(toolMessage()).toBe('Error: Cannot open https://[REDACTED]@db.local with [REDACTED]');
  expect(lines.join('\n')).toContain('Cannot open');
  expect(lines.join('\n')).not.toMatch(/hunter22|sk-test/);
});

it.each([0, 1])('a failed request of the AI SDK does not print the conversation (%i more tries)', async (maxRetries) => {
  inner.setScript(() => ({ status: 503, error: { message: 'down' } }));
  const model = createOpenAI({ apiKey: KEY, baseURL: inner.url }).chat('gpt-4o-mini');
  const thrown: any = await generateText({ model, prompt: 'the secret plan', maxRetries }).catch((error) => error);
  const error: any = toModelError(thrown, { provider: 'openai', model: 'gpt-4o-mini' });
  Logger.setLevel('debug');
  await Logger.error('failed', error);
  expect(`${JSON.stringify(error)} ${JSON.stringify(error.cause)} ${lines.join(' ')}`).not.toContain('the secret plan');
  const last = thrown.lastError ?? thrown;
  expect(JSON.stringify(last.requestBodyValues)).toContain('the secret plan'); // still there, by its name
});

it('an answer that is no JSON is cleaned before it is cut', async () => {
  const page = `${'x'.repeat(190)} ${KEY}`;
  inner.setScript(() => ({ raw: page }) as any);
  const fetch = async () => new Response(page, { headers: { 'content-type': 'application/json' } });
  const error: any = await make(inner.url, { fetch }).chat('hi').catch((e: unknown) => e);
  expect(error.message).toContain('did not send an answer of a model');
  expect(error.message).not.toContain('sk-test');
});
