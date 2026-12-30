/** `createAgentLoop()`: several prompts to one loop, over a model on a local socket. */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { createAgentLoop } from '../../../src/ai/agent-loop';

let server: ModelServer;
const env = { ...process.env };
beforeEach(async () => {
  server = await startModelServer();
  process.env.OPENAI_BASE_URL = server.url;
  process.env.OPENAI_API_KEY = 'test';
});
afterEach(async () => {
  process.env = { ...env };
  await server.close();
});

const roles = (i: number) => server.requests[i].messages.map(({ role }) => role);
const call = { tools: [{ name: 'lookup', args: {} }] };
const lookup = { description: 'Looks it up', parameters: { type: 'object', properties: {} }, execute: async () => 'found' };

it('answers a second prompt, with the first as its context and with steps and usage of its own', async () => {
  server.setScript([{ text: 'first' }, { ...call }, { text: 'second' }]);
  const loop = createAgentLoop({ model: 'gpt-4o-mini', system: 'Be brief.', tools: { lookup } });
  const one = await loop.run('one');
  const two = await loop.run('two');
  expect([one.text, two.text]).toEqual(['first', 'second']);
  expect(roles(1)).toEqual(['system', 'user', 'assistant', 'user']);
  expect([one.steps.length, two.steps.length]).toEqual([1, 2]);
  expect(two.steps.map(({ stepNumber }) => stepNumber)).toEqual([1, 2]);
  expect(two.totalUsage.totalTokens).toBe(two.steps.reduce((sum, { usage }) => sum + usage.totalTokens, 0));
});

it('counts maxSteps for each prompt', async () => {
  server.setScript((_, index) => (index % 2 ? { text: 'done' } : { ...call }));
  const loop = createAgentLoop({ model: 'gpt-4o-mini', tools: { lookup }, maxSteps: 2 });
  for (const prompt of ['one', 'two', 'three']) expect((await loop.run(prompt)).text).toBe('done');
});

it('leaves out a call that got no result, which a provider would refuse', async () => {
  server.setScript([{ ...call }, { text: 'second' }]);
  const { execute: _, ...open } = lookup;
  const loop = createAgentLoop({ model: 'gpt-4o-mini', tools: { lookup: open as never } });
  expect((await loop.run('one')).steps[0].toolCalls).toHaveLength(1);
  expect((await loop.run('two')).text).toBe('second');
  expect(roles(1)).toEqual(['user', 'user']);
});

it('runs one prompt at a time', async () => {
  server.setScript(() => ({ text: 'x' }));
  const loop = createAgentLoop({ model: 'gpt-4o-mini' });
  const first = loop.run('one');
  await expect(loop.run('two')).rejects.toThrow('This loop is running. Wait for it, or make a second loop.');
  expect((await first).text).toBe('x');
  expect((await loop.run('two')).text).toBe('x');
});

it('step by step it works as before', async () => {
  server.setScript([{ ...call }, { text: 'done' }]);
  const loop = createAgentLoop({ model: 'gpt-4o-mini', tools: { lookup } });
  loop.addMessage({ role: 'user', content: 'Hello' });
  while (!loop.isComplete()) await loop.step();
  expect(loop.getResult()).toMatchObject({ text: 'done', steps: [{}, {}] });
  await expect(loop.step()).rejects.toThrow('already complete');
});
