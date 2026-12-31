/** EnhancedAgent over a real local model server: what the model is told, and what the caller gets. */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { EnhancedAgent, type EnhancedAgentConfig } from '../../../src/agent/enhanced';
import { Agent } from '../../../src/agent/simple';
import { tool } from '../../../src/tools/decorator';
import { z } from 'zod';

let server: ModelServer;
beforeAll(async () => { server = await startModelServer([]); });
afterAll(() => server.close());

const agentWith = (config: Partial<EnhancedAgentConfig> = {}) => new EnhancedAgent({
  instructions: 'Be brief.', llm: 'openai/gpt-4o-mini', apiKey: 'test', baseURL: server.url, verbose: false, ...config,
});
const start = (script: Parameters<ModelServer['setScript']>[0]) => {
  server.setScript(script);
  const before = server.requests.length;
  return () => server.requests.slice(before);
};
const add = tool({
  name: 'add',
  parameters: { type: 'object', properties: { a: { type: 'number' }, b: { type: 'number' } }, required: ['a', 'b'] },
  execute: async ({ a, b }: any) => a + b,
});
const callAdd = (a: number, id = 'c1') => ({ name: 'add', args: { a, b: 1 }, id });

it('runs a tool, answers, and keeps the trace, the session and the calls', async () => {
  const sent = start([{ tools: [callAdd(2)], usage: { prompt: 10, completion: 5 } }, { text: 'Three.', usage: { prompt: 20, completion: 2 } }]);
  const agent = agentWith({ tools: [add] });
  const result = await agent.chat('2 + 1?');

  expect(result).toMatchObject({ text: 'Three.', sessionId: agent.sessionId, toolCalls: [{ id: 'c1', function: { name: 'add' } }] });
  expect(sent()[1].messages.map(({ role }: any) => role)).toEqual(['system', 'user', 'assistant', 'tool']);
  expect(sent()[1].toolMessages).toEqual([expect.objectContaining({ tool_call_id: 'c1', content: '3' })]);
  // Every request of the turn counts.
  expect(result.usage).toEqual({ promptTokens: 30, completionTokens: 7, totalTokens: 37 });

  const session = agent.getSession();
  expect(session.messages.map(({ role, content }) => [role, content])).toEqual([['user', '2 + 1?'], ['assistant', 'Three.']]);
  const [trace] = session.runs[0].getTraces();
  expect(trace.status).toBe('completed');
  expect(trace.getChildren().map(({ name, status, attributes }) => [name, status, attributes.result])).toEqual([['tool:add', 'completed', '3']]);
});

it('tells the model about a tool that fails, is unknown, or got broken arguments, and the trace says so', async () => {
  const boom = tool({ name: 'boom', execute: async () => { throw new Error('kaboom'); } });
  const sent = start([{ tools: [{ name: 'boom', id: 'a' }, { name: 'nope', id: 'b' }, { name: 'add', args: '{"a": ', id: 'c' }] }, { text: 'Sorry.' }]);
  const agent = agentWith({ tools: [boom, add] });
  expect((await agent.chat('go')).text).toBe('Sorry.');
  expect(sent()[1].toolMessages.map((message: any) => message.content)).toEqual([
    'Error: kaboom', expect.stringMatching(/^Error: .*nope/), expect.stringMatching(/^Error: /),
  ]);
  expect(agent.getSession().runs[0].getTraces()[0].getChildren().map(({ name, status }) => [name, status]))
    .toEqual([['tool:boom', 'failed'], ['tool:nope', 'failed'], ['tool:add', 'failed']]);
});

it('sends no tool call without its result on the next question', async () => {
  const sent = start([{ tools: [callAdd(2)] }, { text: 'Three.' }, { text: 'Bye.' }]);
  const agent = agentWith({ tools: [add] });
  await agent.chat('2 + 1?');
  await agent.chat('Thanks');
  expect(sent()[2].messages.map(({ role, content, tool_calls }: any) => [role, content, tool_calls])).toEqual([
    ['system', 'Be brief.', undefined], ['user', '2 + 1?', undefined], ['assistant', 'Three.', undefined], ['user', 'Thanks', undefined],
  ]);
});

it('a tool that returns nothing still has a result for the model', async () => {
  const sent = start([{ tools: [{ name: 'quiet' }] }, { text: 'Done.' }]);
  await agentWith({ tools: [tool({ name: 'quiet', execute: () => undefined })] }).chat('go');
  expect(typeof sent()[1].toolMessages[0].content).toBe('string');
});

it('takes tools in every form, also an instance of a class', async () => {
  class Greeter {
    name = 'greet';
    private word = 'Hello';
    execute({ who }: any) { return `${this.word} ${who}`; }
  }
  const sent = start([{ tools: [{ name: 'greet', args: { who: 'Ada' }, id: 'a' }, { name: 'ping', id: 'b' }] }, { text: 'Done.' }]);
  await agentWith({ tools: [new Greeter(), function ping() { return 'pong'; }] }).chat('go');
  expect(sent()[1].toolMessages.map((message: any) => message.content)).toEqual(['Hello Ada', 'pong']);
});

it('answers without tools when the limit of rounds is reached', async () => {
  let at = 0;
  const sent = start(({ body }) => (body.tool_choice === 'none' || !body.tools ? { text: 'What I have so far.' } : { tools: [callAdd(at++, `c${at}`)] }));
  const result = await agentWith({ tools: [add], maxToolCalls: 2 }).chat('go');
  expect(result.text).toBe('What I have so far.');
  expect(result.toolCalls).toHaveLength(2);
  expect(sent()).toHaveLength(3);
});

it('ends a run that repeats one call with one result', async () => {
  const sent = start(({ body }) => (body.tool_choice === 'none' || !body.tools ? { text: 'It stays 3.' } : { tools: [callAdd(2)] }));
  expect((await agentWith({ tools: [add], maxToolCalls: 50 }).chat('go')).text).toBe('It stays 3.');
  expect(sent().length).toBeLessThan(12);
});

it('runs the calls of one round together', async () => {
  // Each waits for the other: one after the other they would never end.
  const waiting: Array<() => void> = [];
  const meet = (name: string) => tool({
    name, execute: () => new Promise((resolve) => { waiting.push(() => resolve(name)); if (waiting.length === 2) waiting.forEach((go) => go()); }),
  });
  const sent = start([{ tools: [{ name: 'left', id: 'l' }, { name: 'right', id: 'r' }] }, { text: 'Met.' }]);
  expect((await agentWith({ tools: [meet('left'), meet('right')] }).chat('go')).text).toBe('Met.');
  expect(sent()[1].toolMessages.map(({ tool_call_id: id, content }: any) => [id, content])).toEqual([['l', 'left'], ['r', 'right']]);
});

it('a cancelled chat stops its tool, asks the model nothing more and rejects', async () => {
  const stop = new AbortController();
  let seen: AbortSignal | undefined;
  const slow = tool({ name: 'slow', execute: (_: unknown, context) => { seen = context?.signal; stop.abort(new Error('enough')); return new Promise(() => undefined); } });
  const sent = start([{ tools: [{ name: 'slow' }] }]);
  const agent = agentWith({ tools: [slow] });
  await expect(agent.chat('go', { signal: stop.signal })).rejects.toThrow();
  expect(seen?.aborted).toBe(true);
  expect(sent()).toHaveLength(1);
  expect(agent.getSession().runs[0].status).toBe('failed');
});

describe('outputSchema', () => {
  const outputSchema = { type: 'object', properties: { sum: { type: 'number' } }, required: ['sum'], additionalProperties: false };

  it.each(['config', 'call'])('of the %s shapes the answer', async (place) => {
    const sent = start([{ text: '{"sum":3}' }]);
    const agent = agentWith(place === 'config' ? { outputSchema } : {});
    const result = await agent.chat('2 + 1?', place === 'call' ? { outputSchema } : {});
    expect(result).toMatchObject({ text: '{"sum":3}', structured: { sum: 3 } });
    expect(sent()[0].body.response_format?.type).toBe('json_schema');
  });

  // The built-in client, and the AI SDK.
  describe.each(['openai/gpt-4o-mini', 'openai-compatible/gpt-4o-mini'])('with %s', (llm) => {
    beforeAll(() => { (globalThis as any).AI_SDK_LOG_WARNINGS = false; });
    afterAll(() => { delete (globalThis as any).AI_SDK_LOG_WARNINGS; });

    it.each(['Ada', '123', 'true', '{"a":1}'])('gives the string %s as a string, and as JSON text', async (word) => {
      start([{ text: JSON.stringify(word) }]);
      expect(await agentWith({ llm, outputSchema: { type: 'string' } }).chat('who?')).toMatchObject({ text: JSON.stringify(word), structured: word });
    });

    it('throws when the answer does not fit, and keeps it out of the session', async () => {
      for (const schema of [outputSchema, z.object({ sum: z.number() })]) {
        start([{ text: '{"total":3}' }]);
        const agent = agentWith({ llm, outputSchema: schema });
        await expect(agent.chat('2 + 1?')).rejects.toMatchObject({ code: 'INVALID_OUTPUT', partialText: '{"total":3}' });
        expect(agent.getSession().messages.map(({ role }) => role)).toEqual(['user']);
      }
    });

    it('gives what a zod schema makes of the answer', async () => {
      start([{ text: '{"sum":3}' }]);
      const schema = z.object({ sum: z.number().transform(String), unit: z.string().default('m') });
      expect((await agentWith({ llm, outputSchema: schema }).chat('2 + 1?')).structured).toEqual({ sum: '3', unit: 'm' });
    });
  });
});

it('streams an answer without tools', async () => {
  start([{ text: 'one two', usage: { prompt: 3, completion: 2 } }]);
  const tokens: string[] = [];
  const result = await agentWith().chat('go', { stream: true, onToken: (token) => tokens.push(token) });
  expect(result.text).toBe('one two');
  expect(tokens.join('')).toBe('one two');
  expect(result.usage.totalTokens).toBe(5);
});

it('streams a structured answer in one piece, and no draft of it', async () => {
  const outputSchema = { type: 'object', properties: { sum: { type: 'number' } }, required: ['sum'] };
  const ask = async (config: Partial<EnhancedAgentConfig>) => {
    const tokens: string[] = [];
    await agentWith({ outputSchema, ...config }).chat('go', { stream: true, onToken: (token) => tokens.push(token) });
    return tokens;
  };
  start([{ text: '{"sum":3}' }]);
  expect(await ask({})).toEqual(['{"sum":3}']);
  start([{ tools: [callAdd(2)] }, { text: 'It is three.' }, { text: '{"sum":3}' }]);
  expect(await ask({ tools: [add] })).toEqual(['{"sum":3}']);
});

it('gives the text to onToken as it arrives, unless the settings or the call say no', async () => {
  const sent = start(() => ({ text: 'one two' }));
  const heard = async (config: object, options: object = {}) => {
    const tokens: string[] = [];
    await agentWith(config).chat('q', { onToken: (token: string) => { tokens.push(token); }, ...options });
    return tokens.join('');
  };
  expect(await heard({})).toBe('one two');
  expect(await heard({ stream: false })).toBe('');
  expect(await heard({ stream: false }, { stream: true })).toBe('one two');
  expect(await heard({ stream: true }, { stream: false })).toBe('');
  expect(sent().map(({ body }) => Boolean(body.stream))).toEqual([true, false, true, false]);
});

it('offers an Agent in `tools` as a tool, as Agent does', async () => {
  const spec = new Agent({ name: 'Spec', instructions: 'SPEC', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, verbose: false, stream: false });
  const sent = start(({ body, toolMessages }) => (body.messages[0].content.startsWith('SPEC') ? { text: 'from spec' }
    : toolMessages.length ? { text: 'done' } : { tools: [{ name: 'invoke_spec', args: { [Object.keys(body.tools[0].function.parameters.properties)[0]]: 'go' } }] }));
  expect((await agentWith({ tools: [spec as any] }).chat('hi')).text).toBe('done');
  expect(sent()).toHaveLength(3);
  expect(sent()[2].toolMessages[0].content).toContain('from spec');
});
