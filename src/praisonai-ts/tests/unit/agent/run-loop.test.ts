/** The loop of a run and its two ways to a model, without an Agent around them. */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { z } from 'zod';
import { RepeatGuard } from '../../../src/agent/features/step-limit';
import { providerPort, servicePort } from '../../../src/agent/loop/model-port';
import { runLoop, type LoopInput } from '../../../src/agent/loop/run-loop';
import type { ModelReply, ModelRequest } from '../../../src/agent/loop/types';
import { OpenAIService } from '../../../src/llm/openai-service';

const look = { type: 'function', function: { name: 'look', description: 'Look.', parameters: { type: 'object', properties: {} } } };
const call = (id: string) => ({ id, type: 'function', function: { name: 'look', arguments: '{}' } });
const schema = { type: 'object', properties: { city: { type: 'string' } } };

/** Runs the loop against `replies`, and says what it asked, with the messages as they were then. */
async function loop(replies: ModelReply[], input: Partial<LoopInput> = {}) {
  const asked: ModelRequest[] = [];
  const left = [...replies];
  const messages = [{ role: 'user', content: 'go' }];
  const end = runLoop({
    port: { ask: async (request) => { asked.push({ ...request, messages: [...request.messages] }); return left.shift()!; } },
    messages,
    maxRounds: 5,
    repeats: new RepeatGuard(),
    runTools: async (calls) => calls.map(({ id }) => ({ role: 'tool', tool_call_id: id, content: 'seen' })),
    ...input,
  });
  return { end, asked, messages };
}

describe('runLoop', () => {
  it('asks once without tools, and leaves the messages alone', async () => {
    const { end, asked, messages } = await loop([{ text: 'Hi', finishReason: 'stop' }], { schema, temperature: 0.2 });
    expect(await end).toEqual({ text: 'Hi', finishReason: 'stop', stopReason: 'completed', atLimit: false });
    expect(asked).toMatchObject([{ schema, temperature: 0.2 }]);
    expect(messages).toHaveLength(1);
  });

  it('runs tools until the model answers, then asks for the schema without them', async () => {
    const replies: ModelReply[] = [];
    const answers: ModelReply[] = [{ text: '', toolCalls: [call('a')] }, { text: 'Paris' }, { text: '{"city":"Paris"}', decoded: false }];
    const { end, asked, messages } = await loop(answers, { tools: [look], toolChoice: 'required', schema, replies });
    expect(await end).toMatchObject({ text: '{"city":"Paris"}', decoded: false, stopReason: 'completed' });
    expect(asked.map((r) => [r.toolChoice, Boolean(r.tools), Boolean(r.schema)])).toEqual([['required', true, false], ['auto', true, false], [undefined, false, true]]);
    expect(messages.map((m) => m.role)).toEqual(['user', 'assistant', 'tool', 'assistant']);
    expect(replies).toEqual(answers);
  });

  it('runs no tool of the last reply, and says that it was the limit', async () => {
    const { end, asked } = await loop([{ text: 'One.', toolCalls: [call('a')] }, { text: ' ', toolCalls: [call('b')] }], { tools: [look], maxRounds: 1 });
    expect(await end).toMatchObject({ text: 'One.', stopReason: 'max_steps', atLimit: true });
    expect(asked[1]).toMatchObject({ toolChoice: 'none', wrapUp: true });
  });

  it('counts the calls of an earlier attempt', async () => {
    const { end, asked } = await loop([{ text: 'enough' }], { tools: [look], maxRounds: 2, roundsDone: 2 });
    expect(await end).toMatchObject({ text: 'enough', stopReason: 'max_steps' });
    expect(asked[0].wrapUp).toBe(true);
  });

  it('does not ask again once it is cancelled between two rounds', async () => {
    const controller = new AbortController();
    const { end, asked } = await loop([{ text: '', toolCalls: [call('a')] }], {
      tools: [look], signal: controller.signal, afterRound: () => controller.abort(new Error('enough')),
    });
    await expect(end).rejects.toMatchObject({ name: 'AbortError', code: 'CANCELLED', cause: new Error('enough') });
    expect(asked).toHaveLength(1);
  });

  it('runs no tool for a reply that came after the cancel, and keeps its text', async () => {
    const controller = new AbortController();
    const runTools = jest.fn();
    const { end } = await loop([], {
      port: { ask: async () => { controller.abort(); return { text: 'late', toolCalls: [call('a')] }; } },
      tools: [look], signal: controller.signal, runTools,
    });
    await expect(end).rejects.toMatchObject({ code: 'CANCELLED', partialText: 'late' });
    expect(runTools).not.toHaveBeenCalled();
  });

  it('says CANCELLED also while tools run, and leaves another failure of theirs alone', async () => {
    const controller = new AbortController();
    const reply = () => [{ text: 'Let me look.', toolCalls: [call('a')] }];
    const cancelled = await loop(reply(), {
      tools: [look], signal: controller.signal, runTools: async () => { controller.abort('enough'); throw controller.signal.reason; },
    });
    await expect(cancelled.end).rejects.toMatchObject({ name: 'AbortError', code: 'CANCELLED', cause: 'enough', partialText: 'Let me look.' });
    const broken = new Error('broken');
    const { end } = await loop(reply(), { tools: [look], signal: new AbortController().signal, runTools: async () => { throw broken; } });
    await expect(end).rejects.toBe(broken);
  });

  it('gives a call an id when it has none, or that of another call of the reply', async () => {
    const calls = [call('a'), call(''), call('a'), { ...call(''), id: undefined as any }];
    const replies: ModelReply[] = [];
    const { end, messages } = await loop([{ text: '', toolCalls: calls }, { text: 'done' }], { tools: [look], replies });
    await end;
    const given: any[] = (messages[1] as any).tool_calls;
    // The first is the same object: a provider remembers its thinking by it.
    expect(given[0]).toBe(calls[0]);
    for (const { id } of given.slice(1)) expect(id).toMatch(/^call_[0-9a-f]{32}$/);
    const ids = given.map(({ id }) => id);
    expect(new Set(ids).size).toBe(4);
    expect(messages.slice(2, 6).map((m: any) => m.tool_call_id)).toEqual(ids);
    expect(replies[0].toolCalls!.map(({ id }) => id)).toEqual(ids);
  });
});

describe('providerPort', () => {
  const messages = [{ role: 'user', content: 'go' }];
  const refusal = Object.assign(new Error('refused'), {
    cause: { name: 'AI_ToolChoiceViolationError', content: [{ type: 'text', text: 'It is sunny.' }] },
  });

  it('gives tools as flat definitions, with a choice', async () => {
    const generateText = jest.fn(async () => ({ text: 'ok' }));
    await providerPort({ generateText } as any).ask({ messages, tools: [look] });
    expect(generateText).toHaveBeenCalledWith({ messages, tools: [look.function], toolChoice: 'auto' });
  });

  it('forgives a tool call only in the last request', async () => {
    const port = providerPort({ generateText: async () => { throw refusal; } } as any);
    const request: ModelRequest = { messages, tools: [look], toolChoice: 'none' };
    expect(await port.ask({ ...request, wrapUp: true })).toEqual({ text: 'It is sunny.' });
    await expect(port.ask(request)).rejects.toBe(refusal);
  });

  it('says that an answer fits only when the provider has checked it', async () => {
    const provider = { generateObject: async () => ({ object: { city: 'Paris' } }) } as any;
    const fits = async (checksSchemas: boolean, wanted: any) => (await providerPort(provider, { checksSchemas }).ask({ messages, schema: wanted })).fits;
    expect(await fits(true, z.object({ city: z.string() }))).toBe(true);
    expect(await fits(true, schema)).toBe(false);
    expect(await fits(false, z.object({ city: z.string() }))).toBe(false);
  });
});

describe('servicePort', () => {
  let server: ModelServer;
  afterEach(() => server.close());

  it('sends the draft with the schema, and keeps it when the server adds nothing', async () => {
    server = await startModelServer([{ text: '' }]);
    const port = servicePort(new OpenAIService('gpt-4o-mini', { apiKey: 'test', baseURL: server.url }), 'place');
    const messages = [{ role: 'user', content: 'where' }, { role: 'assistant', content: '{"city":"Paris"}' }];
    expect(await port.ask({ messages, schema })).toMatchObject({ text: '{"city":"Paris"}' });
    expect(server.requests[0].body).toMatchObject({ messages, response_format: { type: 'json_schema', json_schema: { name: 'place', schema } } });
  });
});
