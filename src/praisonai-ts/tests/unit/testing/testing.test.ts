/** `praisonai/testing`: what a user gets to test an agent offline. */
import * as fs from 'fs';
import * as path from 'path';
import { Agent } from '../../../src/agent';
import { BaseLLM } from '../../../src/llm';
import { ApprovalManager } from '../../../src/ai/tool-approval';
import { createHooksManager } from '../../../src/hooks/manager';
import { tool } from '../../../src/tools';
import {
  mockModel, toolCall, modelError, toolCalls, expectToolCalled, expectToolNotCalled,
  allowModelRequests, ScriptExhausted, type ScriptedModel, type ScriptEntry,
} from '../../../src/testing';

let refunds: unknown[] = [];
const refund = tool({
  name: 'refund',
  description: 'Refund an order',
  parameters: { type: 'object', properties: { orderId: { type: 'string' }, amount: { type: 'number' } }, required: ['orderId'] },
  execute: async (args: any) => {
    refunds.push(args);
    if (args.orderId === 'bad') throw new Error('no such order');
    return `refunded ${args.orderId}`;
  },
});

const agentWith = (llm: ScriptedModel, extra: object = {}) =>
  new Agent({ instructions: 'Support bot.', llm, tools: [refund], stream: false, verbose: false, ...extra } as any);

const refundA1: ScriptEntry[] = [toolCall('refund', { orderId: 'A1', amount: 5 }), 'Refunded order A1.'];

beforeAll(() => allowModelRequests(false));
afterAll(() => allowModelRequests(true));
beforeEach(() => { refunds = []; });

describe('mockModel', () => {
  it('answers in one line', async () => {
    const agent = new Agent({ instructions: 'Geography bot.', llm: mockModel('Paris.'), verbose: false });
    expect(await agent.chat('Capital of France?')).toBe('Paris.');
  });

  it.each([true, false])('runs a scripted tool call through the real agent (stream: %s)', async (stream) => {
    const model = mockModel(refundA1);
    expect(await agentWith(model, { stream }).chat('refund order A1')).toBe('Refunded order A1.');
    expect(refunds).toEqual([{ orderId: 'A1', amount: 5 }]);
    expect(model.requests[0]).toMatchObject({ prompt: 'refund order A1', toolNames: ['refund'], toolResults: [] });
    expect(model.requests[0].messages.map((m) => m.role)).toEqual(['system', 'user']);
    expect(model.requests[1].toolResults).toMatchObject([{ content: 'refunded A1' }]);
    model.assertComplete();
  });

  it('calls several tools in one turn', async () => {
    const model = mockModel([[toolCall('refund', { orderId: 'A' }), toolCall('refund', { orderId: 'B' })], 'Both.']);
    await agentWith(model).chat('refund both');
    expect(model.requestCount).toBe(2);
    expect(toolCalls(model).map((c) => c.result)).toEqual(['refunded A', 'refunded B']);
  });

  it('takes full replies, and functions of the request', async () => {
    const model = mockModel([
      { text: 'Let me check.', toolCalls: [toolCall('refund', { orderId: 'A1' })] },
      async (request) => ({ text: `Done: ${request.toolResults[0].content}`, finishReason: 'length' }),
    ]);
    const agent = agentWith(model);
    expect(await agent.chat('go')).toBe('Done: refunded A1');
    expect(agent.lastStopReason).toBe('length_truncated');
  });

  it('fails as a provider does, so retries can be tested', async () => {
    const model = mockModel([modelError(503), 'Back again.']);
    const agent = agentWith(model, { retry: { maxRetries: 1, baseDelay: 0.001 } });
    expect(await agent.chat('hi')).toBe('Back again.');
    model.assertComplete();
    await expect(agentWith(mockModel(modelError(401, 'Bad key'))).chat('hi')).rejects.toMatchObject({ status: 401, message: 'Bad key' });
  });

  it('gives a typed answer', async () => {
    const model = mockModel('{"city":"Paris"}');
    const schema = { type: 'object', properties: { city: { type: 'string' } } };
    expect(JSON.parse(await agentWith(model, { tools: undefined }).chat('where?', undefined, undefined, { outputJson: schema }))).toEqual({ city: 'Paris' });
    expect(model.requests[0].params.schema).toEqual(schema);
  });

  it('drives the tool loop of a direct model call, without the network', async () => {
    const model = mockModel(refundA1);
    expect((await (model as BaseLLM).generate('refund A1', { tools: [refund] })).text).toBe('Refunded order A1.');
    expectToolCalled(model, 'refund', { orderId: 'A1' });
  });

  it('refuses an unusable entry at once', () => {
    expect(() => mockModel(['ok', undefined as any])).toThrow(/entry 2 is not a reply/);
    expect(() => mockModel({ txt: 'typo' } as any)).toThrow(/entry 1 is not a reply/);
  });
});

describe('assertComplete', () => {
  it('reports replies the agent never asked for', async () => {
    const model = mockModel(['one', 'two']);
    await agentWith(model).chat('hi');
    expect(() => model.assertComplete()).toThrow('1 of 2 scripted replies were not used');
  });

  it('reports a request too many, even when the error was hidden', async () => {
    const model = mockModel('one');
    const agent = agentWith(model);
    await agent.chat('hi');
    await expect(agent.chat('again')).rejects.toThrow(ScriptExhausted);
    expect(() => model.assertComplete()).toThrow('2 requests but the script holds only 1');
    model.reset();
    await agent.chat('hi');
    model.assertComplete();
  });
});

describe('expectToolCalled', () => {
  const runs = async (extra: object = {}, entries = refundA1) => {
    const model = mockModel(entries);
    await agentWith(model, extra).chat('go');
    return model;
  };

  it('finds the call, by name and by arguments', async () => {
    const model = await runs();
    expect(expectToolCalled(model, 'refund').result).toBe('refunded A1');
    expectToolCalled(model, 'refund', { orderId: 'A1' });
    expectToolCalled(model, 'refund', { orderId: expect.any(String), amount: 5 });
    expectToolCalled(model, 'refund', (args) => args.amount > 1);
    expect(() => expectToolCalled(model, 'refund', { orderId: 'B2' })).toThrow(
      'Tool "refund" ran, but not with {"orderId":"B2"}. Tool calls in this run:\n  refund({"orderId":"A1","amount":5}) -> refunded A1'
    );
    expect(() => expectToolCalled(model, 'search')).toThrow('Tool "search" was not called.');
    expect(() => expectToolNotCalled(model, 'refund')).toThrow('Tool "refund" ran.');
    expectToolNotCalled(model, 'search');
  });

  it('compares nested arguments and lists', async () => {
    const model = await runs({}, [toolCall('refund', { orderId: 'A1', lines: [{ sku: 'x', n: 1 }], by: { name: 'Jo', id: 7 } }), 'ok']);
    expectToolCalled(model, 'refund', { by: { id: 7 }, lines: [{ sku: 'x' }] });
    expect(() => expectToolCalled(model, 'refund', { lines: [] })).toThrow('but not with');
    expect(() => expectToolCalled(model, 'refund', { by: { id: '7' } })).toThrow('but not with');
    expect(() => expectToolCalled(model, 'refund', { by: null })).toThrow('but not with');
  });

  it('counts a tool that threw', async () => {
    const model = await runs({}, [toolCall('refund', { orderId: 'bad' }), 'Sorry.']);
    expect(expectToolCalled(model, 'refund').result).toBe('Error: no such order');
  });

  const denying = new ApprovalManager();
  denying.onApprovalRequest(async () => false);
  const blocking = createHooksManager();
  blocking.register('pre_tool_call', () => null);

  const needsApproval = tool({ name: 'refund', description: 'x', approval: true, execute: async () => refunds.push('ran') });
  const guarded = tool({ name: 'refund', description: 'x', inputGuardrails: () => [false, 'too much'], execute: async () => refunds.push('ran') });

  // Each case goes through the real refusal in the agent, so a new wording there fails here.
  it.each<[string, object, ScriptEntry[]]>([
    ['denied', { approval: denying }, refundA1],
    ['blocked by a hook', { hooks: blocking }, refundA1],
    ['unknown', { tools: [tool({ name: 'other', description: 'x', execute: async () => 'x' })] }, refundA1],
    ['called with bad JSON', {}, [toolCall('refund', '{"orderId": '), 'Sorry.']],
    ['called with arguments that do not fit', {}, [toolCall('refund', { amount: 'a lot' }), 'Sorry.']],
    ['refused because nobody could approve it', { tools: [needsApproval] }, refundA1],
    ['blocked by its input guardrail', { tools: [guarded] }, refundA1],
  ])('does not count a tool that was %s', async (_name, extra, entries) => {
    const model = await runs(extra, entries);
    expect(refunds).toEqual([]);
    expect(() => expectToolCalled(model, 'refund')).toThrow('asked for but did not run');
    expectToolNotCalled(model, 'refund');
  });

  it('does not count a repeated call that was not run again', async () => {
    const model = await runs({}, [...Array(8).fill(toolCall('refund', { orderId: 'A1' })), 'Refunded.']);
    expect(refunds).toHaveLength(7);
    expect(toolCalls({ requests: model.requests.slice(7) })).toHaveLength(1);
    expectToolNotCalled({ requests: model.requests.slice(7) }, 'refund');
  });

  it('does not call a tool unused when the run ended before its result', async () => {
    const model = mockModel(refundA1);
    const stop = new AbortController();
    const hooks = createHooksManager();
    hooks.register('post_tool_call', () => { stop.abort(); return null; });
    await expect(agentWith(model, { hooks }).chat('go', undefined, stop.signal)).rejects.toThrow();
    expect(refunds).toHaveLength(1);
    expect(() => expectToolNotCalled(model, 'refund')).toThrow('may have run');
  });
});

it('is not loaded by any other source file', () => {
  const src = path.resolve(__dirname, '../../../src');
  const users = (fs.readdirSync(src, { recursive: true }) as string[])
    .filter((file) => file.endsWith('.ts') && file !== 'testing.ts')
    .filter((file) => /from '(\.\.?\/)+testing'|import\('(\.\.?\/)+testing'\)/.test(fs.readFileSync(path.join(src, file), 'utf8')));
  expect(users).toEqual([]);
});
