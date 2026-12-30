/**
 * Agent `maxBudget` / `onBudgetExceeded` (Python `ExecutionConfig.max_budget`).
 *
 * Runs the real OpenAI SDK against a fake fetch that reports 1,000 input and
 * 1,000 output tokens per call. At `gpt-4o-mini` pricing in MODEL_PRICING
 * ($0.00015 / $0.0006 per 1K) every call costs $0.00075. A turn is expected to
 * cost its messages and an answer of `maxTokens`, 1024 when unset ($0.0006144).
 */
process.env.PRAISONAI_PARITY_SILENT = '1';

jest.unmock('openai');

import { Agent } from '../../../src/agent/simple';
import { guardrail } from '../../../src/guardrails';
import { BudgetExceededError } from '../../../src/tools/registry/types';

const USAGE = { prompt_tokens: 1000, completion_tokens: 1000, total_tokens: 2000 };
const CALL_COST = 0.00075;

const bodies: any[] = [];

const jsonFetch = jest.fn(async (_url: any, init: any) => {
  bodies.push(JSON.parse(init.body));
  return new Response(JSON.stringify({
    id: 'chatcmpl-test',
    object: 'chat.completion',
    created: 0,
    model: 'gpt-4o-mini',
    choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }],
    usage: USAGE,
  }), { status: 200, headers: { 'content-type': 'application/json' } });
}) as unknown as typeof fetch;

const sseFetch = jest.fn(async (_url: any, init: any) => {
  bodies.push(JSON.parse(init.body));
  const chunk = (extra: object) => `data: ${JSON.stringify({
    id: 'chatcmpl-test', object: 'chat.completion.chunk', created: 0, model: 'gpt-4o-mini', ...extra,
  })}\n\n`;
  const body = chunk({ choices: [{ index: 0, delta: { role: 'assistant', content: 'ok' }, finish_reason: null }] })
    + chunk({ choices: [{ index: 0, delta: {}, finish_reason: 'stop' }] })
    + chunk({ choices: [], usage: USAGE })
    + 'data: [DONE]\n\n';
  return new Response(body, { status: 200, headers: { 'content-type': 'text/event-stream' } });
}) as unknown as typeof fetch;

function agent(extra: Record<string, unknown> = {}, fetchImpl: typeof fetch = jsonFetch) {
  return new Agent({
    instructions: 'Fixture',
    llm: 'gpt-4o-mini',
    verbose: false,
    stream: false,
    fetch: fetchImpl,
    ...extra,
  } as any);
}

const savedEnv: Record<string, string | undefined> = {};

beforeEach(() => {
  for (const key of ['OPENAI_MODEL_NAME', 'PRAISONAI_MODEL']) {
    savedEnv[key] = process.env[key];
    delete process.env[key];
  }
  bodies.length = 0;
});

afterEach(() => {
  for (const key of ['OPENAI_MODEL_NAME', 'PRAISONAI_MODEL']) {
    if (savedEnv[key] === undefined) delete process.env[key];
    else process.env[key] = savedEnv[key];
  }
});

describe('Agent maxBudget', () => {
  it('is off when unconfigured: every call reaches the provider', async () => {
    const a = agent();
    await expect(a.chat('one')).resolves.toBe('ok');
    await expect(a.chat('two')).resolves.toBe('ok');
    expect(bodies).toHaveLength(2);
  });

  it('lets calls through while spending stays below the cap', async () => {
    const a = agent({ maxBudget: 0.01 });
    await expect(a.chat('one')).resolves.toBe('ok');
    await expect(a.chat('two')).resolves.toBe('ok');
    expect(bodies).toHaveLength(2);
  });

  it('refuses a turn that would reach the cap before it is paid for', async () => {
    const a = agent({ maxBudget: 0.001 });
    await expect(a.chat('one')).resolves.toBe('ok');
    const error: BudgetExceededError = await a.chat('two').catch((e: any) => e);
    expect(error).toBeInstanceOf(BudgetExceededError);
    expect(error.message).toMatch(/would exceed budget before call: \$0\.0007 \+ est \$0\.0006 >= \$0\.0010/);
    expect(error).toMatchObject({ budgetType: 'cost', maxBudget: 0.001 });
    expect(error.totalCost).toBeCloseTo(CALL_COST, 10);
    expect(bodies).toHaveLength(1);

    // The length of the prompt counts, and so does `maxTokens`.
    const long = 'word '.repeat(4000);
    await expect(agent({ maxBudget: 0.001 }).chat(long)).rejects.toThrow(/before call/);
    const model = (maxTokens: number) => ({ llm: { model: 'gpt-4o-mini', maxTokens }, maxBudget: 0.001 });
    await expect(agent(model(2000)).chat('one')).rejects.toThrow(/before call/);
    expect(bodies).toHaveLength(1);
    await expect(agent(model(10)).chat('one')).resolves.toBe('ok');
  });

  it('gives the answer of a call that cost more than expected, and refuses later calls without a request', async () => {
    const a = agent({ maxBudget: 0.0007 });
    const error: BudgetExceededError = await a.chat('one').catch((e: any) => e);
    expect(error).toBeInstanceOf(BudgetExceededError);
    expect(error.partialText).toBe('ok');
    expect(error.totalCost).toBeCloseTo(CALL_COST, 10);
    await expect(a.chat('two')).rejects.toThrow(/exceeded budget/);
    expect(bodies).toHaveLength(1);
  });

  it('expects the cost of a turn once: a tool round that is under way may use what is left', async () => {
    let calls = 0;
    const toolFetch = (async (_url: any, init: any) => {
      bodies.push(JSON.parse(init.body));
      const message = calls++ ? { role: 'assistant', content: 'done' }
        : { role: 'assistant', content: null, tool_calls: [{ id: 'c1', type: 'function', function: { name: 'look', arguments: '{}' } }] };
      return new Response(JSON.stringify({ choices: [{ index: 0, message, finish_reason: 'stop' }], usage: { prompt_tokens: 100, completion_tokens: 500 } }),
        { status: 200, headers: { 'content-type': 'application/json' } });
    }) as unknown as typeof fetch;
    const a = agent({ maxBudget: 0.0007, tools: [function look() { return 'seen'; }] }, toolFetch);
    await expect(a.chat('go')).resolves.toBe('done');
    expect(bodies).toHaveLength(2);
  });

  it("does not block with 'warn' or a callback", async () => {
    const seen: Array<[number, number]> = [];
    const a = agent({ maxBudget: 0.000001, onBudgetExceeded: (cost: number, max: number) => seen.push([cost, max]) });
    await expect(a.chat('one')).resolves.toBe('ok');
    await expect(a.chat('two')).resolves.toBe('ok');
    expect(bodies).toHaveLength(2);
    expect(seen).toHaveLength(2);
    expect(seen[0][0]).toBeCloseTo(CALL_COST, 10);
    expect(seen[0][1]).toBe(0.000001);

    const w = agent({ maxBudget: 0.000001, onBudgetExceeded: 'warn' });
    await expect(w.chat('one')).resolves.toBe('ok');
    await expect(w.chat('two')).resolves.toBe('ok');
  });

  it('meters streamed calls from the final usage chunk', async () => {
    const a = agent({ maxBudget: 0.0007, stream: true }, sseFetch);
    await expect(a.chat('one')).rejects.toMatchObject({ name: 'BudgetExceededError', partialText: 'ok' });
    expect(bodies[0].stream_options).toEqual({ include_usage: true });
    await expect(a.chat('two')).rejects.toBeInstanceOf(BudgetExceededError);
    expect(bodies).toHaveLength(1);
  });

  it('retries a stream without stream_options when the server rejects it', async () => {
    const strictFetch = jest.fn(async (url: any, init: any) => {
      const body = JSON.parse(init.body);
      if (body.stream_options) {
        bodies.push(body);
        return new Response(JSON.stringify({ error: { message: 'Unrecognized field: stream_options' } }),
          { status: 400, headers: { 'content-type': 'application/json' } });
      }
      return (sseFetch as any)(url, init);
    }) as unknown as typeof fetch;
    const a = agent({ maxBudget: 1, stream: true }, strictFetch);
    await expect(a.chat('one')).resolves.toBe('ok');
    // The rejection is remembered: the next stream goes straight through.
    await expect(a.chat('two')).resolves.toBe('ok');
    expect(bodies.map((b) => Boolean(b.stream_options))).toEqual([true, false, false]);
  });

  it('does not retry an unrelated 400 from a streamed call', async () => {
    const badFetch = jest.fn(async (_url: any, init: any) => {
      bodies.push(JSON.parse(init.body));
      return new Response(JSON.stringify({ error: { message: 'context length exceeded' } }),
        { status: 400, headers: { 'content-type': 'application/json' } });
    }) as unknown as typeof fetch;
    const a = agent({ maxBudget: 1, stream: true }, badFetch);
    await expect(a.chat('one')).rejects.toThrow();
    expect(bodies).toHaveLength(1);
  });

  it('refuses planning once the budget is spent', async () => {
    const a = agent({ maxBudget: 0.0005, planning: true });
    (a as any)._budget.totalCost = 1;
    await expect(a.chat('task')).rejects.toBeInstanceOf(BudgetExceededError);
    expect(bodies).toHaveLength(0);
  });

  it('treats 0 as no budget and rejects invalid values', () => {
    expect(() => agent({ maxBudget: 0 })).not.toThrow();
    expect(() => agent({ maxBudget: -1 })).toThrow(TypeError);
    expect(() => agent({ maxBudget: 1, onBudgetExceeded: 'explode' })).toThrow(TypeError);
  });
});

describe('maxBudget with AI SDK providers and reflection', () => {
  it('reads AI SDK v5+ usage (inputTokens/outputTokens) as real token counts', () => {
    const { toPraisonUsage } = require('../../../src/llm/providers/ai-sdk/adapter');
    expect(toPraisonUsage({ inputTokens: 1000, outputTokens: 500 })).toEqual({
      promptTokens: 1000, completionTokens: 500, totalTokens: 1500,
    });
    expect(toPraisonUsage({ promptTokens: 3, completionTokens: 4 })).toEqual({
      promptTokens: 3, completionTokens: 4, totalTokens: 7,
    });
    expect(toPraisonUsage(undefined)).toBeUndefined();
  });

  it('lets a spent budget stop the reflection loop instead of counting a failed critique', async () => {
    const { runReflectionLoop } = require('../../../src/agent/features/reflection');
    const err = new BudgetExceededError('a', 2, 1);
    await expect(runReflectionLoop({
      response: 'draft',
      messages: [],
      config: { minIterations: 1, maxIterations: 3 },
      complete: async () => { throw err; },
    })).rejects.toBe(err);
  });
});

describe('maxBudget on an AI SDK provider', () => {
  it('meters generateText and streamText through the provider proxy', async () => {
    const { AgentBudget } = require('../../../src/agent/features/budget');
    const usage = { promptTokens: 1000, completionTokens: 1000, totalTokens: 2000 };
    const provider = {
      calls: 0,
      async generateText() { this.calls++; return { text: 'ok', usage }; },
      async streamText() {
        this.calls++;
        return (async function* () { yield { text: 'o' }; yield { text: 'k', usage }; })();
      },
    };
    const budget = new AgentBudget('a', 0.001, 'stop');
    const metered = budget.meter(provider, 'gpt-4o-mini');

    await expect(metered.generateText({})).resolves.toMatchObject({ text: 'ok' });
    expect(budget.totalCost).toBeCloseTo(CALL_COST, 10);

    const stream = await metered.streamText({});
    const chunks: any[] = [];
    await expect((async () => { for await (const c of stream) chunks.push(c); })())
      .rejects.toMatchObject({ name: 'BudgetExceededError', partialText: 'ok' });
    expect(chunks).toHaveLength(2);
    expect(budget.totalCost).toBeCloseTo(2 * CALL_COST, 10);

    await expect(metered.generateText({})).rejects.toBeInstanceOf(BudgetExceededError);
    expect(provider.calls).toBe(2);
  });
});

test('a guardrail that cannot be judged because the budget is spent ends the run with that error', async () => {
  const capped = agent({ maxBudget: 0.0014, guardrails: 'It is polite', maxGuardrailRetries: 0 });
  await expect(capped.start('hi')).rejects.toBeInstanceOf(BudgetExceededError);
  expect(bodies).toHaveLength(2);

  // One that only warns still lets the answer through.
  const spent = async () => { throw new BudgetExceededError('Judge', 1, 1); };
  const warned = agent({ guardrails: [guardrail({ name: 'mild', check: spent, onFail: 'warn' })] });
  await expect(warned.start('hi')).resolves.toBe('ok');
});

describe('the price of a model', () => {
  const warned = (spy: jest.SpyInstance) => spy.mock.calls.map(([text]) => String(text)).filter((text) => text.includes('no price is known'));
  let warn: jest.SpyInstance;
  beforeEach(() => { warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined); });
  afterEach(() => warn.mockRestore());

  it.each(['gpt-5', 'gpt-5-2025-08-07', 'openai/gpt-5'])('counts %s at its own price', async (llm) => {
    const a = agent({ llm, maxBudget: 1 });
    await a.chat('one');
    expect(a.costSummary.cost).toBeCloseTo(0.01125, 10);
    expect(warned(warn)).toEqual([]);
  });

  it('warns once that a price is a guess, and only when there is a budget', async () => {
    const a = agent({ name: 'x', llm: 'my-model', maxBudget: 1 });
    for (let i = 0; i < 10; i++) await a.chat(`question ${i}`);
    expect(warned(warn)).toEqual([expect.stringContaining("Agent 'x': no price is known for 'my-model', so maxBudget counts it at $1 / $2 per million tokens.")]);
    await agent({ llm: 'my-model' }).chat('one');
    expect(warned(warn)).toHaveLength(1);
  });

  it('counts nothing for a model on the own computer', async () => {
    const a = agent({ llm: 'ollama/llama3.2', maxBudget: 0.0001 });
    for (let i = 0; i < 3; i++) await a.chat(`question ${i}`);
    expect(a.costSummary).toMatchObject({ cost: 0, llmCalls: 3, tokensIn: 3000 });
    expect(warned(warn)).toEqual([]);
  });
});
