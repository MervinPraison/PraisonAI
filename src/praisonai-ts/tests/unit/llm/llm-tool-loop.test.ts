/**
 * BaseLLM tool-calling loop - Python parity with the sequential tool loop in
 * `LLM.get_response` and its `max_iter` budget.
 */

import { describe, it, expect, afterAll, beforeEach, jest } from '@jest/globals';
import { fakeFetch } from '../../helpers/fake-fetch';
import {
  BaseLLM,
  DEFAULT_MAX_ITER,
  STEP_LIMIT_WRAP_UP_PROMPT,
  STEP_LIMIT_FALLBACK_MESSAGE,
  type LLMEvent,
} from '../../../src/llm/index';
import { tool } from '../../../src/tools/decorator';
import { quickBackOff } from '../../helpers/quick-back-off';

const mockCreate = jest.fn<(...args: any[]) => any>();

const { restore } = fakeFetch((...args) => mockCreate(...args));
afterAll(restore);

process.env.PRAISONAI_PARITY_SILENT = '1';

function textReply(text: string, usage?: { prompt_tokens: number; completion_tokens: number; total_tokens: number }) {
  return { model: 'gpt-4o-mini', choices: [{ message: { role: 'assistant', content: text }, finish_reason: 'stop' }], usage };
}

function toolReply(calls: Array<{ id: string; name: string; args: string }>, content: string | null = null) {
  return {
    model: 'gpt-4o-mini',
    choices: [{
      message: {
        role: 'assistant',
        content,
        tool_calls: calls.map(c => ({ id: c.id, type: 'function', function: { name: c.name, arguments: c.args } })),
      },
      finish_reason: 'tool_calls',
    }],
  };
}

const add = tool({
  name: 'add',
  description: 'Add two numbers',
  parameters: { type: 'object', properties: { a: { type: 'number' }, b: { type: 'number' } }, required: ['a', 'b'] },
  execute: async ({ a, b }: { a: number; b: number }) => a + b,
});

describe('BaseLLM tool loop', () => {
  beforeEach(() => {
    mockCreate.mockReset();
  });

  it('control: without tool calls it makes one request and returns the text', async () => {
    mockCreate.mockResolvedValueOnce(textReply('done'));
    const llm = new BaseLLM({ model: 'gpt-4o-mini' });
    const result = await llm.generateWithTools([{ role: 'user', content: 'hi' }], [add]);
    expect(result.text).toBe('done');
    expect(result.stopReason).toBe('completed');
    expect(result.iterations).toBe(0);
    expect(result.toolCalls).toEqual([]);
    expect(mockCreate).toHaveBeenCalledTimes(1);
    const [body] = mockCreate.mock.calls[0] as [any];
    expect(body.tools).toEqual([add.toOpenAITool()]);
  });

  it('executes returned tool calls, appends the results and asks again', async () => {
    mockCreate
      .mockResolvedValueOnce(toolReply([{ id: 'c1', name: 'add', args: '{"a": 2, "b": 3}' }]))
      .mockResolvedValueOnce(textReply('2 + 3 = 5'));
    const events: LLMEvent[] = [];
    const llm = new BaseLLM({ model: 'gpt-4o-mini', events: [e => { events.push(e); }] });

    const result = await llm.generateWithTools([{ role: 'user', content: 'add 2 and 3' }], [add]);

    expect(result.text).toBe('2 + 3 = 5');
    expect(result.iterations).toBe(1);
    expect(result.toolCalls).toEqual([{ id: 'c1', name: 'add', arguments: { a: 2, b: 3 }, result: 5, iteration: 0 }]);
    expect(mockCreate).toHaveBeenCalledTimes(2);
    const [secondBody] = mockCreate.mock.calls[1] as [any];
    expect(secondBody.messages).toEqual([
      { role: 'user', content: 'add 2 and 3' },
      expect.objectContaining({ role: 'assistant', tool_calls: [expect.objectContaining({ id: 'c1' })] }),
      { role: 'tool', tool_call_id: 'c1', content: '5' },
    ]);
    expect(result.messages.at(-1)).toEqual({ role: 'assistant', content: '2 + 3 = 5' });
    expect(events.map(e => e.type)).toEqual(['llm_start', 'llm_end', 'tool_call', 'tool_result', 'llm_start', 'llm_end']);
    expect(events[2]).toMatchObject({ toolName: 'add', toolCallId: 'c1', arguments: { a: 2, b: 3 } });
    expect(events[3]).toMatchObject({ toolName: 'add', result: 5 });
  });

  it('generate() runs the loop when tools are supplied', async () => {
    mockCreate
      .mockResolvedValueOnce(toolReply([{ id: 'c1', name: 'add', args: '{"a": 1, "b": 1}' }]))
      .mockResolvedValueOnce(textReply('2'));
    const llm = new BaseLLM({ model: 'gpt-4o-mini' });
    const result = await llm.generate('1+1', { tools: [add], systemPrompt: 'calc' });
    expect(result.text).toBe('2');
    expect(result.metadata).toMatchObject({ stopReason: 'completed', iterations: 1 });
    const [firstBody] = mockCreate.mock.calls[0] as [any];
    expect(firstBody.messages[0]).toEqual({ role: 'system', content: 'calc' });
    expect(firstBody.tools).toHaveLength(1);
  });

  describe('maxIter', () => {
    const alwaysCallsTool = () => toolReply([{ id: 'c', name: 'add', args: '{"a":1,"b":1}' }]);

    it('stops after maxIter tool iterations and finalises with a tools-disabled wrap-up call', async () => {
      mockCreate.mockImplementation(async (body: any) => (!body.tools ? textReply('summary') : alwaysCallsTool()));
      const llm = new BaseLLM({ model: 'gpt-4o-mini' });

      const result = await llm.generateWithTools([{ role: 'user', content: 'loop' }], [add], { maxIter: 2 });

      // 2 tool iterations + 1 wrap-up call
      expect(mockCreate).toHaveBeenCalledTimes(3);
      expect(result.stopReason).toBe('max_steps');
      expect(result.iterations).toBe(2);
      expect(result.text).toBe('summary');
      expect(result.toolCalls).toHaveLength(2);
      const [wrapUp] = mockCreate.mock.calls[2] as [any];
      expect(wrapUp).not.toHaveProperty('tool_choice');
      expect(wrapUp).not.toHaveProperty('tools');
      expect(wrapUp.messages.at(-1)).toEqual({ role: 'user', content: STEP_LIMIT_WRAP_UP_PROMPT });
    });

    it('control: a larger maxIter allows more iterations', async () => {
      mockCreate.mockImplementation(async (body: any) => (!body.tools ? textReply('summary') : alwaysCallsTool()));
      const llm = new BaseLLM({ model: 'gpt-4o-mini' });
      const result = await llm.generateWithTools([{ role: 'user', content: 'loop' }], [add], { maxIter: 4 });
      expect(mockCreate).toHaveBeenCalledTimes(5);
      expect(result.toolCalls).toHaveLength(4);
    });

    it('uses config.maxIter when the call does not override it', async () => {
      mockCreate.mockImplementation(async (body: any) => (!body.tools ? textReply('summary') : alwaysCallsTool()));
      const llm = new BaseLLM({ model: 'gpt-4o-mini', maxIter: 3 });
      await llm.generateWithTools([{ role: 'user', content: 'loop' }], [add]);
      expect(mockCreate).toHaveBeenCalledTimes(4);
    });

    it('defaults to 20 like Python (max_iter or 20)', async () => {
      expect(DEFAULT_MAX_ITER).toBe(20);
      mockCreate.mockImplementation(async (body: any) => (!body.tools ? textReply('summary') : alwaysCallsTool()));
      const llm = new BaseLLM({ model: 'gpt-4o-mini' });
      const result = await llm.generateWithTools([{ role: 'user', content: 'loop' }], [add]);
      expect(result.toolCalls).toHaveLength(20);
      expect(mockCreate).toHaveBeenCalledTimes(21);
    });

    it('falls back in the same way when the wrap-up answer is empty, and counts its tokens', async () => {
      const usage = { prompt_tokens: 3, completion_tokens: 1, total_tokens: 4 };
      let said: string | null = null;
      mockCreate.mockImplementation(async (body: any) =>
        (body.tools ? toolReply([{ id: 'c', name: 'add', args: '{"a":1,"b":1}' }], said) : { model: 'gpt-4o-mini', choices: [], usage }));
      const llm = new BaseLLM({ model: 'gpt-4o-mini' });
      const run = () => llm.generateWithTools([{ role: 'user', content: 'loop' }], [add], { maxIter: 1 });

      expect(await run()).toMatchObject({ stopReason: 'max_steps', text: STEP_LIMIT_FALLBACK_MESSAGE, usage: { totalTokens: 4 } });
      said = 'Adding now';
      expect(await run()).toMatchObject({ stopReason: 'max_steps', text: 'Adding now' });
    });

    it('an empty answer in an ordinary round is still an error', async () => {
      mockCreate.mockResolvedValue({ model: 'gpt-4o-mini', choices: [] });
      const llm = new BaseLLM({ model: 'gpt-4o-mini' });
      await expect(llm.generateWithTools([{ role: 'user', content: 'hi' }], [add])).rejects.toThrow('No response from LLM');
    });

    it('falls back to the last text, then the fixed message, when the wrap-up call fails', async () => {
      mockCreate.mockImplementation(async (body: any) => {
        if (!body.tools) throw new Error('wrap-up failed');
        return alwaysCallsTool();
      });
      const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
      const restoreTimers = quickBackOff();
      try {
        const llm = new BaseLLM({ model: 'gpt-4o-mini' });
        const result = await llm.generateWithTools([{ role: 'user', content: 'loop' }], [add], { maxIter: 1 });
        expect(result.stopReason).toBe('max_steps');
        expect(result.text).toBe(STEP_LIMIT_FALLBACK_MESSAGE);
      } finally {
        restoreTimers();
        warn.mockRestore();
      }
    });
  });

  describe('tool result handling (Python content rules)', () => {
    async function toolMessageFor(t: any, args = '{}') {
      mockCreate
        .mockResolvedValueOnce(toolReply([{ id: 'c1', name: t.name, args }]))
        .mockResolvedValueOnce(textReply('ok'));
      const llm = new BaseLLM({ model: 'gpt-4o-mini' });
      await llm.generateWithTools([{ role: 'user', content: 'go' }], [t]);
      const [body] = mockCreate.mock.calls[1] as [any];
      return body.messages.find((m: any) => m.role === 'tool');
    }

    it('reports a thrown tool error to the model instead of failing the loop', async () => {
      const boom = tool({ name: 'boom', execute: async () => { throw new Error('kaboom'); } });
      expect(await toolMessageFor(boom)).toEqual({ role: 'tool', tool_call_id: 'c1', content: 'Error: kaboom. Please inform the user.' });
    });

    it('reports an empty result', async () => {
      const empty = tool({ name: 'empty', execute: async () => null });
      expect((await toolMessageFor(empty)).content).toBe('Function returned an empty output');
    });

    it('reports an unknown tool name', async () => {
      mockCreate
        .mockResolvedValueOnce(toolReply([{ id: 'c1', name: 'nope', args: '{}' }]))
        .mockResolvedValueOnce(textReply('ok'));
      const llm = new BaseLLM({ model: 'gpt-4o-mini' });
      await llm.generateWithTools([{ role: 'user', content: 'go' }], [add]);
      const [body] = mockCreate.mock.calls[1] as [any];
      expect(body.messages.at(-1).content).toBe("Error: Unknown tool 'nope'. Please inform the user.");
    });

    it('never dispatches unparseable arguments; it asks the model to re-emit the call', async () => {
      const spy = jest.fn<() => number>(() => 1);
      const t = tool({ name: 'spy', execute: spy });
      const msg = await toolMessageFor(t, '{"a": ');
      expect(spy).not.toHaveBeenCalled();
      expect(msg.content).toMatch(/Could not parse arguments for tool 'spy'/);
    });

    it('serialises object results as JSON', async () => {
      const obj = tool({ name: 'obj', execute: async () => ({ ok: true, n: 2 }) });
      expect((await toolMessageFor(obj)).content).toBe('{"ok":true,"n":2}');
    });
  });

  it('echoes reasoning_content on the assistant tool-call turn (DeepSeek thinking mode)', async () => {
    const reply = toolReply([{ id: 'c1', name: 'add', args: '{"a": 1, "b": 1}' }]);
    const final = textReply('2');
    Object.assign(reply.choices[0].message, { reasoning_content: 'I should call add.' });
    Object.assign(final.choices[0].message, { reasoning_content: 'The tool returned 2.' });
    mockCreate.mockResolvedValueOnce(reply).mockResolvedValueOnce(final).mockResolvedValueOnce(textReply('4'));
    const llm = new BaseLLM({ model: 'deepseek-reasoner' });

    const result = await llm.generateWithTools([{ role: 'user', content: 'add 1 and 1' }], [add]);
    await llm.generateWithTools([...result.messages, { role: 'user', content: 'double it' }], [add]);

    const [second] = mockCreate.mock.calls[1] as [any];
    const assistant = second.messages.find((m: any) => m.role === 'assistant');
    expect(assistant.reasoning_content).toBe('I should call add.');
    const [third] = mockCreate.mock.calls[2] as [any];
    expect(third.messages.at(-2)).toMatchObject({
      role: 'assistant', content: '2', reasoning_content: 'The tool returned 2.',
    });
  });

  it('control: omits reasoning_content when the response has none', async () => {
    mockCreate
      .mockResolvedValueOnce(toolReply([{ id: 'c1', name: 'add', args: '{"a": 1, "b": 1}' }]))
      .mockResolvedValueOnce(textReply('2'));
    const llm = new BaseLLM({ model: 'gpt-4o-mini' });

    await llm.generateWithTools([{ role: 'user', content: 'add 1 and 1' }], [add]);

    const [second] = mockCreate.mock.calls[1] as [any];
    const assistant = second.messages.find((m: any) => m.role === 'assistant');
    expect(assistant).not.toHaveProperty('reasoning_content');
  });

  it('accumulates usage across iterations', async () => {
    mockCreate
      .mockResolvedValueOnce({ ...toolReply([{ id: 'c1', name: 'add', args: '{"a":1,"b":2}' }]), usage: { prompt_tokens: 10, completion_tokens: 5, total_tokens: 15 } })
      .mockResolvedValueOnce(textReply('3', { prompt_tokens: 20, completion_tokens: 2, total_tokens: 22 }));
    const llm = new BaseLLM({ model: 'gpt-4o-mini' });
    const result = await llm.generateWithTools([{ role: 'user', content: 'x' }], [add]);
    expect(result.usage).toEqual({ promptTokens: 30, completionTokens: 7, totalTokens: 37 });
  });

  it('accepts plain tool configs as well as FunctionTool instances', async () => {
    mockCreate
      .mockResolvedValueOnce(toolReply([{ id: 'c1', name: 'echo', args: '{"v":"hi"}' }]))
      .mockResolvedValueOnce(textReply('done'));
    const llm = new BaseLLM({ model: 'gpt-4o-mini' });
    const result = await llm.generateWithTools([{ role: 'user', content: 'x' }], [
      { name: 'echo', execute: async ({ v }: { v: string }) => v.toUpperCase() },
    ]);
    expect(result.toolCalls[0].result).toBe('HI');
  });

  it('runs the calls of one round together, and keeps their order', async () => {
    // Each waits for the other: one after the other they would never end.
    const waiting: Array<() => void> = [];
    const meet = (name: string) => tool({
      name, execute: () => new Promise((resolve) => { waiting.push(() => resolve(name)); if (waiting.length === 2) [...waiting].reverse().forEach((go) => go()); }),
    });
    mockCreate
      .mockResolvedValueOnce(toolReply([{ id: 'l', name: 'left', args: '{}' }, { id: 'r', name: 'right', args: '{}' }]))
      .mockResolvedValueOnce(textReply('met'));
    const result = await new BaseLLM({ model: 'gpt-4o-mini' }).generateWithTools([{ role: 'user', content: 'go' }], [meet('left'), meet('right')]);
    expect(result.text).toBe('met');
    expect(result.toolCalls.map(({ id, result: value, iteration }) => [id, value, iteration])).toEqual([['l', 'left', 0], ['r', 'right', 0]]);
    expect(result.messages.filter((m: any) => m.role === 'tool').map((m: any) => [m.tool_call_id, m.content])).toEqual([['l', '"left"'], ['r', '"right"']]);
  }, 3000);

  it('keeps a tool that must run alone from overlapping another call', async () => {
    let active = 0;
    let most = 0;
    const busy = (name: string) => tool({
      name, parallel: false,
      execute: async () => { most = Math.max(most, ++active); await new Promise((resolve) => setTimeout(resolve, 5)); active--; return name; },
    });
    mockCreate
      .mockResolvedValueOnce(toolReply([{ id: '1', name: 'one', args: '{}' }, { id: '2', name: 'two', args: '{}' }]))
      .mockResolvedValueOnce(textReply('ok'));
    await new BaseLLM({ model: 'gpt-4o-mini' }).generateWithTools([{ role: 'user', content: 'go' }], [busy('one'), busy('two')]);
    expect(most).toBe(1);
  });

  describe('cancelling', () => {
    it('rejects at once while a tool still runs, and asks nothing more', async () => {
      const stop = new AbortController();
      const slow = tool({ name: 'slow', execute: () => { stop.abort(); return new Promise(() => undefined); } });
      mockCreate.mockResolvedValue(toolReply([{ id: 'c', name: 'slow', args: '{}' }]));
      const run = new BaseLLM({ model: 'gpt-4o-mini' }).generateWithTools([{ role: 'user', content: 'go' }], [slow], { signal: stop.signal });
      await expect(run).rejects.toThrow();
      expect(mockCreate).toHaveBeenCalledTimes(1);
    }, 3000);

    it('rejects during the wrap-up request instead of returning the fallback text', async () => {
      const stop = new AbortController();
      mockCreate.mockImplementation(async (body: any) => {
        if (body.tools) return toolReply([{ id: 'c', name: 'add', args: '{"a":1,"b":1}' }]);
        stop.abort();
        throw new DOMException('This operation was aborted', 'AbortError');
      });
      const run = new BaseLLM({ model: 'gpt-4o-mini' }).generateWithTools([{ role: 'user', content: 'go' }], [add], { signal: stop.signal, maxIter: 1 });
      await expect(run).rejects.toThrow();
    });
  });
});
