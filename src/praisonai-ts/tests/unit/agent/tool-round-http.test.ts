/** The tool calls of one model reply, and how a tool loop ends, over a real local server. */
import { startModelServer, type ModelScript, type ModelServer } from '../../helpers/http-model-server';
import { getEventListeners } from 'node:events';
import { PassThrough } from 'node:stream';
import { Agent, type SimpleAgentConfig } from '../../../src/agent/simple';
import { handoff } from '../../../src/agent/handoff';
import { ApprovalManager, createCLIApprovalPrompt } from '../../../src/ai/tool-approval';
import { HooksManager } from '../../../src/hooks/manager';
import { AnthropicProvider } from '../../../src/llm/providers/anthropic';
import { GoogleProvider } from '../../../src/llm/providers/google';
import { tool } from '../../../src/tools/decorator';
import { sleep, together, until } from '../../helpers/wait';

const PATHS = [['openai', 'gpt-4o-mini'], ['another provider', 'nvidia-nim/meta/llama-3']] as const;

let server: ModelServer;
let quiet: jest.SpyInstance[];
beforeEach(async () => {
  process.env.NVIDIA_API_KEY = 'test';
  server = await startModelServer();
  quiet = (['log', 'warn', 'error'] as const).map((l) => jest.spyOn(console, l).mockImplementation(() => undefined));
});
afterEach(async () => {
  quiet.forEach((spy) => spy.mockRestore());
  await server.close();
});

const agentWith = (config: Partial<SimpleAgentConfig>, script?: ModelScript) => {
  if (script) server.setScript(script);
  return new Agent({ instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, verbose: false, stream: false, ...config });
};
/** Asks for `tools` once, then answers with what it was told. */
const once = (...tools: Array<{ name: string; args?: unknown }>): ModelScript => (request) =>
  request.toolMessages.length ? { text: request.toolMessages.map((m) => m.content).join('|') } : { tools };

/** Notes when calls start and end, and how many overlapped. No call ends before `overlap` of them have begun. */
function recorder(overlap = 1) {
  const log: string[] = [];
  let running = 0;
  const seen = { log, most: 0 };
  const met = together(overlap);
  const run = async (label: string, ms = 15, meet = met) => {
    seen.most = Math.max(seen.most, ++running);
    log.push(`+${label}`);
    await meet();
    await sleep(ms);
    log.push(`-${label}`);
    running--;
    return label;
  };
  return { seen, run };
}
const named = (name: string, execute: (args: any, context?: any) => unknown, more: object = {}) =>
  tool({ name, description: name, parameters: { type: 'object', properties: {} }, execute: execute as any, ...more });

describe('one round of tool calls', () => {
  it.each(PATHS)('takes as long as its slowest tool, and answers in the order of the calls (%s)', async (_, llm) => {
    const { seen, run } = recorder(4);
    const agent = agentWith({ llm, tools: [named('slow', ({ n }) => run(n, 200 - 40 * n))] },
      once(...[1, 2, 3, 4].map((n) => ({ name: 'slow', args: { n } }))));
    expect(await agent.chat('go')).toBe('1|2|3|4');
    expect(seen.most).toBe(4);
    expect(seen.log.slice(4)).toEqual(['-4', '-3', '-2', '-1']);
  });

  it('runs at most five at a time', async () => {
    const { seen, run } = recorder(5);
    await agentWith({ tools: [named('slow', ({ n }) => run(n))] },
      once(...Array.from({ length: 9 }, (_, n) => ({ name: 'slow', args: { n } })))).chat('go');
    expect(seen.most).toBe(5);
    expect(seen.log).toHaveLength(18);
  });

  it('runs one at a time with toolConfig.parallel false', async () => {
    const { seen, run } = recorder();
    await agentWith({ toolConfig: { parallel: false }, tools: [named('slow', ({ n }) => run(n, 1))] },
      once({ name: 'slow', args: { n: 1 } }, { name: 'slow', args: { n: 2 } })).chat('go');
    expect(seen.log).toEqual(['+1', '-1', '+2', '-2']);
  });

  it.each([
    ['is marked parallel: false', { parallel: false }],
    ['has its own approval', { approval: true }],
  ])('a tool that %s never overlaps another call', async (_, mark) => {
    const { ApprovalManager: Manager, getApprovalManager, setApprovalManager } = await import('../../../src/ai/tool-approval');
    const before = getApprovalManager();
    const yes = new Manager();
    yes.onApprovalRequest(async () => true);
    setApprovalManager(yes);
    try {
      const { seen, run } = recorder();
      const pairs: Record<string, () => Promise<void>> = {};
      for (const pair of ['ab', 'ef']) pairs[pair[0]] = pairs[pair[1]] = together(2);
      const agent = agentWith({ tools: [named('free', ({ n }) => run(n, 15, pairs[n])), named('click', ({ n }) => run(n), mark)] }, once(
        { name: 'free', args: { n: 'a' } }, { name: 'free', args: { n: 'b' } },
        { name: 'click', args: { n: 'C' } }, { name: 'click', args: { n: 'D' } },
        { name: 'free', args: { n: 'e' } }, { name: 'free', args: { n: 'f' } },
      ));
      expect(await agent.chat('go')).toBe('a|b|C|D|e|f');
      expect(seen.log).toEqual(['+a', '+b', '-a', '-b', '+C', '-C', '+D', '-D', '+e', '+f', '-e', '-f']);
    } finally {
      setApprovalManager(before);
    }
  });

  it.each([[undefined, 1], [true, 2]])('handoffs overlap only when allowed (allowParallel: %s)', async (allowParallel, most) => {
    const { seen, run } = recorder(most);
    const target = (name: string) => ({ name, chat: async () => { await run(name); return { text: name }; } });
    const agent = agentWith({ handoffs: ['A', 'B'].map((n) => handoff({ agent: target(n) as any, name: `to_${n}`, allowParallel })) },
      once({ name: 'to_A' , args: {} }, { name: 'to_B', args: {} }));
    await agent.chat('go');
    expect(seen.log).toHaveLength(4);
    expect(seen.most).toBe(most);
  });

  it.each([
    ['two writes to one file', ['write_file', './a.txt'], ['editFile', 'dir/../a.txt'], 1],
    ['a write and a read of one file', ['write_file', 'a.txt'], ['read_file', 'a.txt'], 1],
    ['a write inside a folder that is removed', ['delete_dir', 'x'], ['write_file', 'x/a.txt'], 1],
    ['two commands', ['execute_command', ''], ['execute_command', ''], 1],
    ['a command and a write', ['execute_command', ''], ['write_file', 'a.txt'], 1],
    ['writes to two files', ['write_file', 'a.txt'], ['write_file', 'ab.txt'], 2],
    ['two reads of one file', ['read_file', 'a.txt'], ['read_file', 'a.txt'], 2],
  ] as const)('%s', async (_, first, second, most) => {
    const { seen, run } = recorder(most);
    const names = [...new Set([first[0], second[0]])];
    const agent = agentWith({ tools: names.map((name) => named(name, () => run(name))) },
      once(...[first, second].map(([name, path]) => ({ name, args: { path } }))));
    await agent.chat('go');
    expect(seen.most).toBe(most);
    expect(seen.log[0]).toBe(`+${first[0]}`);
  });

  it('a tool that rejects with a text, or with nothing, is a failed call and not a failed run', async () => {
    for (const [thrown, told] of [[undefined, 'Error: Unknown error'], [null, 'Error: Unknown error'], ['disk full', 'Error: disk full'], [new Error('no'), 'Error: no']]) {
      server.setScript([{ tools: [{ name: 'save', args: {} }] }, { text: 'done' }]);
      const bot = new Agent({ instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'k', baseURL: server.url, verbose: false, tools: [function save() { return Promise.reject(thrown); }] } as any);
      await expect(bot.chat('q')).resolves.toBe('done');
      expect(server.requests[server.requests.length - 1].toolMessages.map((m) => m.content)).toEqual([told]);
    }
  });

  it('one failing tool leaves the others alone', async () => {
    const agent = agentWith({
      tools: [named('good', async () => { await sleep(10); return 'fine'; }), named('bad', () => { throw new Error('kaput'); })],
    }, once({ name: 'good', args: {} }, { name: 'bad', args: {} }, { name: 'good', args: {} }));
    expect(await agent.chat('go')).toBe('fine|Error: kaput|fine');
  });

  it('asks hooks and approval one call at a time, in order, and tells the model of a refusal', async () => {
    const questions: string[] = [];
    let open = 0;
    const approval = new ApprovalManager();
    approval.onApprovalRequest(async ({ input }) => {
      expect(++open).toBe(1);
      questions.push(`ask ${(input as any).n}`);
      await sleep(5);
      open--;
      return (input as any).n !== 2;
    });
    const hooks = new HooksManager();
    hooks.register('pre_tool_call', (c: any) => { questions.push(`hook ${c.args.n}`); });
    const { seen, run } = recorder(2);
    const agent = agentWith({ approval, hooks, tools: [named('slow', ({ n }) => run(n, 40))] },
      once(...[1, 2, 3].map((n) => ({ name: 'slow', args: { n } }))));
    expect(await agent.chat('go')).toMatch(/^1\|Error: .*denied.*\|3$/);
    expect(questions).toEqual(['hook 1', 'ask 1', 'hook 2', 'ask 2', 'hook 3', 'ask 3']);
    expect(seen.most).toBe(2);
  });

  it('tells the model and the reader about calls over the cap (every provider)', async () => {
    for (const [, llm] of PATHS) {
      const events: any[] = [];
      let ran = 0;
      const agent = agentWith({ llm, maxToolCallsPerTurn: 1, tools: [named('look', () => ++ran)] },
        once({ name: 'look', args: { q: 1 } }, { name: 'look', args: { q: 2 } }));
      const text = await agent.start('go', undefined, () => undefined, undefined, (e) => events.push(e));
      expect(text).toMatch(/^1\|Error: Tool call limit reached \(1 calls in one round\); "look" was not run\.$/);
      expect(ran).toBe(1);
      expect(events.map((e) => [e.type, e.ok])).toEqual([
        ['tool_call', undefined], ['tool_result', true], ['tool_call', undefined], ['tool_result', false],
      ]);
    }
  });
});

describe('cancelling while tools run', () => {
  it.each(PATHS)('reaches the tool and the caller at once (%s)', async (_, llm) => {
    const stop = new AbortController();
    const events: string[] = [];
    let told = 0;
    let begun = 0;
    let finish!: () => void;
    const held = new Promise<void>((resolve) => { finish = resolve; });
    const slow = named('slow', async (_args, { signal }) => {
      signal.addEventListener('abort', () => { told++; });
      if (++begun === 2) setTimeout(() => stop.abort(), 5);
      await held;
      return 'late';
    });
    const agent = agentWith({ llm, tools: [slow] }, () => ({ tools: [{ name: 'slow', args: { n: 1 } }, { name: 'slow', args: { n: 2 } }] }));
    await expect(agent.start('go', undefined, () => undefined, stop.signal, (e) => events.push(e.type))).rejects.toBeDefined();
    // The tools are still at work, so the run did not wait for them.
    expect(told).toBe(2);
    expect(agent.lastStopReason).toBe('cancelled');
    finish();
    await sleep(80);
    // The tools ended after the run did: nobody hears of it, and nothing leaks.
    expect(events).toEqual(['tool_call', 'tool_call']);
    expect(getEventListeners(stop.signal, 'abort')).toHaveLength(0);
    expect(server.requests).toHaveLength(1);
  });

  it('does not begin the calls that were waiting, nor try a tool again', async () => {
    const stop = new AbortController();
    let ran = 0;
    const fails = named('fails', async () => { ran++; setTimeout(() => stop.abort(), 5); throw new Error('no'); });
    const agent = agentWith({ tools: [fails], toolConfig: { parallel: false, retryPolicy: { maxAttempts: 3, initialDelay: 0.03 } } },
      once({ name: 'fails', args: { n: 1 } }, { name: 'fails', args: { n: 2 } }));
    await expect(agent.chat('go', undefined, stop.signal)).rejects.toBeDefined();
    await sleep(60);
    expect(ran).toBe(1);
  });
});

describe('running out of steps', () => {
  /** Never stops asking for a tool while it may use one. */
  const eager: ModelScript = ({ body, toolNames, index }) =>
    toolNames.length && body.tool_choice !== 'none'
      ? { text: `step ${index + 1}`, tools: [{ name: 'look', args: { q: index } }] }
      : { text: 'best so far' };
  const look = named('look', ({ q }) => `seen ${q}`);

  it.each(PATHS.flatMap(([path, llm]) => [[path, llm, true], [path, llm, false]] as const))(
    'asks once more without tools (%s, %s, stream: %s)', async (_, llm, stream) => {
      const agent = agentWith({ llm, stream, tools: [look], maxIterations: 2 }, eager);
      expect(await agent.chat('go')).toBe('best so far');
      expect(agent.lastStopReason).toBe('max_steps');
      expect(server.requests).toHaveLength(3);
      const last = server.requests[2];
      expect(last.toolMessages.map((m) => m.content)).toEqual(['seen 0', 'seen 1']);
      expect(last.messages.at(-1)).toMatchObject({ role: 'user' });
      // The question about the step limit is not part of the conversation.
      expect(JSON.stringify(agent.getHistory())).not.toContain('step limit');
    });

  it.each(PATHS.flatMap(([path, llm]) => [[path, llm, true], [path, llm, false]] as const))(
    'says when that last answer was cut off (%s, %s, stream: %s)', async (_, llm, stream) => {
      const agent = agentWith({ llm, stream, tools: [look], maxIterations: 1, outputContinuation: false }, (request, index) => {
        const reply = (eager as any)(request, index);
        return reply.tools ? reply : { ...reply, finish: 'length' };
      });
      expect(await agent.chat('go')).toBe('best so far');
      expect(agent.lastStopReason).toBe('length_truncated');
    });

  it('leaves a run that finishes on its last step as it was', async () => {
    const agent = agentWith({ tools: [look], maxIterations: 2 }, [{ tools: [{ name: 'look', args: {} }] }, { text: 'done' }]);
    expect(await agent.chat('go')).toBe('done');
    expect(agent.lastStopReason).toBe('completed');
    expect(server.requests[1].body).not.toHaveProperty('tool_choice', 'none');
  });

  it('gives the last text when the model has nothing to add, and the format that was asked for', async () => {
    const silent = agentWith({ tools: [look], maxIterations: 1 }, () => ({ text: 'half way', tools: [{ name: 'look', args: {} }] }));
    expect(await silent.chat('go')).toBe('half way');
    const shaped = agentWith({ tools: [look], maxIterations: 1, outputSchema: { type: 'object', properties: { a: { type: 'number' } } } },
      (request, index) => (request.body.response_format ? { text: '{"a":1}' } : (eager as any)(request, index)));
    expect(await shaped.chat('go')).toBe('{"a":1}');
    expect(shaped.lastStopReason).toBe('max_steps');
  });

  it('tries only the last question again when it fails', async () => {
    let calls = 0;
    const agent = agentWith({ tools: [look], maxIterations: 1, retry: { maxRetries: 1, baseDelay: 0.001, maxDelay: 0.002 } },
      (request, index) => (index === 1 ? { status: 503 } : (calls++, (eager as any)(request, index))));
    expect(await agent.chat('go')).toBe('best so far');
    expect(agent.lastStopReason).toBe('max_steps');
    expect(calls).toBe(2);
  });

  it('a forced tool is forced once, so that the model can answer', async () => {
    const agent = agentWith({ tools: [look] }, ({ body }) =>
      (body.tool_choice === 'required' ? { tools: [{ name: 'look', args: {} }] } : { text: 'answer' }));
    expect(await agent.chat('go', undefined, undefined, { toolChoice: 'required' })).toBe('answer');
    expect(server.requests.map((r) => r.body.tool_choice)).toEqual(['required', 'auto']);
  });

  it('Claude and Gemini are told that no tool may be used', async () => {
    const options = { messages: [{ role: 'user' as const, content: 'x' }], tools: [{ name: 'look', parameters: {} }] };
    const claude = new AnthropicProvider('claude-sonnet-5-5', { apiKey: 'k', baseUrl: server.origin } as any);
    const gemini = new GoogleProvider('gemini-3-flash', { apiKey: 'k', baseUrl: server.geminiUrl } as any);
    server.setScript(() => ({ text: 'ok' }));
    for (const provider of [claude, gemini]) {
      await provider.generateText({ ...options, toolChoice: 'none' } as any);
      for await (const _ of await provider.streamText({ ...options, toolChoice: 'none' } as any)) { /* read */ }
      await provider.generateText({ ...options, toolChoice: 'auto' } as any);
    }
    const none = [{ type: 'none' }, { type: 'none' }, undefined];
    expect(server.requests.slice(0, 3).map((r) => r.body.tool_choice)).toEqual(none);
    expect(server.requests.slice(3).map((r) => r.body.toolConfig?.functionCallingConfig?.mode)).toEqual(['NONE', 'NONE', undefined]);
  });
});

describe('repeating one call', () => {
  const stuck: ModelScript = ({ body }) => (body.tool_choice === 'none' ? { text: 'I give up' } : { tools: [{ name: 'poll', args: { id: 1 } }] });

  it.each([
    ['answers the same', () => 'pending'],
    ['fails the same way', () => { throw new Error('offline'); }],
  ])('ends with an answer at the 8th call when the tool %s', async (_, reply) => {
    let ran = 0;
    const agent = agentWith({ tools: [named('poll', () => { ran++; return reply(); })] }, stuck);
    expect(await agent.chat('go')).toBe('I give up');
    expect(ran).toBe(7);
    expect(agent.lastStopReason).toBe('max_steps');
    expect(server.requests).toHaveLength(9);
    expect(server.requests[8].toolMessages.at(-1).content).toMatch(/called 8 times/);
    // The next turn starts afresh.
    server.setScript([{ tools: [{ name: 'poll', args: { id: 1 } }] }, { text: 'fine' }]);
    expect(await agent.chat('again')).toBe('fine');
    expect(ran).toBe(8);
  });

  it('tells the model from the 4th equal result on, and only the model', async () => {
    const events: any[] = [];
    const agent = agentWith({ tools: [named('poll', () => 'pending')] }, stuck);
    await agent.start('go', undefined, () => undefined, undefined, (event) => events.push(event));
    const told = server.requests[8].toolMessages.map((m) => m.content);
    expect(told.slice(0, 3)).toEqual(['pending', 'pending', 'pending']);
    expect(told.slice(3, 7)).toEqual([4, 5, 6, 7].map((n) =>
      `pending\n\n"poll" has now given this same result ${n} times in a row. Use what you have, or try something else.`));
    expect(events.filter((e) => e.type === 'tool_result').slice(0, 7).map((e) => e.output)).toEqual(Array(7).fill('pending'));
  });

  it('counts afresh after another result', async () => {
    let ran = 0;
    const agent = agentWith({ tools: [named('poll', () => (++ran === 4 ? 'moved' : 'pending'))] },
      (_, index) => (index < 7 ? { tools: [{ name: 'poll', args: { id: 1 } }] } : { text: 'done' }));
    expect(await agent.chat('go')).toBe('done');
    expect(server.requests[7].rawBody).not.toContain('times in a row');
  });

  it('also when the arguments can never be read', async () => {
    const agent = agentWith({ tools: [named('poll', () => 1)] },
      ({ body }) => (body.tool_choice === 'none' ? { text: 'I give up' } : { tools: [{ name: 'poll', args: '{"id":' }] }));
    expect(await agent.chat('go')).toBe('I give up');
    expect(server.requests).toHaveLength(9);
  });

  it('does not count a tool whose result changes', async () => {
    let ran = 0;
    const agent = agentWith({ tools: [named('poll', () => `${++ran} of 12`)] },
      () => (ran < 12 ? { tools: [{ name: 'poll', args: { id: 1 } }] } : { text: 'ready' }));
    expect(await agent.chat('go')).toBe('ready');
    expect(agent.lastStopReason).toBe('completed');
  });

  it.each<[string, string, () => unknown, number]>([
    ['a search that finds nothing', 'search_docs', () => 'no results', 8],
    ['a call that keeps failing', 'send', () => { throw new Error('offline'); }, 8],
    ['a write that says ok to each', 'save_row', () => 'ok', 12],
  ])('with other arguments each time: %s', async (_, name, reply, times) => {
    let ran = 0;
    const agent = agentWith({ tools: [named(name, () => { ran++; return reply(); })] },
      ({ body }, index) => (body.tool_choice === 'none' || index >= 12 ? { text: 'I give up' } : { tools: [{ name, args: { q: index } }] }));
    expect(await agent.chat('go')).toBe('I give up');
    expect(ran).toBe(times);
    expect(agent.lastStopReason).toBe(times === 8 ? 'max_steps' : 'completed');
    if (times === 8) expect(server.requests.at(-1)!.toolMessages.at(-1).content).toMatch(/called 9 times with the same result\. It was not run again/);
  });

  it('the order of the arguments makes no difference', async () => {
    let ran = 0;
    const agent = agentWith({ tools: [named('poll', () => { ran++; return 'pending'; })] },
      ({ body }, index) => (body.tool_choice === 'none' ? { text: 'I give up' } : { tools: [{ name: 'poll', args: index % 2 ? '{"a":1,"b":2}' : '{ "b":2, "a":1 }' }] }));
    expect(await agent.chat('go')).toBe('I give up');
    expect(ran).toBe(7);
  });

  it('counts the calls of a round once they are known to repeat', async () => {
    let ran = 0;
    const agent = agentWith({ tools: [named('poll', () => { ran++; return 'pending'; })] },
      ({ body }) => (body.tool_choice === 'none' ? { text: 'I give up' } : { tools: Array(5).fill({ name: 'poll', args: { id: 1 } }) }));
    expect(await agent.chat('go')).toBe('I give up');
    expect(ran).toBe(7);
  });

  it('autonomy gives its advice and then ends with an answer too', async () => {
    let ran = 0;
    const agent = agentWith({ autonomy: 'full_auto', tools: [named('poll', () => { ran++; return 'pending'; })] }, stuck);
    expect(await agent.chat('go')).toBe('I give up');
    expect(ran).toBe(2);
    expect(agent.lastStopReason).toBe('max_steps');
    expect(server.requests).toHaveLength(7);
  });
});

it('the terminal asks one question at a time, also for two agents', async () => {
  const input = new PassThrough();
  const output = new PassThrough();
  let asked = '';
  output.on('data', (d) => { asked += d; });
  const ask = createCLIApprovalPrompt({ input, output, promptMessage: ({ toolName }) => `${toolName}? ` });
  const other = createCLIApprovalPrompt({ input, output, promptMessage: ({ toolName }) => `${toolName}? ` });
  const request = (toolName: string) => ({ requestId: toolName, toolInvocationId: toolName, toolName, input: {}, timestamp: 0 });
  const answers = [ask(request('pay')), other(request('delete'))];
  await until(() => asked.includes('pay?'));
  await sleep(30);
  expect(asked).not.toContain('delete?');
  input.write('y\n');
  expect(await answers[0]).toBe(true);
  await until(() => asked.includes('delete?'));
  input.write('n\n');
  expect(await answers[1]).toBe(false);
});

describe('a server that sends the arguments as an object', () => {
  const requests: any[] = [];
  /** Asks for `calls` once, as an answer or as a stream, with each `arguments` as it is given. */
  const serverWith = (calls: Array<{ name: string; arguments: unknown }>): typeof fetch => (async (_: unknown, init: any) => {
    const body = JSON.parse(init.body);
    requests.push(body);
    const done = body.messages.some((m: any) => m.role === 'tool');
    const tool_calls = calls.map((fn, index) => ({ index, id: 'same', type: 'function', function: fn }));
    const message = done ? { role: 'assistant', content: 'done' } : { role: 'assistant', content: null, tool_calls };
    const finish_reason = done ? 'stop' : 'tool_calls';
    return body.stream
      ? new Response(`data: ${JSON.stringify({ choices: [{ index: 0, delta: message, finish_reason }] })}\n\ndata: [DONE]\n\n`, { headers: { 'content-type': 'text/event-stream' } })
      : new Response(JSON.stringify({ choices: [{ index: 0, message, finish_reason }] }), { headers: { 'content-type': 'application/json' } });
  }) as typeof fetch;
  beforeEach(() => { requests.length = 0; });

  it.each([true, false])('runs the tools, and sends text back (stream: %s)', async (stream) => {
    const got: unknown[] = [];
    const agent = agentWith({ stream, tools: [named('look', (args) => { got.push(args); return 'seen'; })],
      fetch: serverWith([{ name: 'look', arguments: { a: 1 } }, { name: 'look', arguments: { a: 3 } }]) });
    expect(await agent.chat('go')).toBe('done');
    expect(got).toEqual([{ a: 1 }, { a: 3 }]);
    const sent = requests[1].messages.find((m: any) => m.tool_calls).tool_calls;
    expect(sent.map((call: any) => call.function.arguments)).toEqual(['{"a":1}', '{"a":3}']);
    expect(new Set(sent.map((call: any) => call.id)).size).toBe(2);
  });

  it('writes to one file in the order of the calls', async () => {
    const { seen, run } = recorder();
    const write = (n: number) => ({ name: 'write_file', arguments: { path: 'a.txt', content: String(n) } });
    const agent = agentWith({ tools: [named('write_file', ({ content }) => run(content))], fetch: serverWith([write(1), write(2)]) });
    expect(await agent.chat('go')).toBe('done');
    expect(seen.log).toEqual(['+1', '-1', '+2', '-2']);
  });
});
