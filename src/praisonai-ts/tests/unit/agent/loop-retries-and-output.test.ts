/**
 * What a turn repeats when something fails, and what it prints.
 *
 * Runs against a local HTTP model server: the faults were in the requests that
 * really left the process, which a mocked client does not show.
 */
import * as http from 'http';
import type { AddressInfo } from 'net';
import { getEventListeners } from 'events';

jest.unmock('openai');

import { Agent, type SimpleAgentConfig } from '../../../src/agent/simple';
import { Judge } from '../../../src/eval/judge';
import { Logger } from '../../../src/utils/logger';

type Reply = { text?: string; tool?: string; status?: number };

/** Scripted chat completions, streamed or not as the request asks. */
async function startServer() {
  const requests: any[] = [];
  let script: Reply[] = [];
  const server = http.createServer((req, res) => {
    let raw = '';
    req.on('data', (part) => { raw += part; });
    req.on('end', () => {
      const body = JSON.parse(raw);
      requests.push(body);
      const reply = script.shift() ?? { text: 'ok' };
      if (reply.status) {
        // x-should-retry: the client must not hide the failure from the agent.
        res.writeHead(reply.status, { 'content-type': 'application/json', 'x-should-retry': 'false' });
        res.end(JSON.stringify({ error: { message: `status ${reply.status}` } }));
        return;
      }
      const calls = reply.tool
        ? [{ index: 0, id: `call_${requests.length}`, type: 'function', function: { name: reply.tool, arguments: '{"amount":"5"}' } }]
        : undefined;
      if (body.stream) {
        res.writeHead(200, { 'content-type': 'text/event-stream' });
        const chunk = (delta: object, finish: string | null = null) =>
          res.write(`data: ${JSON.stringify({ choices: [{ index: 0, delta, finish_reason: finish }] })}\n\n`);
        if (reply.text) chunk({ content: reply.text });
        if (calls) chunk({ tool_calls: calls });
        chunk({}, calls ? 'tool_calls' : 'stop');
        res.end('data: [DONE]\n\n');
        return;
      }
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({
        choices: [{
          index: 0,
          message: { role: 'assistant', content: reply.text ?? null, ...(calls ? { tool_calls: calls } : {}) },
          finish_reason: calls ? 'tool_calls' : 'stop',
        }],
      }));
    });
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  return {
    url: `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1`,
    requests,
    script: (...replies: Reply[]) => { script = replies; },
    close: () => new Promise<void>((resolve) => { server.closeAllConnections(); server.close(() => resolve()); }),
  };
}

let server: Awaited<ReturnType<typeof startServer>>;
let paid: number;
let stdout: string;
let spies: jest.SpyInstance[];

const agentWith = (extra: Partial<SimpleAgentConfig> = {}) => new Agent({
  instructions: 'x', apiKey: 'test', baseURL: server.url, verbose: false, ...extra,
});
const payTool = {
  tools: [{ type: 'function', function: { name: 'pay', parameters: { type: 'object', properties: { amount: { type: 'string' } } } } }],
  toolFunctions: { pay: () => { paid++; return 'paid 5'; } },
};
const retry = { maxRetries: 2, baseDelay: 0.001, maxDelay: 0.002 };
const roles = (request: any) => request.messages.map((m: any) => m.role);
const textOf = (request: any) => JSON.stringify(request.messages);

beforeEach(async () => {
  server = await startServer();
  paid = 0;
  stdout = '';
  const keep = (...parts: unknown[]) => { stdout += parts.join(' '); return true; };
  spies = [
    jest.spyOn(process.stdout, 'write').mockImplementation(keep as any),
    jest.spyOn(console, 'log').mockImplementation(keep as any),
    jest.spyOn(console, 'error').mockImplementation(() => undefined),
    jest.spyOn(console, 'warn').mockImplementation(() => undefined),
  ];
});
afterEach(async () => {
  spies.forEach((spy) => spy.mockRestore());
  Logger.setVerbose(true);
  await server.close();
});

describe('retry after a failed model call', () => {
  it.each([false, true])('repeats only the model call when a tool already ran (stream: %s)', async (stream) => {
    server.script({ text: 'Paying now.', tool: 'pay' }, { status: 429 }, { status: 429 }, { text: 'all paid' });
    const seen: string[] = [];
    const events: string[] = [];
    const answer = await agentWith({ ...payTool, retry, stream })
      .start('pay 5', undefined, (t) => seen.push(t), undefined, (e) => events.push(e.type));
    expect(answer).toBe('all paid');
    expect(paid).toBe(1);
    expect(events).toEqual(['tool_call', 'tool_result']);
    expect(server.requests).toHaveLength(4);
    expect(server.requests[2]).toEqual(server.requests[1]);
    expect(server.requests[3]).toEqual(server.requests[1]);
    expect(roles(server.requests[3])).toEqual(['system', 'user', 'assistant', 'tool']);
    if (stream) expect(seen).toEqual(['Paying now.', 'all paid']);
  });

  it('does the same on the AI SDK path', async () => {
    const asked: string[][] = [];
    const replies = [{ text: '', toolCalls: [{ id: 'c1', type: 'function', function: { name: 'pay', arguments: '{}' } }] }, null, { text: 'all paid' }];
    const agent = agentWith({ ...payTool, retry, stream: false, llm: 'anthropic/claude-sonnet-4-5', baseURL: undefined });
    (agent as any)._useAISDKBackend = true;
    (agent as any).getBackend = async () => ({
      generateText: async ({ messages }: any) => {
        asked.push(messages.map((m: any) => m.role));
        const reply = replies.shift();
        if (!reply) throw Object.assign(new Error('slow down'), { status: 429 });
        return reply;
      },
    });
    await expect(agent.chat('pay 5')).resolves.toBe('all paid');
    expect(paid).toBe(1);
    expect(asked).toEqual([['system', 'user'], ['system', 'user', 'assistant', 'tool'], ['system', 'user', 'assistant', 'tool']]);
  });

  it('keeps the tool results when the structured answer fails', async () => {
    server.script({ tool: 'pay' }, { text: 'draft' }, { status: 503 }, { text: 'draft' }, { text: '{"ok":true}' });
    const answer = await agentWith({
      ...payTool, retry, stream: false, outputSchema: { type: 'object', properties: { ok: { type: 'boolean' } } },
    }).chat('pay 5');
    expect(answer).toBe('{"ok":true}');
    expect(paid).toBe(1);
  });

  it('counts the rounds before the failure toward maxIterations', async () => {
    server.script({ tool: 'pay' }, { status: 429 }, { tool: 'pay' }, { tool: 'pay' });
    await expect(agentWith({ ...payTool, retry, stream: false, maxIterations: 2 }).chat('go')).rejects.toThrow(/maximum tool-call iterations/);
    expect(paid).toBe(2);
  });

  it('gives up after maxRetries, with the tool still run once', async () => {
    server.script({ tool: 'pay' }, { status: 429 }, { status: 429 }, { status: 429 });
    await expect(agentWith({ ...payTool, retry, stream: false }).chat('pay 5')).rejects.toThrow(/429/);
    expect(paid).toBe(1);
    expect(server.requests).toHaveLength(4);
  });

  it('stops waiting for the next try when the run is cancelled', async () => {
    // The wait is longer than the time limit of the test: that the run ends is the proof.
    server.script({ status: 429 });
    const controller = new AbortController();
    const agent = agentWith({ retry: { maxRetries: 2, baseDelay: 300, maxDelay: 300 }, stream: false });
    // The warning is written just before the wait begins.
    const warn = jest.spyOn(Logger, 'warn').mockImplementation(async () => { setTimeout(() => controller.abort(), 5); });
    await expect(agent.chat('x', undefined, controller.signal)).rejects.toMatchObject({ name: 'AbortError' });
    warn.mockRestore();
    expect(agent.lastStopReason).toBe('cancelled');
    expect(server.requests).toHaveLength(1);
    expect(getEventListeners(controller.signal, 'abort')).toHaveLength(0);
  });
});

describe('a run cancelled before it starts', () => {
  it.each([true, false])('does not call a model object (stream: %s)', async (stream) => {
    const generateText = jest.fn(async () => ({ text: 'late', finishReason: 'stop' }));
    const model: any = {
      providerId: 'fake',
      modelId: 'm',
      generateText,
      streamText: async () => (async function* () { yield await generateText(); })(),
    };
    const agent = agentWith({ llm: model, stream });
    await expect(agent.chat('x', undefined, AbortSignal.abort())).rejects.toMatchObject({ code: 'CANCELLED' });
    expect(generateText).not.toHaveBeenCalled();
    expect(agent.lastStopReason).toBe('cancelled');
  });
});

describe('running out of tool rounds', () => {
  it.each([true, false])('says max_steps with a model object too (stream: %s)', async (stream) => {
    const reply = { text: '', toolCalls: [{ id: 'c1', type: 'function', function: { name: 'pay', arguments: '{}' } }] };
    const model: any = {
      providerId: 'fake',
      modelId: 'm',
      generateText: async () => reply,
      streamText: async () => (async function* () { yield reply; })(),
    };
    const agent = agentWith({ ...payTool, llm: model, stream, maxIterations: 2 });
    await expect(agent.chat('go')).rejects.toThrow(/maximum tool-call iterations/);
    expect(agent.lastStopReason).toBe('max_steps');
  });
});

describe('guardrail retry', () => {
  const guard = (reason: string) => (text: string) => (/bad/.test(text)
    ? { status: 'failed' as const, message: reason }
    : { status: 'passed' as const });

  it.each([
    ['streaming', { stream: true }],
    ['not streaming', { stream: false }],
    ['streaming with tools', { stream: true, ...payTool }],
    ['not streaming with tools', { stream: false, ...payTool }],
  ])('sends the rejected answer and the reason: %s', async (_name, extra) => {
    server.script({ text: 'bad answer' }, { text: 'good answer' });
    const agent = agentWith({ ...extra, guardrails: guard('needs a postcode'), maxGuardrailRetries: 1 });
    await expect(agent.chat('address?')).resolves.toBe('good answer');
    const retried = server.requests[1].messages;
    expect(roles(server.requests[1])).toEqual(['system', 'user', 'assistant', 'user']);
    expect(retried[1].content).toBe('address?');
    expect(retried[2].content).toBe('bad answer');
    expect(retried[3].content).toContain('needs a postcode');
  });

  it('keeps every reason, and does not run the tool again', async () => {
    server.script({ tool: 'pay' }, { text: 'bad one' }, { text: 'bad two' }, { text: 'fine' });
    let n = 0;
    const agent = agentWith({
      ...payTool, stream: false, maxGuardrailRetries: 2,
      guardrails: (text: string) => (/bad/.test(text) ? { status: 'failed', message: `reason ${++n}` } : { status: 'passed' }),
    });
    await expect(agent.chat('pay 5')).resolves.toBe('fine');
    expect(paid).toBe(1);
    expect(roles(server.requests[3])).toEqual(['system', 'user', 'assistant', 'tool', 'assistant', 'user', 'assistant', 'user']);
    expect(textOf(server.requests[3])).toMatch(/reason 1.*reason 2/);
  });
});

describe('verbose: false', () => {
  it.each([true, false])('prints nothing to stdout (stream: %s)', async (stream) => {
    const quiet = agentWith({ ...payTool, stream, retry });
    // Output settings are shared: an agent made later must not undo this one's.
    agentWith({ verbose: true });
    server.script({ text: 'Paying.', tool: 'pay' }, { status: 429 }, { text: 'done' });
    await quiet.chat('pay 5');
    await quiet.start('again');
    server.script({ status: 400 });
    await expect(quiet.chat('fails')).rejects.toThrow();
    expect(stdout).toBe('');
  });

  it('control: a verbose agent still prints its answer', async () => {
    server.script({ text: 'hello' });
    await agentWith({ verbose: true }).chat('hi');
    expect(stdout).toContain('hello');
  });

  it('logs why a tool failed', async () => {
    server.script({ tool: 'pay' }, { text: 'sorry' });
    await agentWith({ ...payTool, toolFunctions: { pay: () => { throw new Error('card declined'); } } }).chat('pay 5');
    const logged = (console.error as unknown as jest.SpyInstance).mock.calls.flat().join('\n');
    expect(logged).toContain('Error executing tool pay: card declined');
    expect(logged).toContain('"stack"');
  });
});

describe('text passed between agents', () => {
  const previous = 'costs $$5 and $& and $1';

  it('replaces {{previous}} with the exact text', async () => {
    await agentWith({ stream: false }).chat('Use: {{previous}}!', previous);
    expect(server.requests[0].messages[1].content).toBe(`Use: ${previous}!`);
  });

  it('gives the judge the exact text', () => {
    const prompt = (new Judge() as any).buildPrompt(`${previous} {expected}`, 'E', null, '$& in');
    expect(prompt).toContain(`${previous} {expected}`);
    expect(prompt).toContain('$& in');
    const custom = new Judge({ criteriaConfig: { promptTemplate: '{input_text}|{output}|{other}' } as any }) as any;
    expect(custom.buildPrompt(previous, null, null, '$$')).toBe(`$$|${previous}|{other}`);
  });
});

describe('one cancel signal for many runs', () => {
  it('leaves no listener behind', async () => {
    const { signal } = new AbortController();
    const agent = agentWith();
    const shared = agentWith({ signal });
    for (let i = 0; i < 20; i++) {
      await agent.chat(`a${i}`, undefined, signal);
      await agent.start(`b${i}`, undefined, undefined, signal);
      await shared.chat(`c${i}`);
      for await (const _ of agent.stream(`d${i}`, { signal })) { /* read to the end */ }
      for await (const _ of agent.streamEvents(`e${i}`, { signal })) break;
    }
    server.script({ status: 400 });
    await expect(agent.chat('fails', undefined, signal)).rejects.toThrow();
    expect(getEventListeners(signal, 'abort')).toHaveLength(0);
  });

  it('still cancels, and stream() follows the agent signal too', async () => {
    const controller = new AbortController();
    const agent = agentWith({ signal: controller.signal });
    controller.abort(new Error('stop now'));
    await expect(agent.chat('x')).rejects.toThrow();
    await expect((async () => { for await (const _ of agent.stream('x')) { /* none */ } })()).rejects.toThrow();
    expect(server.requests).toHaveLength(0);
  });
});
