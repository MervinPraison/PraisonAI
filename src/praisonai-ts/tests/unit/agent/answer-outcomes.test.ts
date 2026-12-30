/** What Agent.chat reports when the model's answer did not finish normally. */
jest.unmock('openai');

import http from 'node:http';
import type { AddressInfo } from 'node:net';
import { startModelServer } from '../../helpers/http-model-server';
import { LLMError } from '../../../src/errors';
import { Agent } from '../../../src/agent/simple';
import { ScriptedModel } from '../../../src/model-harness/scripted';
import { AnthropicProvider } from '../../../src/llm/providers/anthropic';

let mode: 'length' | 'emptyLength' | 'cut' | 'hang' | 'stop' = 'stop';
let server: http.Server;
let origin = '';

beforeAll(async () => {
  server = http.createServer((req, res) => {
    let raw = '';
    req.on('data', (d) => { raw += d; });
    req.on('end', () => {
      const stream = Boolean(JSON.parse(raw).stream);
      const claude = req.url!.includes('/messages');
      const text = mode === 'emptyLength' ? '' : 'half';
      const limited = mode === 'length' || mode === 'emptyLength';
      const reason = claude ? (limited ? 'max_tokens' : 'end_turn') : (limited ? 'length' : 'stop');
      if (!stream) {
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify(claude
          ? { content: text ? [{ type: 'text', text }] : [], stop_reason: reason }
          : { choices: [{ index: 0, message: { role: 'assistant', content: text }, finish_reason: reason }] }));
        return;
      }
      const send = (e: object) => res.write(`data: ${JSON.stringify(e)}\n\n`);
      res.writeHead(200, { 'content-type': 'text/event-stream' });
      res.flushHeaders();
      if (text) send(claude
        ? { type: 'content_block_delta', delta: { type: 'text_delta', text } }
        : { choices: [{ index: 0, delta: { content: text } }] });
      if (mode === 'hang') return;
      if (mode !== 'cut') {
        if (claude) { send({ type: 'message_delta', delta: { stop_reason: reason } }); send({ type: 'message_stop' }); }
        else send({ choices: [{ index: 0, delta: {}, finish_reason: reason }] });
      }
      res.end();
    });
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  origin = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
});
afterAll(async () => {
  server.closeAllConnections();
  await new Promise((resolve) => server.close(resolve));
});
beforeEach(() => {
  jest.spyOn(console, 'error').mockImplementation(() => {});
  jest.spyOn(console, 'log').mockImplementation(() => {});
  jest.spyOn(process.stdout, 'write').mockImplementation(() => true);
});
afterEach(() => jest.restoreAllMocks());

function make(vendor: string, stream: boolean, withTools: boolean): Agent {
  const add = (a: number) => a;
  const base = { instructions: 'x', stream, verbose: false, outputContinuation: false, ...(withTools ? { tools: [add] } : {}) };
  if (vendor === 'openai') return new Agent({ ...base, llm: 'gpt-4o-mini', apiKey: 'test', baseURL: `${origin}/v1` });
  const agent = new Agent({ ...base, llm: 'anthropic/claude-x' });
  jest.spyOn(agent as any, 'getBackend').mockResolvedValue(new AnthropicProvider('claude-x', { apiKey: 'test', baseUrl: origin }));
  return agent;
}

it('an error names the agent that failed, and its run', async () => {
  const refusing = await startModelServer(() => ({ text: '' }));
  const settings = { instructions: 'x', stream: false, verbose: false, llm: 'gpt-4o-mini', apiKey: 'test', baseURL: refusing.url };
  const failureOf = (agent: Agent, method: 'chat' | 'start' | 'run' = 'chat') => (agent[method] as any)('hi').then(() => undefined, (error: unknown) => error);
  try {
    for (const [script, runtime] of [[{ status: 401 }, undefined], [{ status: 401 }, true], [{ text: '', finish: 'length' }, undefined], [{ text: '', finish: 'content_filter' }, undefined]] as const) {
      refusing.setScript(() => script as any);
      const agent = new Agent({ ...settings, name: 'n1', runtime } as any);
      for (const method of ['chat', 'start', 'run'] as const) {
        const error: any = await failureOf(agent, method);
        expect([script, error?.agentId, error?.runId]).toEqual([script, 'n1', agent['runId']]);
        expect(error.toDict()).toMatchObject({ agent_id: 'n1', run_id: agent['runId'] });
      }
    }
    refusing.setScript(() => ({ status: 401 } as any));
    const inner = new Agent({ ...settings, name: 'inner' });
    const outer = new Agent({ ...settings, name: 'outer' });
    jest.spyOn(outer as any, 'runTurnOnce').mockImplementation(() => inner.chat('hi'));
    expect(await failureOf(outer)).toMatchObject({ agentId: 'inner', runId: inner['runId'] });
  } finally {
    await refusing.close();
  }
});

const VARIANTS = ['openai', 'anthropic'].flatMap((vendor) =>
  [true, false].flatMap((stream) => [true, false].map((tools) => [vendor, stream, tools] as const)));

describe.each(VARIANTS)('%s, stream %s, tools %s', (vendor, stream, tools) => {
  it('tells a finished, a limited and an empty answer apart', async () => {
    const agent = make(vendor, stream, tools);
    mode = 'stop';
    expect(await agent.chat('hi')).toBe('half');
    expect(agent.lastStopReason).toBe('completed');
    mode = 'length';
    expect(await agent.chat('hi')).toBe('half');
    expect(agent.lastStopReason).toBe('length_truncated');
    mode = 'emptyLength';
    await expect(agent.chat('hi')).rejects.toMatchObject({ code: 'TOKEN_LIMIT' });
    expect(agent.lastStopReason).toBe('error');
  });

  if (!stream) return;

  it('rejects a cut and a cancelled answer, and keeps neither in the history', async () => {
    const agent = make(vendor, stream, tools);
    mode = 'cut';
    await expect(agent.chat('hi')).rejects.toMatchObject({ code: 'INCOMPLETE', partialText: 'half' });
    expect(agent.lastStopReason).toBe('error');
    mode = 'hang';
    const controller = new AbortController();
    setTimeout(() => controller.abort(), 60);
    await expect(agent.chat('hi', undefined, controller.signal)).rejects.toMatchObject({ code: 'CANCELLED' });
    expect(agent.lastStopReason).toBe('cancelled');
    expect(JSON.stringify(agent.getHistory())).not.toContain('half');
  });
});

/** A model object may report a failure through the finish reason instead of throwing. */
class FailingModel extends ScriptedModel {
  async generateText(options: any): Promise<any> {
    return { ...(await super.generateText(options)), finishReason: 'error' };
  }
}

it('reports an answer that stopped with an error', async () => {
  const agent = new Agent({ instructions: 'x', llm: new FailingModel(['half', '']), stream: false, verbose: false });
  expect(await agent.chat('hi')).toBe('half');
  expect(agent.lastStopReason).toBe('error');
  const error = await agent.chat('hi').catch((thrown) => thrown);
  expect(error).toBeInstanceOf(LLMError);
  expect(error).toMatchObject({ message: expect.stringContaining('stopped with an error'), provider: expect.any(String), modelName: expect.not.stringMatching(/^unknown$/) });
  expect(agent.lastStopReason).toBe('error');
});

it.each([true, false])('an empty answer of a model that finished is an empty text (stream: %s)', async (stream) => {
  const silent = await startModelServer([{ text: '' }]);
  const agent = new Agent({ instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: silent.url, stream, verbose: false });
  expect(await agent.chat('hi').finally(() => silent.close())).toBe('');
});

describe.each([true, false])('a filter that leaves no answer (stream: %s)', (stream) => {
  it.each([true, false])('is told from a failure of the service (tools: %s)', async (tools) => {
    const filter = await startModelServer(() => ({ text: '', finish: 'content_filter' }));
    try {
      const agent = new Agent({
        instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: filter.url, stream, verbose: false,
        ...(tools && { tools: [function look() { return 'sun'; }] }),
      });
      await expect(agent.chat('hi')).rejects.toMatchObject({ code: 'REFUSED' });
      expect(agent.lastStopReason).toBe('content_filtered');
      expect(await agent.chat('hi', { returnOutcome: true } as any)).toMatchObject({ reason: 'refused', stopReason: 'content_filtered' });
      filter.setScript(() => ({ status: 400 }));
      await expect(agent.chat('hi')).rejects.toBeInstanceOf(LLMError);
      expect(agent.lastStopReason).toBe('error');
    } finally {
      await filter.close();
    }
  });
});

/** `ai` 7 throws when a model calls a tool although it was told not to. */
class DisobedientModel extends ScriptedModel {
  async generateText(options: any): Promise<any> {
    if (options.toolChoice !== 'none') return super.generateText(options);
    return this.refuse();
  }
  async streamText(options: any): Promise<any> {
    if (options.toolChoice !== 'none') return super.streamText(options);
    return this.refuse();
  }
  private refuse(): never {
    throw Object.assign(new Error('refused'), {
      cause: { name: 'AI_ToolChoiceViolationError', content: [{ type: 'text', text: 'It is sunny.' }, { type: 'tool-call', toolName: 'look' }] },
    });
  }
}

it('keeps the text of a last answer that also calls a tool', async () => {
  const llm = new DisobedientModel([{ toolCalls: [{ name: 'look', arguments: {} }] }] as any);
  const agent = new Agent({ instructions: 'x', llm, tools: [function look() { return 'sun'; }], maxIterations: 1, stream: false, verbose: false } as any);
  expect(await agent.chat('hi')).toBe('It is sunny.');
  expect(agent.lastStopReason).toBe('max_steps');
});

it('streams that text too, after the text of an earlier round', async () => {
  const llm = new DisobedientModel([{ text: 'Let me look. ', toolCalls: [{ name: 'look', arguments: {} }] }] as any);
  const agent = new Agent({ instructions: 'x', llm, tools: [function look() { return 'sun'; }], maxIterations: 1, verbose: false } as any);
  let text = '';
  for await (const part of agent.stream('hi')) text += part;
  expect(text).toBe('Let me look. It is sunny.');
});

describe('lastStopReason of a run that rejects', () => {
  const agentWith = (extra: object) =>
    new Agent({ instructions: 'x', verbose: false, llm: 'gpt-4o-mini', apiKey: 'test', baseURL: `${origin}/v1`, ...extra });
  beforeEach(() => { mode = 'stop'; });

  it('is error when a guardrail rejects the answer', async () => {
    const agent = agentWith({ guardrails: () => [false, 'no'] });
    await expect(agent.start('hi')).rejects.toThrow('blocked the response');
    expect(agent.lastStopReason).toBe('error');
  });

  it('is error when the run stops before the model call, also after a good run', async () => {
    let block = false;
    const agent = agentWith({ hooks: { agent_start: () => (block ? null : undefined) } });
    await agent.start('hi');
    expect(agent.lastStopReason).toBe('completed');
    block = true;
    await expect(agent.start('hi')).rejects.toThrow('blocked by an agent_start hook');
    expect(agent.lastStopReason).toBe('error');
  });
});
