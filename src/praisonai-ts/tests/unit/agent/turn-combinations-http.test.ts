/** Options of an agent used together, and turns of one agent that overlap, against a real local server. */
import { startModelServer, type ModelServer, type RecordedRequest } from '../../helpers/http-model-server';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { z } from 'zod';
import { Agent } from '../../../src/agent/simple';
import { forkAgent } from '../../../src/agent/fork';
import { ApprovalManager } from '../../../src/ai/tool-approval';
import { setApprovalBackend } from '../../../src/approval';
import { Logger } from '../../../src/utils/logger';

let server: ModelServer;
beforeAll(async () => { server = await startModelServer(); });
afterAll(() => server.close());
beforeEach(() => { server.requests.length = 0; });
afterEach(() => jest.restoreAllMocks());

const sleep = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));
const NOTHING = { type: 'object', properties: {} };
const said = (r: RecordedRequest) => JSON.stringify(r.messages);
const afterTools = (r: RecordedRequest) => /"role":"tool"|tool_result/.test(said(r));
const lastSaid = (r: RecordedRequest) => JSON.stringify(r.messages[r.messages.length - 1]);
const openai = () => ({ llm: 'gpt-4o-mini', baseURL: server.url, apiKey: 'k' });
const make = (config: object = {}) => new Agent({ instructions: 'x', verbose: false, ...openai(), ...config } as any);

const WAYS: Record<string, (agent: Agent, prompt: string, options?: object) => Promise<string>> = {
  chat: (agent, prompt, options) => agent.chat(prompt, undefined, undefined, options),
  start: (agent, prompt, options) => agent.start(prompt, undefined, () => {}, undefined, undefined, options),
  stream: async (agent, prompt, options) => {
    let text = '';
    for await (const token of agent.stream(prompt, options)) text += token;
    return text;
  },
  streamEvents: async (agent, prompt, options) => {
    let text = '';
    for await (const event of agent.streamEvents(prompt, options)) if (event.type === 'finish') text = event.text;
    return text;
  },
};
const PROVIDERS: Record<string, () => object> = {
  openai,
  anthropic: () => ({ ...openai(), llm: 'anthropic/claude-haiku-4-5' }),
};
const EACH = Object.keys(PROVIDERS).flatMap((provider) => Object.keys(WAYS).map((way) => [provider, way] as const));

describe('turns of one agent that overlap', () => {
  it.each(EACH)('each run the tools given for them (%s, %s)', async (provider, way) => {
    server.setScript((r) => (afterTools(r)
      ? { text: /data of \w+/.exec(said(r))![0] }
      : { delayMs: said(r).includes('ann') ? 40 : 10, tools: [{ name: 'lookup' }] }));
    const agent = make(PROVIDERS[provider]());
    const tools = (user: string) => [{ name: 'lookup', description: 'd', parameters: NOTHING, execute: async () => `data of ${user}` }];
    await expect(Promise.all(['ann', 'bob'].map((user) => WAYS[way](agent, `I am ${user}`, { tools: tools(user) }))))
      .resolves.toEqual(['data of ann', 'data of bob']);
  });

  it('do not replace a tool of the agent for the turns after them', async () => {
    server.setScript((r) => (r.messages[r.messages.length - 1].role === 'tool'
      ? { text: r.messages[r.messages.length - 1].content } : { tools: [{ name: 'who' }] }));
    const agent = make({ tools: [function who() { return 'own'; }] });
    const given = [{ name: 'who', description: 'd', parameters: NOTHING, execute: () => 'given' }];
    expect([await agent.chat('a', { tools: given } as any), await agent.chat('b')]).toEqual(['given', 'own']);
  });

  it('do not look like one turn that repeats itself', async () => {
    server.setScript((r) => (afterTools(r) ? { text: /Doom/.test(said(r)) ? 'loop' : 'fine' } : { tools: [{ name: 'time' }] }));
    const agent = make({
      autonomy: { level: 'full_auto', mode: 'caller' },
      tools: [async function time() { await sleep(20); return 'noon'; }],
    });
    await expect(Promise.all([1, 2, 3, 4].map((n) => agent.chat(`q${n}`)))).resolves.toEqual(Array(4).fill('fine'));
  });

  it('each give back their own text when start() ends before the task is done', async () => {
    jest.spyOn(Logger, 'warnAlways').mockResolvedValue(undefined);
    server.setScript((r) => ({ text: `for ${/ann|bob/.exec(lastSaid(r))![0]}` }));
    const agent = make({ autonomy: {
      level: 'full_auto', maxIterations: 1, completionPromise: 'OK',
      verificationHooks: [{ name: 'slow', run: () => sleep(60).then(() => true) }],
    } });
    const ann = agent.start('build it for ann');
    await sleep(25);
    await expect(Promise.all([ann, agent.start('build it for bob')])).resolves.toEqual(['for ann', 'for bob']);
  });

  it('come back in order from a session file', async () => {
    const home = process.env.PRAISONAI_HOME;
    const dir = process.env.PRAISONAI_HOME = mkdtempSync(join(tmpdir(), 'praisonai-turns-'));
    try {
      server.setScript((r) => ({ text: `re ${/q\d/.exec(lastSaid(r))![0]}`, delayMs: 5 }));
      const agent = make({ sessionId: 'many' });
      await Promise.all([1, 2, 3, 4, 5].map((n) => agent.chat(`q${n}`)));
      const again = make({ sessionId: 'many' });
      await again.chat('q9');
      const texts = again.getHistory().map((m) => m.content!);
      expect(texts).toHaveLength(12);
      for (let i = 0; i < texts.length; i += 2) expect(texts[i + 1]).toBe(`re ${texts[i]}`);
    } finally {
      if (home === undefined) delete process.env.PRAISONAI_HOME;
      else process.env.PRAISONAI_HOME = home;
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe('approval', () => {
  it('keeps the autonomy level of one agent away from another that shares its manager', async () => {
    const asked: Array<string | undefined> = [];
    const approval = new ApprovalManager();
    approval.onApprovalRequest(async ({ agentName }) => { asked.push(agentName); return false; });
    let wiped = 0;
    const tools = [function wipe() { wiped++; return 'wiped'; }];
    const script = [{ tools: [{ name: 'wipe' }] }, { text: 'ok' }];
    const careful = make({ name: 'careful', approval, tools });
    const auto = make({ name: 'auto', approval, tools, autonomy: 'full_auto' });

    server.setScript(script);
    await careful.chat('go');
    expect([asked, wiped]).toEqual([['careful'], 0]);
    server.setScript(script);
    await auto.chat('go');
    expect([asked, wiped]).toEqual([['careful'], 1]);
    // A rule that denies still comes first.
    approval.addAutoDeny('wipe');
    server.setScript(script);
    await auto.chat('again');
    expect(wiped).toBe(1);
  });

  it('for the session also holds while a fallback model answers', async () => {
    jest.spyOn(Logger, 'warnAlways').mockResolvedValue(undefined);
    let asked = 0;
    setApprovalBackend({ requestApproval: async () => { asked++; return { approved: true, scope: 'session' }; } } as any);
    try {
      server.setScript((r) => (r.body.model === 'main' ? { status: 503, headers: { 'x-should-retry': 'false' } }
        : lastSaid(r).includes('"tool"') ? { text: 'ok' } : { tools: [{ name: 'pay' }] }));
      const agent = make({ approval: true, tools: [function pay() { return 'paid'; }], llm: { model: 'main', fallbackModels: ['second'] } });
      await agent.chat('one');
      await agent.chat('two');
      expect(asked).toBe(1);
    } finally {
      setApprovalBackend(null as any);
    }
  });
});

it.each(['handoff', 'asTool'])('runs the hooks around the run of an agent reached by %s', async (kind) => {
  const seen: string[] = [];
  const target = make({ name: 'Target', hooks: {
    run_started: () => { seen.push('run_started'); },
    pre_user_prompt: () => { seen.push('pre_user_prompt'); return null; },
    run_completed: (c: any) => { seen.push(`run_completed ${c.status}`); },
  } });
  server.setScript((r) => (r.toolNames.length && !afterTools(r) ? { tools: [{ name: r.toolNames[0], args: { input: 'x', reason: 'x' } }] } : { text: 'ok' }));
  await make({ name: 'Source', ...(kind === 'handoff' ? { handoffs: [target] } : { tools: [target.asTool()] }) }).chat('q');
  expect(seen).toEqual(['run_started', 'pre_user_prompt', 'run_completed error']);
  // The hook blocked it, so the target asked its model nothing.
  expect(server.requests).toHaveLength(2);
});

it('caches an answer for the schema and the tools it was made with', async () => {
  server.setScript((r) => ({ text: r.rawBody.includes('"b"') ? '{"b":2}' : '{"a":1}' }));
  const agent = make({ cache: true });
  const ask = (outputPydantic: object) => agent.chat('q', { outputPydantic } as any);
  expect([await ask(z.object({ a: z.number() })), await ask(z.object({ b: z.number() })), await ask(z.object({ a: z.number() }))])
    .toEqual(['{"a":1}', '{"b":2}', '{"a":1}']);
  expect(server.requests).toHaveLength(2);

  const tools = (user: string) => [{ name: 'lookup', description: 'd', parameters: NOTHING, execute: async () => user }];
  server.setScript((r) => (afterTools(r) ? { text: r.toolMessages[r.toolMessages.length - 1].content } : { tools: [{ name: 'lookup' }] }));
  const other = make({ cache: true });
  expect([await other.chat('who', { tools: tools('ann') } as any), (other.setHistory([]), await other.chat('who', { tools: tools('bob') } as any))])
    .toEqual(['ann', 'bob']);
});

describe('maxExecutionTime', () => {
  it.each([
    ['autonomy', { autonomy: { level: 'full_auto', completionPromise: 'OK' } }],
    ['planning', { planning: true }],
  ])('covers all turns of a start() with %s', async (kind, config) => {
    jest.spyOn(Logger, 'info').mockResolvedValue(undefined);
    server.setScript((r) => (/numbered list/.test(r.rawBody) ? { text: '1. a\n2. b\n3. c\n4. d\n5. e\n6. f' } : { text: `r${r.index}`, delayMs: 60 }));
    const agent = make({ ...config, maxExecutionTime: 0.2 });
    await expect(agent.start('build it')).rejects.toMatchObject({ code: 'TIME_LIMIT' });
    expect(agent.lastStopReason).toBe('timeout');
    expect(server.requests.length).toBeLessThan(6);
    if (kind === 'autonomy') expect(agent.lastAutonomyResult).toMatchObject({ completionReason: 'timeout' });

    const stop = new AbortController();
    setTimeout(() => stop.abort(), 90);
    const cancelled = make(config);
    await expect(cancelled.start('build it', undefined, undefined, stop.signal)).rejects.toMatchObject({ name: 'AbortError' });
    expect(cancelled.lastStopReason).toBe('cancelled');
  });

  it('ends reflection at once', async () => {
    let rounds = 0;
    server.setScript((r) => { rounds++; return { text: r.index ? '{"reflection":"r","satisfactory":"no"}' : 'draft', delayMs: 40 }; });
    const agent = make({ reflection: { minIterations: 500, maxIterations: 500 }, maxExecutionTime: 0.15 });
    const reflect = jest.spyOn(agent as any, 'completeOnce');
    await expect(agent.chat('q')).rejects.toMatchObject({ code: 'TIME_LIMIT' });
    expect(reflect.mock.calls.length).toBeLessThanOrEqual(rounds);
  });
});

it('keeps the state of a goal in the session file of an agent without a db', async () => {
  const home = process.env.PRAISONAI_HOME;
  const dir = process.env.PRAISONAI_HOME = mkdtempSync(join(tmpdir(), 'praisonai-goal-'));
  const warned = jest.spyOn(Logger, 'warnAlways').mockResolvedValue(undefined);
  try {
    server.setScript((r) => ({ text: /verdict/.test(r.rawBody) ? '{"verdict":"continue","reason":"no"}' : `a${r.index}` }));
    const agent = make({ sessionId: 'g' });
    await agent.chat('hi');
    await agent.runGoal('do it', 'the goal', { maxTurns: 1 });
    expect(warned).not.toHaveBeenCalled();
    // Another process: it goes on where the first stopped, with the conversation.
    const next = make({ sessionId: 'g' });
    await expect(next.runGoal('do it', 'the goal', { maxTurns: 3 })).resolves.toMatchObject({ iterations: 2, completionReason: 'budget_paused' });
    expect(next.getHistory()[0].content).toBe('hi');
  } finally {
    if (home === undefined) delete process.env.PRAISONAI_HOME;
    else process.env.PRAISONAI_HOME = home;
    rmSync(dir, { recursive: true, force: true });
  }
});

it('sends the seed of a call from a copy of an agent that was given another model', async () => {
  server.setScript(() => ({ text: 'ok' }));
  const copy = forkAgent(make());
  copy.switchModel('gpt-4o');
  await copy.chat('q', { seed: 7 });
  expect(server.requests[0].body).toMatchObject({ model: 'gpt-4o', seed: 7 });
});
