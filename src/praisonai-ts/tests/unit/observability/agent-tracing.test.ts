/** What tracing records of real runs: agents, model calls, tools, handoffs, teams and workflows. */

import * as http from 'node:http';
import type { AddressInfo } from 'node:net';
import { startModelServer, type ModelServer, type RecordedRequest, type ScriptedReply } from '../../helpers/http-model-server';
import { sleep, until } from '../../helpers/wait';
import { ROOT_CONTEXT, trace as otel } from '@opentelemetry/api';

import { Agent, AgentTeam } from '../../../src/agent';
import { FunctionTool } from '../../../src/tools/decorator';
import { AgentFlow, Parallel } from '../../../src/workflows';
import { disableTelemetry, enableTelemetry, initOpenTelemetry } from '../../../src/ai/telemetry';
import {
  ConsoleObservabilityAdapter, MemoryObservabilityAdapter, createObservabilityAdapter, clearAdapterCache,
  noopAdapter, resetObservabilityAdapter, setObservabilityAdapter, OBSERVABILITY_TOOLS,
} from '../../../src/observability';
import { LangfuseObservabilityAdapter } from '../../../src/observability/adapters/external/langfuse';
import { LangSmithObservabilityAdapter } from '../../../src/observability/adapters/external/langsmith';
import { Tracer } from '../../../src/observability/tracer';
import { redactText } from '../../../src/observability/redact';
import type { SpanData, TraceData } from '../../../src/observability';

const SECRET = 'my-secret-question';
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[47][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/;

/** One tool call, then an answer; tells runs apart by what was asked. */
const oneTool = (request: RecordedRequest): ScriptedReply =>
  request.toolMessages.length > 0
    ? { text: `answer to ${lastUser(request)}`, usage: { prompt: 30, completion: 4 } }
    : { tools: [{ name: 'lookup', args: { q: lastUser(request) } }], usage: { prompt: 10, completion: 2 } };
const lastUser = (request: RecordedRequest) => String(request.messages.filter((m) => m.role === 'user').pop()?.content);

let server: ModelServer;
beforeAll(async () => { server = await startModelServer(); });
afterAll(() => server.close());
beforeEach(() => server.setScript(oneTool));
afterEach(() => {
  resetObservabilityAdapter();
  disableTelemetry();
  clearAdapterCache();
});

const lookup = (run: (args: any) => unknown = ({ q }) => `found ${q}`) => new FunctionTool({
  name: 'lookup',
  description: 'Looks something up',
  parameters: { type: 'object', properties: { q: { type: 'string' } }, required: ['q'] },
  execute: async (args: any) => run(args),
} as any);
const agent = (name = 'Support', extra: object = {}) =>
  new Agent({ name, instructions: 'Help.', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, verbose: false, stream: false, tools: [lookup()], ...extra } as any);
const plain = (name: string, extra: object = {}) => agent(name, { tools: undefined, ...extra });

const memory = (options?: { recordInputs?: boolean; recordOutputs?: boolean }) => {
  const adapter = new MemoryObservabilityAdapter();
  setObservabilityAdapter(adapter, options);
  return adapter;
};
/** The spans of a trace as an indented outline, in the order they started. */
const outline = (trace: TraceData): string[] => {
  const byId = new Map(trace.spans.map((s) => [s.id, s]));
  const depth = (s: SpanData): number => (s.parentId ? 1 + depth(byId.get(s.parentId)!) : 0);
  return trace.spans.map((s) => `${'  '.repeat(depth(s))}${s.kind}:${s.name}`);
};
const EXPECTED = ['agent:Support', '  llm:llm-call', '  tool:lookup', '  llm:llm-call'];

describe('tracing an agent run', () => {
  it('records the agent, its model calls with token usage, and its tool call', async () => {
    const obs = memory();
    await agent().chat(SECRET);

    const traces = obs.getAllTraces();
    expect(traces).toHaveLength(1);
    expect(traces[0]).toMatchObject({
      name: 'agent-run-Support', status: 'completed', metadata: { agentName: 'Support' },
      attribution: { agentId: 'Support', runId: expect.any(String), sessionId: expect.any(String) },
    });
    expect(outline(traces[0])).toEqual(EXPECTED);
    const models = traces[0].spans.filter((s) => s.kind === 'llm');
    expect(models.map((s) => s.providerMetadata)).toMatchObject([
      { model: 'gpt-4o-mini', promptTokens: 10, completionTokens: 2, totalTokens: 12, finishReason: 'tool_calls' },
      { model: 'gpt-4o-mini', promptTokens: 30, completionTokens: 4, totalTokens: 34, finishReason: 'stop' },
    ]);
    for (const span of traces[0].spans) {
      expect(span).toMatchObject({ status: 'completed', endTime: expect.any(Number), attributes: { agentName: 'Support' } });
    }
  });

  it('records a streamed run the same way, with usage', async () => {
    const obs = memory();
    let text = '';
    for await (const token of agent('Support', { stream: true }).stream(SECRET)) text += token;
    expect(text).toBe(`answer to ${SECRET}`);
    const [trace] = obs.getAllTraces();
    expect(outline(trace)).toEqual(EXPECTED);
    expect(trace.spans.filter((s) => s.kind === 'llm').map((s) => s.providerMetadata?.totalTokens)).toEqual([12, 34]);
    expect(trace.spans.every((s) => s.status === 'completed')).toBe(true);
  });

  it('works for a provider that does not speak the OpenAI protocol', async () => {
    const before = process.env.PRAISONAI_BACKEND;
    process.env.PRAISONAI_BACKEND = 'native';
    try {
      const obs = memory();
      server.setScript([
        { tools: [{ name: 'lookup', args: { q: 'x' } }], usage: { prompt: 10, completion: 2 } },
        { text: 'done', usage: { prompt: 30, completion: 4 } },
      ]);
      await agent('Support', { llm: 'anthropic/claude-sonnet-5-6', baseURL: server.url }).chat('hi');
      const [trace] = obs.getAllTraces();
      expect(outline(trace)).toEqual(EXPECTED);
      expect(trace.spans.filter((s) => s.kind === 'llm').map((s) => s.providerMetadata)).toMatchObject([
        { provider: 'anthropic', model: 'claude-sonnet-5-6', totalTokens: 12 }, { totalTokens: 34 },
      ]);
    } finally {
      if (before === undefined) delete process.env.PRAISONAI_BACKEND;
      else process.env.PRAISONAI_BACKEND = before;
    }
  });

  it('keeps runs that overlap apart', async () => {
    const obs = memory();
    const shared = agent('Support', { tools: [lookup(({ q }) => new Promise((r) => setTimeout(r, q === 'slow' ? 30 : 5, 'ok')))] });
    await Promise.all(['slow', 'b', 'c', 'd'].map((q) => shared.chat(q)));
    expect(obs.getAllTraces().map(outline)).toEqual([EXPECTED, EXPECTED, EXPECTED, EXPECTED]);
  });

  it('keeps tools that run together side by side on a runtime without AsyncLocalStorage', async () => {
    const { getBuiltinModule } = process as any;
    (process as any).getBuiltinModule = undefined;
    const tracer = new Tracer();
    (process as any).getBuiltinModule = getBuiltinModule;
    const obs = new MemoryObservabilityAdapter();
    tracer.setSinks([{ target: obs, options: {} }]);
    const span = (kind: any, name: string, ms: number) => tracer.span(kind, name, {}, () => new Promise((r) => setTimeout(r, ms)));
    await tracer.span('agent', 'a', {}, async () => {
      await Promise.all([span('tool', 'slow', 20), span('tool', 'quick', 5), span('tool', 'other', 10)]);
      await span('llm', 'llm-call', 1);
    });
    await span('agent', 'b', 1);
    expect(obs.getAllTraces().map(outline)).toEqual([['agent:a', '  tool:slow', '  tool:quick', '  tool:other', '  llm:llm-call'], ['agent:b']]);
  });

  it('marks what failed, and a cancelled run as cancelled', async () => {
    const obs = memory();
    await agent('Support', { tools: [lookup(() => { throw new Error('no user bob@example.com'); })] }).chat('x');
    expect(obs.getAllTraces()[0].spans.map((s) => s.status)).toEqual(['completed', 'completed', 'failed', 'completed']);

    obs.clear();
    server.setScript([{ status: 401, error: { message: 'bad key' } }]);
    await expect(agent().chat('x')).rejects.toThrow();
    expect(obs.getAllTraces()[0]).toMatchObject({
      status: 'failed', spans: [{ status: 'failed' }, { status: 'failed', error: { message: 'AuthenticationError (401)' } }],
    });

    obs.clear();
    server.setScript([{ hang: true }]);
    const stop = new AbortController();
    const asked = server.waitForRequests(server.requests.length + 1);
    const run = agent().chat('x', undefined, stop.signal);
    await asked;
    stop.abort();
    await expect(run).rejects.toThrow();
    expect(obs.getAllTraces()[0]).toMatchObject({ status: 'cancelled', spans: [{ status: 'cancelled' }, { status: 'cancelled' }] });
  });

  it('marks a run as cancelled whatever the reason given to abort()', async () => {
    const obs = memory();
    const statuses = () => obs.getAllTraces()[0].spans.map((s) => [s.kind, s.status]);
    let leave: () => void;
    const obeys = new FunctionTool({
      name: 'lookup', description: 'Looks', parameters: { type: 'object', properties: {} },
      execute: (_: unknown, { signal }: any) => new Promise((_ok, no) => {
        signal.addEventListener('abort', () => no(signal.reason));
        setTimeout(leave, 5);
      }),
    } as any);
    for (const reason of [undefined, new Error('the user left'), 'bye']) {
      obs.clear();
      const stop = new AbortController();
      leave = () => stop.abort(reason);
      await expect(agent('Support', { tools: [obeys] }).chat('x', undefined, stop.signal)).rejects.toBeDefined();
      expect(statuses()).toEqual([['agent', 'cancelled'], ['llm', 'completed'], ['tool', 'cancelled']]);
    }
  });

  it('marks a streamed answer that was not read to its end', async () => {
    const obs = memory();
    const statuses = () => obs.getAllTraces()[0].spans.map((s) => [s.kind, s.status]);
    server.setScript(() => ({ text: 'a b c d e f g h', gapMs: 10 }));
    for await (const _ of plain('Support', { stream: true }).stream('x')) break;
    await until(() => statuses().every(([, status]) => status !== 'running'));
    await sleep(10);
    expect(statuses()).toEqual([['agent', 'cancelled'], ['llm', 'cancelled']]);

    obs.clear();
    const stop = new AbortController();
    await expect((async () => {
      for await (const _ of plain('Support', { stream: true }).stream('x', { signal: stop.signal })) stop.abort(new Error('the user left'));
    })()).rejects.toThrow();
    expect(statuses()).toEqual([['agent', 'cancelled'], ['llm', 'cancelled']]);

    obs.clear();
    server.setScript(() => ({ text: 'a b c d', cutAfter: 2, cutWith: 'end' }));
    await expect((async () => { for await (const _ of plain('Support', { stream: true }).stream('x')); })()).rejects.toThrow('before the answer was complete');
    expect(statuses()).toEqual([['agent', 'failed'], ['llm', 'failed']]);
  });

  it('names the model of a request that failed', async () => {
    const obs = memory();
    server.setScript(() => ({ status: 400, error: { message: 'no' } }));
    await expect(plain('Support').chat('x')).rejects.toThrow();
    await expect((async () => { for await (const _ of plain('Support', { stream: true }).stream('x')); })()).rejects.toThrow();
    await expect(plain('Support', { llm: 'anthropic/claude-sonnet-5-6' }).chat('x')).rejects.toThrow();
    expect(obs.getAllTraces().map(({ spans }) => spans[1].providerMetadata?.model)).toEqual(['gpt-4o-mini', 'gpt-4o-mini', 'claude-sonnet-5-6']);
  });

  it('shows a tool call that was refused before the tool ran', async () => {
    const obs = memory();
    await agent('Support', { hooks: { pre_tool_call: () => null } }).chat('x');
    const [trace] = obs.getAllTraces();
    expect(outline(trace)).toEqual(EXPECTED);
    expect(trace.spans[2].status).toBe('failed');
  });

  it('never lets a broken adapter disturb a run', async () => {
    const fail = () => { throw new Error('broken'); };
    setObservabilityAdapter({ ...noopAdapter, name: 'custom', startTrace: fail } as any);
    await expect(agent().chat('x')).resolves.toBe('answer to x');
    const span = { spanId: 's', traceId: 't', setAttributes: async () => fail(), end: fail } as any;
    setObservabilityAdapter({ ...noopAdapter, name: 'custom', startTrace: () => ({ traceId: 't', startSpan: () => span, end: fail }) } as any);
    await expect(agent().chat('x')).resolves.toBe('answer to x');
  });
});

describe('what a trace may contain', () => {
  it('has no prompt, answer, tool data or error text unless asked for', async () => {
    const obs = memory();
    await agent('Support', { tools: [lookup(() => { throw new Error(`failed for ${SECRET}`); })] }).chat(SECRET);
    await new AgentTeam({ agents: [agent()], tasks: [SECRET], verbose: false }).start(SECRET);
    await new AgentFlow('Flow').agent(agent(), SECRET).run(SECRET);
    expect(obs.getAllTraces()).toHaveLength(3);
    expect(JSON.stringify(obs.getAllTraces())).not.toContain('secret');
  });

  it('records them when asked, without credentials', async () => {
    const obs = memory({ recordInputs: true, recordOutputs: true });
    server.setScript([
      { tools: [{ name: 'lookup', args: { q: 'x', api_key: 'abc123' } }] },
      { text: 'use password=hunter2 now' },
    ]);
    await agent('Support', { tools: [lookup(() => 'https://bob:pw1@host/x')] }).chat(SECRET);
    const [run, , tool, last] = obs.getAllTraces()[0].spans;
    expect(run.attributes).toMatchObject({ input: SECRET, output: 'use password=[REDACTED] now' });
    expect(tool.attributes).toMatchObject({ input: { q: 'x', api_key: '[REDACTED]' }, output: 'https://[REDACTED]@host/x' });
    expect(last.attributes.output).toMatchObject({ content: 'use password=[REDACTED] now' });
    expect(JSON.stringify(last.attributes.input)).toContain(SECRET);
  });

  it('keeps a value that links to itself small', async () => {
    const nodes: any[] = Array.from({ length: 40 }, (_, i) => ({ i, big: BigInt(i) }));
    for (const node of nodes) node.links = nodes.filter((other) => other.i % 5 !== node.i % 5);
    const obs = memory({ recordOutputs: true });
    await agent('Support', { tools: [lookup(() => nodes[0])] }).chat('x');
    const { output } = obs.getAllTraces()[0].spans[2].attributes as any;
    expect(output.links[0].links[0]).toBe('[circular]');
    expect(JSON.stringify(output).length).toBeLessThan(2_000_000);
  });

  it('takes out keys that stand on their own', () => {
    const keys = ['sk-proj-abcdefghijkl', 'gsk_abcdefghijklmnop', 'AIzaSyabcdefghijklmnop', 'ghp_abcdefghijklmnop', 'xoxb-123456789012-ab', 'AKIAIOSFODNN7EXAMPLE'];
    for (const key of keys) expect(redactText(`refused: ${key}.`)).toBe('refused: [REDACTED].');
    expect(redactText('a task-list for gsk_ and AIza')).toBe('a task-list for gsk_ and AIza');
  });

  it.each([
    ['Headers.append: "Bearer first1\nsecond2" is an invalid header value.', 'Headers.append: "[REDACTED]" is an invalid header value.'],
    ['No access to https://host/v1?key=first1second2&alt=sse', 'No access to https://host/v1?key=[REDACTED]&alt=sse'],
    ['Incorrect API key provided: first1second2. See the docs', 'Incorrect API key provided: [REDACTED] See the docs'],
    ['refused Bearer first1second2', 'refused Bearer [REDACTED]'],
    ['Basic understanding of a bearer instrument, an API key. Next', 'Basic understanding of a bearer instrument, an API key. Next'],
  ])('takes out the key of a refused request: %j', (text, shown) => expect(redactText(text)).toBe(shown));

  it.each([
    ['password: hunter2 [REDACTED]', 'password: [REDACTED] [REDACTED]'],
    ['password: [REDACTED] and more', 'password: [REDACTED] and more'],
    ['Authorization: Bearer [REDACTED]', 'Authorization: Bearer [REDACTED]'],
    ['authorization=basic [REDACTED]', 'authorization=basic [REDACTED]'],
  ])('text with a marker in it: %j', (text, shown) => {
    expect(redactText(text)).toBe(shown);
    expect(redactText(shown)).toBe(shown);
  });

  it('records inputs alone when only they are asked for', async () => {
    const obs = memory({ recordInputs: true });
    await agent().chat('hello');
    const [run] = obs.getAllTraces()[0].spans;
    expect(run.attributes.input).toBe('hello');
    expect(run.attributes).not.toHaveProperty('output');
  });
});

describe('when tracing is off', () => {
  it('records nothing by default, with the no-op adapter, or after a reset', async () => {
    const obs = memory();
    resetObservabilityAdapter();
    await agent().chat('x');
    setObservabilityAdapter(noopAdapter);
    await agent('Support', { stream: true }).start('x', undefined, () => {});
    expect(obs.getAllTraces()).toEqual([]);
  });
});

describe('agents that work together', () => {
  it('nests a handoff and the other agent under the tool call that made it', async () => {
    server.setScript([
      { tools: [{ name: 'transfer_to_billing', args: {} }] }, { text: 'refunded' }, { text: 'all done' },
    ]);
    const obs = memory();
    const billing = plain('billing');
    await plain('front', { handoffs: [billing] }).chat('refund me');
    expect(obs.getAllTraces().map(outline)).toEqual([[
      'agent:front', '  llm:llm-call', '  tool:transfer_to_billing',
      '    handoff:billing', '      agent:billing', '        llm:llm-call', '  llm:llm-call',
    ]]);
    expect(obs.getAllTraces()[0].spans[3].attributes).toMatchObject({ fromAgent: 'front', toAgent: 'billing' });
  });

  it('makes one trace of a team, with a span for each task', async () => {
    server.setScript(() => ({ text: 'ok', delayMs: 5 }));
    const obs = memory();
    const agents = [plain('a'), plain('b')];
    const run = (process: any) => new AgentTeam({ name: 'Crew', agents, tasks: ['one', 'two'], process, verbose: false }).start();
    await run('sequential');
    await run('parallel');
    const [sequential, parallel] = obs.getAllTraces();
    expect(sequential.name).toBe('workflow-run-Crew');
    expect(outline(sequential)).toEqual([
      'workflow:Crew', '  task:task_1', '    agent:a', '      llm:llm-call', '  task:task_2', '    agent:b', '      llm:llm-call',
    ]);
    expect(outline(parallel).sort()).toEqual(outline(sequential).sort());
    for (const span of parallel.spans.filter((s) => s.kind === 'agent')) {
      const task = parallel.spans.find((s) => s.id === span.parentId)!;
      expect(task.attributes.agentName).toBe(span.name);
    }
  });

  it('makes one trace of a workflow, with a span for each step and pattern', async () => {
    server.setScript(() => ({ text: 'ok', delayMs: 5 }));
    const obs = memory();
    const flow = new AgentFlow('Pipeline')
      .agent(plain('writer'), 'Write about it')
      .addStep(new Parallel([plain('x') as any, plain('y') as any]))
      .step('finish', async () => { throw new Error('nope'); });
    await flow.run('go');
    const [trace] = obs.getAllTraces();
    expect(obs.getAllTraces()).toHaveLength(1);
    expect(trace.name).toBe('workflow-run-Pipeline');
    expect(outline(trace).sort()).toEqual([
      'workflow:Pipeline',
      '  step:writer', '    agent:writer', '      llm:llm-call',
      '  step:parallel', '    step:x', '      agent:x', '        llm:llm-call', '    step:y', '      agent:y', '        llm:llm-call',
      '  step:finish',
    ].sort());
    expect(trace.spans.find((s) => s.name === 'finish')!.status).toBe('failed');
    expect(trace.status).toBe('failed');
  });
});

describe('every adapter', () => {
  let warn: jest.SpyInstance;
  let log: jest.SpyInstance;
  beforeEach(() => {
    warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
    log = jest.spyOn(console, 'log').mockImplementation(() => {});
  });
  afterEach(() => { warn.mockRestore(); log.mockRestore(); });

  const undelivered = Object.values(OBSERVABILITY_TOOLS).filter((t) => t.package && !t.delivers).map((t) => t.name);
  it.each(undelivered)('%s keeps the run in memory', async (name) => {
    const obs: any = await createObservabilityAdapter(name);
    setObservabilityAdapter(obs);
    await agent().chat('x');
    expect(obs.getAllTraces().map(outline)).toEqual([EXPECTED]);
  });

  it('console prints each span by name', async () => {
    setObservabilityAdapter(new ConsoleObservabilityAdapter());
    await agent().chat('x');
    const lines = log.mock.calls.map((c) => String(c[0]).replace(/\d+ms/, 'Nms')).filter((l) => /TRACE|SPAN/.test(l));
    expect(lines).toEqual([
      '[TRACE START] agent-run-Support',
      '  [SPAN START] Support (agent)',
      '  [SPAN START] llm-call (llm)', '  [SPAN END] llm-call - completed (Nms)',
      '  [SPAN START] lookup (tool)', '  [SPAN END] lookup - completed (Nms)',
      '  [SPAN START] llm-call (llm)', '  [SPAN END] llm-call - completed (Nms)',
      '  [SPAN END] Support - completed (Nms)',
      '[TRACE END] agent-run-Support - completed',
    ]);
  });

  it('LangSmith receives one run per span, with UUID ids, token usage and no content', async () => {
    const received: { method: string; url: string; body: any }[] = [];
    const vendor = http.createServer((req, res) => {
      let raw = '';
      req.on('data', (d) => (raw += d)).on('end', () => {
        received.push({ method: req.method!, url: req.url!, body: JSON.parse(raw) });
        res.end('{}');
      });
    });
    await new Promise<void>((resolve) => vendor.listen(0, '127.0.0.1', resolve));
    try {
      const obs = new LangSmithObservabilityAdapter({ name: 'langsmith', apiKey: 'k', baseUrl: `http://127.0.0.1:${(vendor.address() as AddressInfo).port}` });
      await obs.initialize();
      setObservabilityAdapter(obs);
      await agent().chat(SECRET);
      await obs.flush();

      const runs = received.flatMap(({ body }) => body.post);
      const ends = new Map([...runs, ...received.flatMap(({ body }) => body.patch)].map((run) => [run.id, run]));
      expect(runs.map((r) => [r.name, r.run_type])).toEqual([
        ['agent-run-Support', 'chain'], ['Support', 'chain'], ['llm-call', 'llm'], ['lookup', 'tool'], ['llm-call', 'llm'],
      ]);
      expect(new Set(received.map((r) => `${r.method} ${r.url}`))).toEqual(new Set(['POST /runs/batch']));
      for (const run of runs) {
        expect(run.id).toMatch(UUID);
        expect(run.trace_id).toBe(runs[0].id);
        // <start time, six decimals>Z<id>, one part per level: https://docs.langchain.com/langsmith/run-data-format
        const parts = run.dotted_order.split('.');
        for (const part of parts) expect(part).toMatch(/^\d{8}T\d{12}Z[0-9a-f-]{36}$/);
        expect(parts.map((p: string) => p.split('Z')[1]).slice(-2)).toEqual([run.parent_run_id, run.id].filter(Boolean));
        expect(ends.get(run.id)).toMatchObject({ id: run.id, trace_id: runs[0].id, end_time: expect.any(String) });
      }
      expect(ends.get(runs[2].id)).toMatchObject({
        extra: { metadata: { agentName: 'Support', ls_model_name: 'gpt-4o-mini', ls_provider: expect.any(String) } },
        outputs: { usage_metadata: { input_tokens: 10, output_tokens: 2, total_tokens: 12 } },
      });
      expect(JSON.stringify(received)).not.toContain('secret');
    } finally {
      vendor.closeAllConnections();
      await new Promise((resolve) => vendor.close(resolve));
    }
  });

  it('Langfuse receives nested observations, and keeps nothing once a trace is over', async () => {
    const seen: any[] = [];
    const node = (parent: any, type: string) => (opts: any) => {
      const self: any = { type, parent, ...opts, metadata: { ...opts.metadata } };
      seen.push(self);
      const update = (more: any = {}) => { const { metadata, ...rest } = more; Object.assign(self.metadata, metadata); Object.assign(self, Object.fromEntries(Object.entries(rest).filter(([, v]) => v !== undefined))); };
      return Object.assign(self, { update, end: (more: any) => { update(more); self.ended = true; }, span: node(self, 'span'), generation: node(self, 'generation'), event: node(self, 'event') });
    };
    const obs: any = new LangfuseObservabilityAdapter();
    obs.client = { trace: node(null, 'trace'), flushAsync: async () => {}, shutdownAsync: async () => {} };
    setObservabilityAdapter(obs, { recordOutputs: true });
    await agent().chat('x');
    expect(seen.map((s) => [s.type, s.name, s.parent?.name])).toEqual([
      ['trace', 'agent-run-Support', undefined], ['span', 'Support', 'agent-run-Support'],
      ['generation', 'llm-call', 'Support'], ['span', 'lookup', 'Support'], ['generation', 'llm-call', 'Support'],
    ]);
    expect(seen[0]).toMatchObject({ sessionId: expect.any(String), tags: ['agent:Support'] });
    expect(seen[1]).toMatchObject({ ended: true, output: 'answer to x', metadata: { agentName: 'Support' } });
    expect(seen[2]).toMatchObject({ model: 'gpt-4o-mini', usage: { promptTokens: 10, completionTokens: 2, totalTokens: 12 } });
    expect(seen[1]).not.toHaveProperty('input');
    expect([obs.traces.size, obs.spans.size]).toEqual([0, 0]);
  });

  it('Langfuse is only flushed once the batches it sends by itself have arrived', async () => {
    const obs: any = new LangfuseObservabilityAdapter();
    let arrived = false;
    const batch = new Promise<void>((resolve) => setTimeout(() => { arrived = true; resolve(); }, 20));
    obs.client = { flushAsync: async () => {}, pendingIngestionPromises: { batch } };
    await obs.flush();
    expect(arrived).toBe(true);
  });

  it('OpenTelemetry receives spans with parents once telemetry is on, content only on request', async () => {
    const spans: any[] = [];
    const tracer: any = {
      startSpan(name: string, options: any, context = ROOT_CONTEXT) {
        const span: any = {
          name, kind: options.kind, attributes: { ...options.attributes }, parent: otel.getSpan(context),
          setAttributes(more: object) { Object.assign(this.attributes, more); return this; },
          setAttribute(key: string, value: unknown) { this.attributes[key] = value; return this; },
          setStatus(status: any) { this.status = status; return this; },
          recordException(error: Error) { this.exception = error.message; },
          addEvent() { return this; },
          end() { this.ended = true; },
          isRecording: () => true,
          spanContext: () => ({ traceId: 't', spanId: name, traceFlags: 1 }),
        };
        spans.push(span);
        return span;
      },
    };
    await initOpenTelemetry({ tracer });
    await agent().chat(SECRET);
    expect(spans).toEqual([]);

    enableTelemetry();
    await agent().chat(SECRET);
    expect(spans.map((s) => [s.name, s.parent?.name, s.ended])).toEqual([
      ['Support', undefined, true], ['llm-call', 'Support', true], ['lookup', 'Support', true], ['llm-call', 'Support', true],
    ]);
    expect(spans[1].attributes).toMatchObject({
      'gen_ai.operation.name': 'chat', 'gen_ai.request.model': 'gpt-4o-mini',
      'gen_ai.usage.input_tokens': 10, 'gen_ai.usage.output_tokens': 2, 'gen_ai.agent.name': 'Support',
    });
    expect(JSON.stringify(spans.map((s) => s.attributes))).not.toContain('secret');

    spans.length = 0;
    enableTelemetry({ recordInputs: true });
    await agent().chat(SECRET);
    expect(spans[0].attributes['praisonai.input']).toBe(SECRET);
    disableTelemetry();
    spans.length = 0;
    await agent().chat('x');
    expect(spans).toEqual([]);
  });
});

describe('the memory adapter', () => {
  it('drops the spans of the traces it drops', () => {
    const obs = new MemoryObservabilityAdapter({ maxTraces: 2 });
    for (let i = 0; i < 5; i++) obs.startTrace(`t${i}`).startSpan('s', 'custom').end();
    expect(obs.getStats()).toEqual({ traces: 2, spans: 2 });
  });
});
