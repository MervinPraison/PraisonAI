/** Trace vendors that take OpenTelemetry's protocol: what a real run sends to a local server that stands in for them. */

import * as http from 'node:http';
import type { AddressInfo } from 'node:net';
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { alarm, until } from '../../helpers/wait';

import { Agent } from '../../../src/agent';
import { FunctionTool } from '../../../src/tools/decorator';
import { disableTelemetry, enableTelemetry, getTracer, initOpenTelemetry } from '../../../src/ai/telemetry';
import {
  OBSERVABILITY_TOOLS, clearAdapterCache, createObservabilityAdapter, hasObservabilityToolEnvVar, resetObservabilityAdapter, setObservabilityAdapter,
} from '../../../src/observability';
import type { ObservabilityToolName } from '../../../src/observability';
import { encodeProtobuf, keyValues, rejectedSpans, traceRequest } from '../../../src/observability/otlp/encode';
import { OtlpExporter } from '../../../src/observability/otlp/exporter';

const VENDORS: Record<string, { env: Record<string, string>; path: string; headers: Record<string, string>; resource?: Record<string, string> }> = {
  langfuse: {
    env: { LANGFUSE_PUBLIC_KEY: 'pk-1', LANGFUSE_SECRET_KEY: 'k1' }, path: '/api/public/otel/v1/traces',
    headers: { authorization: `Basic ${Buffer.from('pk-1:k1').toString('base64')}`, 'x-langfuse-ingestion-version': '4' },
  },
  langwatch: { env: { LANGWATCH_API_KEY: 'k1' }, path: '/api/otel/v1/traces', headers: { authorization: 'Bearer k1' } },
  arize: {
    env: { ARIZE_API_KEY: 'k1', ARIZE_SPACE_ID: 'space' }, path: '/v1/traces', headers: { authorization: 'k1', 'arize-space-id': 'space' },
    resource: { 'openinference.project.name': 'praisonai' },
  },
  axiom: { env: { AXIOM_TOKEN: 'k1', AXIOM_DATASET: 'ds' }, path: '/v1/traces', headers: { authorization: 'Bearer k1', 'x-axiom-dataset': 'ds' } },
  braintrust: { env: { BRAINTRUST_API_KEY: 'k1' }, path: '/otel/v1/traces', headers: { authorization: 'Bearer k1', 'x-bt-parent': 'project_name:praisonai' } },
  helicone: { env: { HELICONE_API_KEY: 'k1' }, path: '/v1/trace/log', headers: { authorization: 'Bearer k1', 'content-type': 'application/json' } },
  laminar: { env: { LMNR_PROJECT_API_KEY: 'k1' }, path: '/v1/traces', headers: { authorization: 'Bearer k1' } },
  maxim: { env: { MAXIM_API_KEY: 'k1', MAXIM_LOG_REPO_ID: 'repo' }, path: '/v1/otel', headers: { 'x-maxim-api-key': 'k1', 'x-maxim-repo-id': 'repo' } },
  scorecard: {
    env: { SCORECARD_API_KEY: 'k1', SCORECARD_PROJECT_ID: '7' }, path: '/otel/v1/traces',
    headers: { authorization: 'Bearer k1', 'content-type': 'application/json' }, resource: { 'scorecard.project_id': '7' },
  },
  signoz: { env: { SIGNOZ_INGESTION_KEY: 'k1' }, path: '/v1/traces', headers: { 'signoz-ingestion-key': 'k1' } },
  traceloop: { env: { TRACELOOP_API_KEY: 'k1' }, path: '/v1/traces', headers: { authorization: 'Bearer k1' } },
  weave: {
    env: { WANDB_API_KEY: 'k1', WANDB_ENTITY: 'team', WANDB_PROJECT: 'proj' }, path: '/otel/v1/traces', headers: { 'wandb-api-key': 'k1' },
    resource: { 'wandb.entity': 'team', 'wandb.project': 'proj' },
  },
};
const SECRET = 'my-secret-question';

// ---- a protobuf reader of its own, by the field numbers of opentelemetry-proto ----

type Fields = Record<number, any[]>;
function fields(bytes: Buffer): Fields {
  const found: Fields = {};
  let at = 0;
  const varint = () => { let value = 0n; for (let shift = 0n; ; shift += 7n) { const byte = bytes[at++]; value |= BigInt(byte & 127) << shift; if (byte < 128) return value; } };
  while (at < bytes.length) {
    const tag = Number(varint());
    let value: unknown;
    if (tag % 8 === 0) value = varint();
    else if (tag % 8 === 1) { value = bytes.subarray(at, at + 8); at += 8; } else { const size = Number(varint()); value = bytes.subarray(at, at + size); at += size; }
    (found[tag >> 3] ??= []).push(value);
  }
  return found;
}
const attributesOf = (list: Buffer[] = []) => Object.fromEntries(list.map((raw) => {
  const { 1: [key], 2: [value] } = fields(raw);
  const any = fields(value);
  return [String(key), any[1] ? String(any[1][0]) : any[3] ? Number(any[3][0]) : any[2] ? any[2][0] === 1n : undefined];
}));
interface Received { url: string; headers: http.IncomingHttpHeaders; resource: Record<string, any>; spans: Array<{ id: string; parent: string; trace: string; name: string; kind: number; status: number; attributes: Record<string, any> }>; raw: string }
function read(request: http.IncomingMessage, raw: Buffer): Received {
  const about = { url: request.url!, headers: request.headers, raw: raw.toString() };
  if (request.headers['content-type'] === 'application/json') {
    const flat = (list: any[]) => Object.fromEntries(list.map(({ key, value }) => [key, value.stringValue ?? value.boolValue ?? Number(value.intValue)]));
    const [{ resource, scopeSpans }] = JSON.parse(about.raw).resourceSpans;
    return {
      ...about, resource: flat(resource.attributes),
      spans: scopeSpans[0].spans.map((s: any) => ({ id: s.spanId, parent: s.parentSpanId ?? '', trace: s.traceId, name: s.name, kind: s.kind, status: s.status.code, attributes: flat(s.attributes) })),
    };
  }
  const resourceSpans = fields(fields(raw)[1][0]);
  return {
    ...about, resource: attributesOf(fields(resourceSpans[1][0])[1]),
    spans: fields(resourceSpans[2][0])[2].map((bytes) => {
      const s = fields(bytes);
      return {
        id: s[2][0].toString('hex'), parent: s[4]?.[0].toString('hex') ?? '', trace: s[1][0].toString('hex'), name: String(s[5][0]),
        kind: Number(s[6][0]), status: Number(fields(s[15][0])[3]?.[0] ?? 0), attributes: attributesOf(s[9]),
      };
    }),
  };
}

let model: ModelServer;
let vendor: http.Server;
let address: string;
let received: Received[];
let answer: (index: number) => { status: number; headers?: Record<string, string>; body?: Buffer | string };
let warnings: string[];
const env = { ...process.env };

beforeAll(async () => {
  model = await startModelServer();
  vendor = http.createServer((request, response) => {
    const chunks: Buffer[] = [];
    request.on('data', (chunk) => chunks.push(chunk)).on('end', () => {
      received.push(read(request, Buffer.concat(chunks)));
      const { status, headers, body } = answer(received.length - 1);
      response.writeHead(status, headers).end(body);
    });
  });
  await new Promise<void>((resolve) => vendor.listen(0, '127.0.0.1', resolve));
  address = `http://127.0.0.1:${(vendor.address() as AddressInfo).port}`;
});
afterAll(async () => { await model.close(); vendor.close(); });
beforeEach(() => {
  received = [];
  warnings = [];
  answer = () => ({ status: 200 });
  model.setScript((request) => (request.toolMessages.length > 0
    ? { text: 'the answer', usage: { prompt: 30, completion: 4 } }
    : { tools: [{ name: 'lookup', args: { q: 'x' } }], usage: { prompt: 10, completion: 2 } }));
  jest.spyOn(console, 'warn').mockImplementation((...args) => { warnings.push(args.join(' ')); });
  for (const { env: names } of Object.values(VENDORS)) for (const name of Object.keys(names)) delete process.env[name];
});
afterEach(() => {
  resetObservabilityAdapter();
  disableTelemetry();
  clearAdapterCache();
  process.env = { ...env };
  jest.restoreAllMocks();
});

const agent = () => new Agent({
  name: 'Support', instructions: 'Help.', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: model.url, verbose: false, stream: false,
  tools: [new FunctionTool({ name: 'lookup', description: 'Looks up', parameters: { type: 'object', properties: { q: { type: 'string' } } }, execute: async () => 'found' } as any)],
} as any);
const outline = (spans: Received['spans']) => spans.map((s) => `${spans.find((p) => p.id === s.parent)?.name ?? '-'} > ${s.name}`).sort();
const RUN = ['- > Support', 'Support > llm-call', 'Support > llm-call', 'Support > lookup'];
const connect = async (name: string, config: object = {}) => {
  Object.assign(process.env, VENDORS[name].env);
  return createObservabilityAdapter(name as ObservabilityToolName, { name, baseUrl: address, ...config });
};

describe('vendors that take OpenTelemetry traces', () => {
  it('are all but Patronus, which has retired its platform', async () => {
    expect(Object.values(OBSERVABILITY_TOOLS).filter((tool) => tool.envKey && !tool.delivers).map((tool) => tool.name)).toEqual(['patronus']);
    process.env.PATRONUS_API_KEY = 'k';
    expect((await createObservabilityAdapter('patronus')).isEnabled).toBe(false);
    expect(warnings[0]).toMatch(/patronus.*retired its platform.*memory only/);
  });

  it.each(Object.keys(VENDORS))('%s gets an agent run as one trace, with its address and headers', async (name) => {
    const { path, headers, resource } = VENDORS[name];
    const obs = await connect(name);
    expect(obs.isEnabled).toBe(true);
    setObservabilityAdapter(obs);
    await agent().chat(SECRET);
    await obs.flush();

    expect(received).toHaveLength(1);
    const [{ url, headers: sent, resource: about, spans, raw }] = received;
    expect(url).toBe(path);
    expect(sent).toMatchObject({ 'content-type': 'application/x-protobuf', ...headers });
    expect(about).toEqual({ 'service.name': 'praisonai', ...resource });
    expect(outline(spans)).toEqual(RUN);
    expect(new Set(spans.map((s) => s.trace)).size).toBe(1);
    for (const span of spans) expect([span.id.length, span.trace.length]).toEqual([16, 32]);
    expect(spans.filter((s) => s.name === 'llm-call').map((s) => s.attributes['gen_ai.usage.input_tokens'])).toEqual([10, 30]);
    for (const secret of [SECRET, 'the answer', 'found']) expect(raw).not.toContain(secret);
    expect(warnings).toEqual([]);
    expect(JSON.stringify(obs)).not.toContain('k1');
  });

  it('say what is not set, and are not ready until it is', async () => {
    process.env.WANDB_API_KEY = 'k1';
    expect(hasObservabilityToolEnvVar('weave')).toBe(false);
    const before = await createObservabilityAdapter('weave');
    expect(before.isEnabled).toBe(false);
    expect(warnings[0]).toContain('set WANDB_ENTITY and WANDB_PROJECT');
    await before.flush();
    expect(warnings[1]).toContain('delivered nothing');

    Object.assign(process.env, VENDORS.weave.env);
    expect(hasObservabilityToolEnvVar('weave')).toBe(true);
    // The one that could not connect is not handed out again.
    expect((await createObservabilityAdapter('weave')).isEnabled).toBe(true);
  });

  it('get no key over plain http, except on this computer', async () => {
    expect((await connect('laminar', { baseUrl: 'http://traces.example.com' })).isEnabled).toBe(false);
    expect(warnings[0]).toContain('plaintext http');
  });

  it('SigNoz on your own server needs no key; SigNoz Cloud does', async () => {
    expect((await createObservabilityAdapter('signoz', { name: 'signoz', baseUrl: address })).isEnabled).toBe(true);
    expect((await createObservabilityAdapter('signoz', { name: 'signoz', baseUrl: 'https://ingest.eu.signoz.cloud:443' })).isEnabled).toBe(false);
    expect(warnings).toEqual([expect.stringContaining('set SIGNOZ_INGESTION_KEY')]);
  });

  it('send no key when a blank one is given for your own server, whatever the environment says', async () => {
    process.env.SIGNOZ_INGESTION_KEY = 'from-the-environment';
    try {
      const adapter = await createObservabilityAdapter('signoz', { name: 'signoz', baseUrl: address, apiKey: '' });
      const trace = adapter.startTrace!('job');
      trace.startSpan('job', 'agent').end();
      trace.end();
      await adapter.shutdown!();
      expect(received).toHaveLength(1); // [] equals [undefined] below
      expect(received.map(({ headers }) => headers['signoz-ingestion-key'])).toEqual([undefined]);
    } finally {
      delete process.env.SIGNOZ_INGESTION_KEY;
    }
  });

  it('get prompts and answers only on request, under the names they show, without credentials', async () => {
    const obs = await connect('arize');
    setObservabilityAdapter(obs, { recordInputs: true, recordOutputs: true });
    await agent().chat(`${SECRET} sk-abcdefghijklmnopqrstuv`);
    await obs.flush();
    const { spans, raw } = received[0];
    expect(raw).not.toContain('sk-abcdefghijklmnopqrstuv');
    const root = spans.find((s) => s.name === 'Support')!.attributes;
    expect(root).toMatchObject({ 'openinference.span.kind': 'AGENT', 'input.value': expect.stringContaining(SECRET), 'output.value': 'the answer' });
    const last = spans.filter((s) => s.name === 'llm-call').pop()!.attributes;
    expect(JSON.parse(last['gen_ai.output.messages'])).toEqual([{ role: 'assistant', parts: [{ type: 'text', content: 'the answer' }] }]);
    expect(JSON.parse(last['gen_ai.input.messages']).map((m: any) => [m.role, m.parts[0].type])).toEqual([
      ['system', 'text'], ['user', 'text'], ['assistant', 'tool_call'], ['tool', 'tool_call_response'],
    ]);
    expect(spans.find((s) => s.name === 'lookup')!.attributes).toMatchObject({ 'gen_ai.tool.call.arguments': '{"q":"x"}', 'gen_ai.tool.call.result': 'found' });
  });

  it('get spans made by hand, with parents, events, errors and the metadata of the trace', async () => {
    const obs = await connect('laminar');
    const trace = obs.startTrace('job', { version: 2 }, { userId: 'u1', sessionId: 's1' });
    const outer = trace.startSpan('outer', 'custom');
    const inner = trace.startSpan('inner', 'retrieval', outer.spanId);
    inner.addEvent('hit', { score: 0.5 });
    inner.recordError(new TypeError('boom'));
    inner.end('failed');
    outer.end('completed');
    trace.startSpan('second', 'custom').end();
    trace.end('completed');
    await obs.flush();
    const { spans, raw } = received[0];
    expect(outline(spans)).toEqual(['- > outer', '- > second', 'outer > inner']);
    expect(new Set(spans.map((s) => s.trace)).size).toBe(1);
    expect(spans.find((s) => s.name === 'inner')).toMatchObject({ status: 2, attributes: { 'error.type': 'TypeError' } });
    expect(raw).toContain('exception.message');
    expect(spans.find((s) => s.name === 'outer')!.attributes).toMatchObject({
      'praisonai.traceName': 'job', 'praisonai.version': 2, 'user.id': 'u1', 'gen_ai.conversation.id': 's1',
    });
  });
});

describe('Langfuse', () => {
  it('gets the kind of each observation, and what belongs to the trace on every one', async () => {
    const obs = await connect('langfuse');
    setObservabilityAdapter(obs, { recordInputs: true, recordOutputs: true });
    const support = agent();
    await support.chat('hello');
    await obs.flush();
    const { spans } = received[0];
    expect(outline(spans)).toEqual(RUN);
    expect(spans.map((s) => [s.name, s.attributes['langfuse.observation.type']]).sort()).toEqual([
      ['Support', 'agent'], ['llm-call', 'generation'], ['llm-call', 'generation'], ['lookup', 'tool'],
    ]);
    for (const { attributes } of spans) {
      expect(attributes).toMatchObject({
        'langfuse.trace.name': 'agent-run-Support', 'langfuse.session.id': support.getSessionId(), 'langfuse.trace.tags': '["agent:Support"]',
        'langfuse.trace.metadata.agentName': 'Support', 'langfuse.observation.metadata.agentName': 'Support',
      });
    }
    expect(spans.find((s) => s.name === 'Support')!.attributes['output.value']).toBe('the answer');
  });

  it('gets the metadata, user, events and errors of spans made by hand', async () => {
    const obs = await connect('langfuse');
    const trace = obs.startTrace('job', { version: 2, parts: ['a'] }, { userId: 'u1', sessionId: 's1' });
    const outer = trace.startSpan('outer', 'custom');
    const inner = trace.startSpan('inner', 'retrieval', outer.spanId);
    inner.addEvent('hit', { score: 0.5, id: 7 });
    inner.recordError!(new TypeError('boom'));
    inner.end();
    outer.end('cancelled');
    trace.end();
    await obs.flush();
    const { spans } = received[0];
    expect(outline(spans)).toEqual(['- > outer', 'inner > hit', 'outer > inner']);
    const of = (name: string) => spans.find((s) => s.name === name)!.attributes;
    for (const name of ['outer', 'inner', 'hit']) {
      expect(of(name)).toMatchObject({
        'langfuse.trace.name': 'job', 'langfuse.user.id': 'u1', 'langfuse.session.id': 's1',
        'langfuse.trace.metadata.version': 2, 'langfuse.trace.metadata.parts': '["a"]',
      });
      expect(of(name)).not.toHaveProperty('langfuse.trace.metadata.traceName');
    }
    expect(of('outer')).toMatchObject({ 'langfuse.observation.type': 'span', 'langfuse.observation.level': 'WARNING' });
    expect(of('inner')).toMatchObject({
      'langfuse.observation.type': 'retriever', 'langfuse.observation.level': 'ERROR', 'langfuse.observation.status_message': 'boom',
    });
    expect(of('hit')).toMatchObject({ 'langfuse.observation.type': 'event', 'langfuse.observation.metadata.id': 7 });
  });

  it('reads LANGFUSE_HOST before LANGFUSE_BASE_URL, and says what a server that is too old needs', async () => {
    process.env.LANGFUSE_HOST = `${address}/`;
    process.env.LANGFUSE_BASE_URL = 'https://unused.example.com';
    const obs = await connect('langfuse', { baseUrl: undefined });
    answer = () => ({ status: 404 });
    obs.startTrace('t').startSpan('s', 'custom').end();
    await obs.flush();
    expect(received[0].url).toBe('/api/public/otel/v1/traces');
    expect([obs.failedDeliveries, warnings]).toEqual([1, [expect.stringMatching(/1 span.*langfuse.*status 404; .*3\.22\.0/)]]);
    await obs.shutdown!();
    expect(obs.isEnabled).toBe(false);
  });

  it('is sent to over plain http in a network of your own, with a warning', async () => {
    expect((await connect('langfuse', { baseUrl: 'http://langfuse-web:3000' })).isEnabled).toBe(true);
    expect(warnings).toEqual([expect.stringContaining('"http://langfuse-web:3000" without encryption')]);
    expect((await connect('langfuse', { baseUrl: 'ftp://langfuse-web' })).isEnabled).toBe(false);
  });

  it('is the only one that gets these names', async () => {
    const obs = await connect('laminar');
    const span = obs.startTrace('t').startSpan('s', 'custom');
    span.addEvent('e');
    span.end();
    await obs.flush();
    expect(received[0].spans).toHaveLength(1);
    expect(received[0].raw).not.toContain('langfuse');
  });
});

describe('delivery', () => {
  const exporter = (options: object = {}) => new OtlpExporter({ name: 'vendor', url: `${address}/v1/traces`, ...options });

  it('says how many spans did not arrive, and why', async () => {
    const obs = await connect('laminar');
    answer = () => ({ status: 401 });
    setObservabilityAdapter(obs);
    await expect(agent().chat('x')).resolves.toBe('the answer');
    await obs.flush();
    expect(obs.failedDeliveries).toBe(4);
    expect(warnings).toEqual([expect.stringMatching(/4 span\(s\) were NOT delivered to laminar.*status 401/)]);
  });

  it('counts spans that a server refuses with status 200', async () => {
    answer = () => ({ status: 200, headers: { 'content-type': 'application/x-protobuf' }, body: Buffer.from('0a0e0803120a6e6f2070726f6a656374', 'hex') });
    const out = exporter();
    for (let i = 0; i < 4; i++) out.startSpan('s').end();
    await out.flush();
    expect(out.failedDeliveries).toBe(3);
    expect(rejectedSpans(Buffer.from('{"partialSuccess":{"rejectedSpans":"2"}}'), 'application/json')).toBe(2);
    expect(rejectedSpans(Buffer.alloc(0), 'application/x-protobuf')).toBe(0);
  });

  it('tries once more when the server is busy', async () => {
    answer = (index) => (index === 0 ? { status: 503, headers: { 'retry-after': '0' } } : { status: 200 });
    const out = exporter();
    out.startSpan('s').end();
    await out.flush();
    expect(received).toHaveLength(2);
    expect(out.failedDeliveries).toBe(0);
  });

  it('does not take the key to another address', async () => {
    answer = () => ({ status: 307, headers: { location: `${address}/elsewhere` } });
    const out = exporter({ headers: { 'x-key': 'k1' } });
    out.startSpan('s').end();
    await out.flush();
    expect(received.map((r) => r.url)).toEqual(['/v1/traces']);
    expect(out.failedDeliveries).toBe(1);
  });

  it('sends in batches, by itself, and keeps a bounded number', async () => {
    const time = alarm(4321);
    const out = exporter({ batchSize: 2, flushInterval: 4321 });
    for (let i = 0; i < 5; i++) out.startSpan(`s${i}`).end();
    await out.flush();
    expect(received.map((r) => r.spans.length)).toEqual([2, 2, 1]);
    out.startSpan('later').end();
    await time.ring();
    time.restore();
    await until(() => received.length > 3);
    expect(received).toHaveLength(4);

    const full = new OtlpExporter({ name: 'vendor', url: 'http://127.0.0.1:1/v1/traces', batchSize: 10_000 });
    for (let i = 0; i < 5_003; i++) full.startSpan('s').end();
    expect(full.failedDeliveries).toBe(3);
    await full.flush();
    expect(full.failedDeliveries).toBe(5_003);
  });
});

describe('initOpenTelemetry({ endpoint })', () => {
  it('sends agent runs there without an OpenTelemetry package', async () => {
    await initOpenTelemetry({ endpoint: address, serviceName: 'support-bot', headers: { 'x-key': 'k1' } });
    await agent().chat(SECRET);
    enableTelemetry();
    await agent().chat(SECRET);
    await (getTracer() as OtlpExporter).flush();
    expect(received).toHaveLength(1);
    expect(received[0]).toMatchObject({ url: '/v1/traces', resource: { 'service.name': 'support-bot' }, headers: { 'x-key': 'k1' } });
    expect(outline(received[0].spans)).toEqual(RUN);
    expect(received[0].raw).not.toContain(SECRET);
  });

  it('refuses an address that would show the traces to others', async () => {
    await expect(initOpenTelemetry({ endpoint: 'http://collector.example.com:4318' })).rejects.toThrow('plaintext http');
  });
});

it('writes the same bytes as the official protobuf definitions', () => {
  // Made with protobufjs from opentelemetry-proto v1.5.0.
  const official = '0add010a170a150a0c736572766963652e6e616d6512050a03626f7412c1010a0b0a0970726169736f6e616912b1010a100102030405060708090a0b0c0d0e0f1012081112131415161718220821222324252627282a074772c3bcc39f65300339804188e64054f4184100c6a6e64054f4184a080a016e120318ac024a120a036e6567120b18ffffffffffffffffff014a0e0a0166120921000000000000e03f4a070a0162120210015a2b09c08397e64054f4181209657863657074696f6e1a150a0e657863657074696f6e2e7479706512030a01457a081204626f6f6d1802';
  const none = { droppedAttributesCount: 0 };
  const request = traceRequest({ 'service.name': 'bot' }, { name: 'praisonai' }, [{
    traceId: '0102030405060708090a0b0c0d0e0f10', spanId: '1112131415161718', parentSpanId: '2122232425262728', name: 'Grüße', kind: 3,
    startTimeUnixNano: '1798154788950000000', endTimeUnixNano: '1798154788952000000', attributes: keyValues({ n: 300, neg: -1, f: 0.5, b: true, gone: undefined }),
    events: [{ timeUnixNano: '1798154788951000000', name: 'exception', attributes: keyValues({ 'exception.type': 'E' }), ...none }],
    droppedEventsCount: 0, links: [], droppedLinksCount: 0, status: { code: 2, message: 'boom' }, ...none,
  }]);
  expect(Buffer.from(encodeProtobuf(request)).toString('hex')).toBe(official);
});
