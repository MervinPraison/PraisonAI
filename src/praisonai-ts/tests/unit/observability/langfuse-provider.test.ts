/** Spans recorded by hand: what `createLangfuseObservability()` sends to a local server that stands in for Langfuse. */

import * as http from 'node:http';
import type { AddressInfo } from 'node:net';
import { createLangfuseObservability } from '../../../src/integrations/observability/langfuse';
import { LangfuseObservabilityAdapter } from '../../../src/observability/adapters/external/langfuse';
import { OtlpExporter } from '../../../src/observability/otlp/exporter';
import type { OtlpSpan } from '../../../src/observability/otlp/encode';

const TRACES = '/api/public/otel/v1/traces';
const SCORES = '/api/public/ingestion';

let server: http.Server;
let baseUrl: string;
let requests: Array<{ url: string; headers: http.IncomingHttpHeaders; body: string }>;
let answer: (url: string) => { status: number; body?: string };
let spans: OtlpSpan[];
let warnings: string[];

beforeAll(async () => {
  server = http.createServer((request, response) => {
    let body = '';
    request.on('data', (chunk) => { body += chunk; }).on('end', () => {
      requests.push({ url: request.url!, headers: request.headers, body });
      const { status, body: text = '{}' } = answer(request.url!);
      response.writeHead(status, { 'content-type': 'application/json' }).end(text);
    });
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  baseUrl = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
});
afterAll(() => { server.close(); });
beforeEach(() => {
  requests = [];
  spans = [];
  warnings = [];
  answer = () => ({ status: 200 });
  jest.spyOn(console, 'warn').mockImplementation((...args) => { warnings.push(args.join(' ')); });
  const add = OtlpExporter.prototype.add;
  jest.spyOn(OtlpExporter.prototype, 'add').mockImplementation(function (this: OtlpExporter, span) { spans.push(span); return add.call(this, span); });
});
afterEach(() => jest.restoreAllMocks());

const connect = (config: object = {}) => createLangfuseObservability({ publicKey: 'pk', secretKey: 'my-secret', baseUrl, ...config });
const attributesOf = (span: OtlpSpan) => Object.fromEntries(span.attributes.map(({ key, value }) => [key, Object.values(value)[0]]));
const named = (name: string) => spans.find((span) => span.name === name)!;

it('sends each span once, when it has ended, to the address for OpenTelemetry', async () => {
  const langfuse = connect();
  const root = langfuse.startSpan('job', { version: 2 });
  const child = langfuse.startSpan('step', { a: { b: 1 } }, { traceId: root.traceId, spanId: root.id });
  await langfuse.flush();
  expect(requests).toEqual([]);

  langfuse.endSpan(child, 'error', new Error('boom'));
  langfuse.endSpan(root);
  langfuse.endSpan(root, 'error');
  await langfuse.shutdown();

  expect(requests.map(({ url }) => url)).toEqual([TRACES]);
  expect(requests[0].headers).toMatchObject({
    authorization: `Basic ${Buffer.from('pk:my-secret').toString('base64')}`, 'x-langfuse-ingestion-version': '4', 'content-type': 'application/x-protobuf',
  });
  expect(spans.map((span) => span.name)).toEqual(['step', 'job']);
  expect([root.status, child.status]).toEqual(['ok', 'error']);
  expect([named('job').traceId, named('step').traceId]).toEqual([root.traceId, root.traceId]);
  expect(named('job').spanId).toMatch(/^[0-9a-f]{16}$/);
  expect([named('job').parentSpanId, named('step').parentSpanId]).toEqual([undefined, named('job').spanId]);
  expect(attributesOf(named('job'))).toMatchObject({ 'langfuse.observation.type': 'span', 'langfuse.trace.name': 'job', 'langfuse.observation.metadata.version': '2' });
  expect(named('step').status).toEqual({ code: 2, message: 'boom' });
  expect(attributesOf(named('step'))).toMatchObject({
    'langfuse.trace.name': 'job', 'langfuse.trace.metadata.version': '2', 'langfuse.observation.metadata.a': '{"b":1}',
    'langfuse.observation.level': 'ERROR', 'langfuse.observation.status_message': 'boom',
  });
  expect(warnings).toEqual([]);
  expect(JSON.stringify(langfuse)).not.toContain('my-secret');
});

it('sends events and log lines below their span, and takes ids of other programs', async () => {
  const langfuse = connect();
  const parent = { traceId: 'request-17', spanId: 'handler' };
  const span = langfuse.startSpan('work', undefined, parent);
  langfuse.addSpanEvent(span, 'cache miss', { key: 'k' });
  langfuse.log({ level: 'warn', message: 'slow', timestamp: 1_700_000_000_000, traceId: span.traceId, spanId: span.id, attributes: { ms: 900 } });
  langfuse.log({ level: 'info', message: 'belongs to no trace', timestamp: 1 });
  langfuse.endSpan(span);
  await langfuse.shutdown();

  expect(spans.map(({ name }) => name)).toEqual(['cache miss', 'log:warn', 'work']);
  expect(new Set(spans.map(({ traceId }) => traceId)).size).toBe(1);
  for (const { traceId, spanId } of spans) expect([traceId, spanId]).toEqual([expect.stringMatching(/^[0-9a-f]{32}$/), expect.stringMatching(/^[0-9a-f]{16}$/)]);
  expect([named('cache miss').parentSpanId, named('log:warn').parentSpanId]).toEqual([named('work').spanId, named('work').spanId]);
  expect(attributesOf(named('log:warn'))).toMatchObject({
    'langfuse.observation.type': 'event', 'langfuse.observation.metadata.message': 'slow', 'langfuse.observation.metadata.ms': '900',
  });
  expect(named('log:warn').startTimeUnixNano).toBe('1700000000000000000');
});

it('sends a metric as a score of its trace, and says so when it has none', async () => {
  const langfuse = connect();
  const span = langfuse.startSpan('work');
  langfuse.recordMetric({ name: 'quality', value: 0.9, type: 'gauge', timestamp: 1_700_000_000_000, tags: { by: 'me' }, traceId: span.traceId, spanId: span.id });
  langfuse.recordMetric({ name: 'lost', value: 1, type: 'gauge', timestamp: 1 });
  langfuse.recordMetric({ name: 'lost', value: 2, type: 'gauge', timestamp: 1 });
  langfuse.endSpan(span);
  await langfuse.shutdown();
  const id = expect.stringMatching(/^[0-9a-f]{32}$/);
  const timestamp = '2023-11-14T22:13:20.000Z';
  expect(JSON.parse(requests.find(({ url }) => url === SCORES)!.body)).toEqual({ batch: [{
    id, type: 'score-create', timestamp,
    body: { id, timestamp, traceId: span.traceId, observationId: named('work').spanId, name: 'quality', value: 0.9, dataType: 'NUMERIC', metadata: { by: 'me' } },
  }] });
  expect(warnings).toEqual([expect.stringMatching(/metric "lost" is not sent.*traceId/)]);
});

it('reports what the server refused, also with status 207', async () => {
  answer = (url) => (url === SCORES ? { status: 207, body: '{"successes":[],"errors":[{"id":"x","status":400}]}' } : { status: 401 });
  const langfuse = connect();
  const span = langfuse.startSpan('work');
  langfuse.recordMetric({ name: 'm', value: 1, type: 'gauge', timestamp: 1, traceId: span.traceId });
  langfuse.endSpan(span);
  await langfuse.flush();
  expect(warnings.sort()).toEqual([
    expect.stringMatching(/1 metric\(s\) were NOT delivered to langfuse: the server refused them \(400\)/),
    expect.stringMatching(/1 span\(s\) were NOT delivered to langfuse: the server answered with status 401/),
  ]);
  await langfuse.shutdown();
  expect(requests).toHaveLength(2);
});

it('keeps a bounded number while the server is down, and sends nothing again and again', async () => {
  answer = () => ({ status: 500 });
  const langfuse = connect();
  const { traceId } = langfuse.startSpan('first');
  for (let i = 0; i < 10_000; i++) {
    langfuse.endSpan(langfuse.startSpan(`s${i}`));
    langfuse.recordMetric({ name: 'm', value: i, type: 'gauge', timestamp: 1, traceId });
  }
  await langfuse.flush();
  const { scores, traces } = langfuse as unknown as { scores: Array<{ body: { value: number } }>; traces: Map<string, unknown> };
  expect([scores.length, scores[999].body.value]).toEqual([1_000, 9_999]);
  expect(traces.size).toBeLessThanOrEqual(1_000);
  expect(warnings.some((line) => /10000 span\(s\) were NOT delivered/.test(line))).toBe(true);
  const sent = requests.filter(({ url }) => url === TRACES).length;
  expect(sent).toBeLessThan(300);

  answer = () => ({ status: 200 });
  await langfuse.shutdown();
  expect(scores.length + (langfuse as any).scores.length).toBeLessThanOrEqual(1_000);
  expect((langfuse as any).scores).toEqual([]);
  expect(requests.filter(({ url }) => url === TRACES)).toHaveLength(sent);
}, 30_000);

it('sends a span whose attributes JSON cannot hold', async () => {
  const langfuse = connect();
  const loop: Record<string, unknown> = {};
  loop.self = loop;
  langfuse.endSpan(langfuse.startSpan('odd', { loop, big: { n: BigInt(1) } }));
  await langfuse.shutdown();

  expect(attributesOf(named('odd'))).toMatchObject({ 'langfuse.observation.metadata.loop': '[object Object]' });
  expect(warnings).toEqual([]);
});

it('keeps the trace of a span that ends after the first one', async () => {
  const langfuse = connect();
  const root = langfuse.startSpan('job');
  const child = langfuse.startSpan('late', undefined, { traceId: root.traceId, spanId: root.id });
  langfuse.endSpan(root);
  langfuse.endSpan(child);
  await langfuse.shutdown();

  expect(attributesOf(named('late'))).toMatchObject({ 'langfuse.trace.name': 'job' });
});

it('keeps the tags a score was recorded with', async () => {
  const langfuse = connect();
  const { traceId } = langfuse.startSpan('job');
  const tags = { phase: 'first' };
  langfuse.recordMetric({ name: 'm', value: 1, type: 'gauge', timestamp: 1, tags, traceId });
  tags.phase = 'second';
  await langfuse.shutdown();
  expect(JSON.parse(requests[0].body).batch[0].body.metadata).toEqual({ phase: 'first' });
});

it('says how many scores it had to drop', async () => {
  const langfuse = connect({ flushAt: 5000 });
  const { traceId } = langfuse.startSpan('job');
  for (let i = 0; i < 1003; i++) langfuse.recordMetric({ name: 'm', value: i, type: 'gauge', timestamp: 1, traceId });
  await langfuse.shutdown();
  expect(warnings).toEqual(['[OBSERVABILITY] 3 metric(s) were NOT delivered to langfuse: more than 1000 were waiting.']);
});

it('sends a score recorded while a flush() with nothing to send is under way', async () => {
  const langfuse = connect();
  const { traceId } = langfuse.startSpan('job');
  const empty = langfuse.flush();
  langfuse.recordMetric({ name: 'm', value: 1, type: 'gauge', timestamp: 1, traceId });
  await langfuse.shutdown();
  expect(requests.map(({ url }) => url)).toEqual([SCORES]);
  await empty;
});

it('lets the adapter fall back from blank settings, and keeps what the caller passed', async () => {
  const saved = { ...process.env };
  Object.assign(process.env, { LANGFUSE_PUBLIC_KEY: 'pk', LANGFUSE_SECRET_KEY: 'my-secret', LANGFUSE_HOST: baseUrl, LANGFUSE_BASE_URL: baseUrl });
  try {
    const adapter = new LangfuseObservabilityAdapter({ name: 'langfuse', apiKey: '', baseUrl: '' });
    await adapter.initialize();
    const trace = adapter.startTrace('job', { traceName: 'release-7', big: BigInt(1) });
    const span = trace.startSpan('ask', 'llm');
    span.setAttributes({ n: BigInt(2) });
    span.setProviderMetadata({ provider: 'p', model: 'm', latencyMs: 12, retryCount: 1 });
    span.end();
    trace.end();
    await adapter.shutdown();
    expect(requests.map(({ url }) => url)).toEqual([TRACES]);
    expect(attributesOf(named('ask'))).toMatchObject({
      'langfuse.trace.name': 'job', 'langfuse.trace.metadata.traceName': 'release-7', 'langfuse.trace.metadata.big': '1',
      'praisonai.n': '2', 'praisonai.retryCount': expect.anything(), 'langfuse.observation.metadata.latencyMs': expect.anything(),
    });
  } finally {
    process.env = saved;
  }
});
