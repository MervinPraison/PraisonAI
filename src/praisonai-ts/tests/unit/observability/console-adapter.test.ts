/** What the console adapter prints, and what it keeps of the run. */
import { ConsoleObservabilityAdapter } from '../../../src/observability/adapters/console';
import { PatronusObservabilityAdapter } from '../../../src/observability/adapters/external/patronus';

afterEach(() => jest.restoreAllMocks());

async function run(adapter: ConsoleObservabilityAdapter) {
  const lines: unknown[][] = [];
  jest.spyOn(console, 'log').mockImplementation((...args) => { lines.push(args); });
  jest.spyOn(console, 'error').mockImplementation((...args) => { lines.push(args); });
  await adapter.initialize();
  // Taken off the context, as a caller may do.
  const { traceId, startSpan, end } = adapter.startTrace('run', { a: 1 }, { agentId: 'x' });
  const outer = startSpan('outer', 'agent');
  const inner = startSpan('inner', 'tool', outer.spanId);
  inner.addEvent('step', { n: 1 });
  inner.setAttributes({ size: 2 });
  inner.setProviderMetadata({ provider: 'p', model: 'm' } as any);
  const error = new Error('broken');
  inner.recordError(error);
  const { end: endInner } = inner;
  endInner('failed');
  outer.end();
  end();
  adapter.endSpan('nosuch', undefined, { b: 2 });
  adapter.endTrace('nosuch');
  const [trace] = adapter.getAllTraces();
  expect(adapter.getTrace(traceId)).toBe(trace);
  expect(trace).toMatchObject({
    name: 'run', status: 'completed', metadata: { a: 1 }, attribution: { agentId: 'x' },
    spans: [
      { name: 'outer', status: 'completed', attributes: {}, events: [] },
      { name: 'inner', status: 'failed', parentId: outer.spanId, attributes: { size: 2 }, events: [{ name: 'step', attributes: { n: 1 } }], error: { message: 'broken' } },
    ],
  });
  await adapter.flush();
  await adapter.shutdown();
  expect(adapter.getAllTraces()).toEqual([]);
  const said = lines.map(([text, ...rest]) => [String(text).replace(/\d+ms/, 'Nms'), ...rest]);
  return { said, traceId, outer: outer.spanId, inner: inner.spanId, stack: error.stack };
}

it('prints a run', async () => {
  const { said } = await run(new ConsoleObservabilityAdapter());
  expect(said).toEqual([
    ['[OBSERVABILITY] Console adapter initialized'],
    ['[TRACE START] run', ''],
    ['  [SPAN START] outer (agent)', ''],
    ['  [SPAN START] inner (tool)', ''],
    ['    [EVENT] step', ''],
    ['    [ERROR] broken', ''],
    ['  [SPAN END] inner - failed (Nms)', ''],
    ['  [SPAN END] outer - completed (Nms)', ''],
    ['[TRACE END] run - completed'],
    ['  [SPAN END] nosuch - completed', ''],
    ['[TRACE END] nosuch - completed'],
    ['[OBSERVABILITY] Console adapter shutdown'],
  ]);
});

it('prints the details too when verbose', async () => {
  const { said, traceId, outer, inner, stack } = await run(new ConsoleObservabilityAdapter({ verbose: true }));
  expect(said).toEqual([
    ['[OBSERVABILITY] Console adapter initialized'],
    ['[TRACE START] run', { traceId, metadata: { a: 1 }, attribution: { agentId: 'x' } }],
    ['  [SPAN START] outer (agent)', { spanId: outer, parentId: undefined }],
    ['  [SPAN START] inner (tool)', { spanId: inner, parentId: outer }],
    ['    [EVENT] step', { n: 1 }],
    ['    [ERROR] broken', stack],
    ['  [SPAN END] inner - failed (Nms)', { size: 2, model: { provider: 'p', model: 'm' } }],
    ['  [SPAN END] outer - completed (Nms)', {}],
    ['[TRACE END] run - completed'],
    ['  [SPAN END] nosuch - completed', { b: 2 }],
    ['[TRACE END] nosuch - completed'],
    ['[OBSERVABILITY] Console adapter shutdown'],
  ]);
});

it('an adapter that delivers nothing keeps the run, and says so once and at each flush', async () => {
  const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
  const adapter = new PatronusObservabilityAdapter();
  expect(adapter).toMatchObject({ name: 'patronus', isEnabled: false, delivers: false });
  await adapter.initialize();
  expect(warn).toHaveBeenCalledTimes(1);
  const trace = adapter.startTrace('run');
  const span = trace.startSpan('step', 'tool');
  span.addEvent('e');
  span.recordError(new Error('broken'));
  span.end('failed');
  trace.end();
  expect(adapter.getAllTraces()).toMatchObject([{ name: 'run', status: 'completed', spans: [{ status: 'failed', events: [{ name: 'e' }], error: { message: 'broken' } }] }]);
  await adapter.flush();
  expect(warn).toHaveBeenCalledTimes(2);
  await adapter.shutdown();
  expect(adapter.getAllTraces()).toEqual([]);
});
