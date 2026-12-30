import { ConsoleObservabilityProvider, MemoryObservabilityProvider } from '../../../src/integrations/observability/base';
import { LangfuseObservabilityProvider } from '../../../src/integrations/observability/langfuse';

afterEach(() => jest.restoreAllMocks());

it.each([
  ['console', () => new ConsoleObservabilityProvider({ verbose: true })],
  ['memory', () => new MemoryObservabilityProvider()],
  ['Langfuse', () => new LangfuseObservabilityProvider({ publicKey: 'p', secretKey: 's' })],
])('%s starts a span, alone and below another', async (_name, make) => {
  jest.spyOn(console, 'log').mockImplementation(() => {});
  jest.spyOn(globalThis, 'fetch').mockImplementation(async () => new Response('{}'));
  const provider = make();
  const id = expect.stringMatching(/^[0-9a-f]{32}$/);
  const attributes = { a: 1 };
  const root = provider.startSpan('root', attributes);
  expect(root).toEqual({ id, traceId: id, parentId: undefined, name: 'root', startTime: expect.any(Number), status: 'unset', attributes, events: [] });
  expect(root.attributes).toBe(attributes);
  expect(root.id).not.toBe(root.traceId);
  const child = provider.startSpan('child', undefined, { traceId: root.traceId, spanId: root.id });
  expect(child).toMatchObject({ traceId: root.traceId, parentId: root.id, name: 'child', attributes: {} });
  await provider.shutdown();
});
