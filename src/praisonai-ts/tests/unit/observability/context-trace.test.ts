/** A sink that is called directly records the same events that an emitter sends. */
import { ContextListSink, ContextTraceEmitter, type ContextEvent } from '../../../src/trace';

const now = new Date('2026-01-01T00:00:00Z');
beforeEach(() => { jest.useFakeTimers({ now }); });
afterEach(() => { jest.useRealTimers(); });

it('builds the same five events', async () => {
  const error = new Error('broken');
  const direct = new ContextListSink();
  direct.onAgentStart('a', 'in');
  direct.onAgentEnd('a', 'out');
  direct.onToolStart('t', { q: 1 });
  direct.onToolEnd('t', [2]);
  direct.onError(error, { step: 3 });

  const sent = new ContextListSink();
  const emitter = new ContextTraceEmitter();
  emitter.addSink(sent);
  await emitter.emitAgentStart('a', 'in');
  await emitter.emitAgentEnd('a', 'out');
  await emitter.emitToolStart('t', { q: 1 });
  await emitter.emitToolEnd('t', [2]);
  await emitter.emitError(error, { step: 3 });

  const timestamp = now.toISOString();
  const expected = [
    { type: 'agent_start', timestamp, agentName: 'a', data: { input: 'in' } },
    { type: 'agent_end', timestamp, agentName: 'a', data: { output: 'out' } },
    { type: 'tool_start', timestamp, toolName: 't', data: { args: { q: 1 } } },
    { type: 'tool_end', timestamp, toolName: 't', data: { result: [2] } },
    { type: 'error', timestamp, data: { error: 'broken', stack: error.stack, context: { step: 3 } } },
  ];
  // As text: the order of the keys counts for whoever writes the events to a file.
  const text = (events: ContextEvent[]) => events.map((event) => JSON.stringify(event));
  expect(text(direct.getEvents())).toEqual(expected.map((event) => JSON.stringify(event)));
  expect(text(sent.getEvents())).toEqual(text(direct.getEvents()));
});
