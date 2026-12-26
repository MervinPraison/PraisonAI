/** `runToolCalls` with `record`: how each call of a round went, for who reports the steps of a run. */
import { runToolCalls, type ToolHost } from '../../../src/agent/loop/tool-calls';
import type { RunToolCall } from '../../../src/agent/loop/types';

const host = (functions: Record<string, Function>, more: Partial<ToolHost> = {}): ToolHost => ({
  agent: { name: 'a', getHooks: () => undefined, getSessionId: () => 's' },
  functions,
  register: (name, run) => { functions[name] = run; },
  handOff: async () => '',
  maxCalls: 10,
  ...more,
});
const call = (id: string, name: string, args: string) => ({ id, function: { name, arguments: args } });

describe('the record of a tool round', () => {
  it('keeps the order of the calls, and says which ones failed', async () => {
    let endFirst!: () => void;
    const first = new Promise<void>((resolve) => { endFirst = resolve; });
    const record: RunToolCall[] = [];
    const answers = await runToolCalls(host({
      slow: async () => { await first; return { n: 1 }; },
      quick: () => { endFirst(); return 'Error: only a text'; },
      boom: () => { throw new Error('kaput'); },
    }, { maxCalls: 4 }), [
      call('1', 'slow', '{"q":"x"}'), call('2', 'quick', ''), call('3', 'boom', '{}'), call('4', 'quick', '{"q":'), call('5', 'quick', '{}'),
    ], { record });

    expect(record).toEqual([
      { callId: '1', name: 'slow', args: { q: 'x' }, ok: true, output: '{"n":1}' },
      { callId: '2', name: 'quick', args: {}, ok: true, output: 'Error: only a text' },
      { callId: '3', name: 'boom', args: {}, ok: false, output: 'Error: kaput' },
      { callId: '4', name: 'quick', args: {}, ok: false, output: expect.stringMatching(/^Error: /) },
      { callId: '5', name: 'quick', args: {}, ok: false, output: expect.stringContaining('limit') },
    ]);
    expect(answers.map(({ tool_call_id, content }) => [tool_call_id, content])).toEqual(record.map(({ callId, output }) => [callId, output]));
  });

  it('names the tool inside `tool_call`, as the events do', async () => {
    const record: RunToolCall[] = [];
    const events: any[] = [];
    const functions = { add: ({ a, b }: any) => a + b };
    await runToolCalls(host(functions), [call('1', 'tool_call', '{"tool_name":"add","tool_args":{"a":1,"b":2}}')], {
      turn: { functions, toolSearch: { bridgeMode: true, deferrableTools: [] } as any },
      onEvent: (event) => events.push(event),
      record,
    });
    expect(record).toEqual([{ callId: '1', name: 'add', args: { a: 1, b: 2 }, ok: true, output: '3' }]);
    expect(events[0]).toEqual({ type: 'tool_call', callId: '1', name: 'add', args: { a: 1, b: 2 } });
  });
});
