/**
 * A handoff or a per-call seed needs an AsyncLocalStorage while it runs. Before
 * Node 24 a store left on slows every `await` of the whole process, so it has
 * to be off again when nothing uses it.
 */
import { executionAsyncId } from 'node:async_hooks';
import { startTinyChatServer, type TinyChatServer } from '../../helpers/tiny-chat-server';
import { Agent } from '../../../src/agent/simple';
import { runWithHandoffChain, currentHandoffChain } from '../../../src/agent/handoff-context';
import { createAsyncStore } from '../../../src/agent/run-scope';

/** Node gives promise continuations an id of their own only while a store is on. */
const storeIsOn = async () => {
  await null;
  return executionAsyncId() !== 0;
};

/** Node 18 has no async store: the SDK then uses its fallback, which the other tests cover there. */
const itWithStore = 'getBuiltinModule' in process ? it : it.skip;

describe('the async store is only on while something uses it', () => {
  let server: TinyChatServer;
  beforeEach(async () => {
    server = await startTinyChatServer((body) =>
      body.tools && body.messages[body.messages.length - 1].role !== 'tool' ? { tool: { name: 'transfer_to_spec' } } : { text: 'ok' });
  });
  afterEach(() => server.close());

  const agent = (name: string, more: object = {}) =>
    new Agent({ name, instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'k', baseURL: server.url, verbose: false, stream: false, ...more });

  it('is off after a handoff and after a seeded call', async () => {
    expect(await storeIsOn()).toBe(false);
    await agent('Triage', { handoffs: [agent('Spec')] }).chat('go');
    expect(server.requests).toHaveLength(3);
    expect(await storeIsOn()).toBe(false);
    await agent('Solo').chat('go', undefined, undefined, { seed: 7 });
    expect(await storeIsOn()).toBe(false);
  });

  it('stays on until the last overlapping run has ended, however it ends', async () => {
    let endFirst!: () => void;
    let failSecond!: (error: Error) => void;
    const first = runWithHandoffChain(['a'], async () => {
      await new Promise<void>((resolve) => { endFirst = resolve; });
      return currentHandoffChain();
    });
    const second = runWithHandoffChain(['b'], () => new Promise((_, reject) => { failSecond = reject; }));
    failSecond(new Error('no'));
    await expect(second).rejects.toThrow('no');
    endFirst();
    await expect(first).resolves.toEqual(['a']);
    expect(await storeIsOn()).toBe(false);
    expect(currentHandoffChain()).toEqual([]);
  });

  itWithStore('is released when the work throws before it returns a promise', async () => {
    const store = createAsyncStore<number>()!;
    expect(() => store.run(1, () => { throw new Error('at once'); })).toThrow('at once');
    expect(await storeIsOn()).toBe(false);
    await expect(store.run(2, async () => { await null; return store.getStore(); })).resolves.toBe(2);
  });
});
