import { createHook } from 'node:async_hooks';
import { Agent } from '../../../src';

/**
 * Every `async` layer that a turn goes through makes two or three promises, also when it has nothing to do. A server
 * with many agents pays for them in every turn. A step without work should be skipped, not awaited.
 * `tests/development/turn-cost.mjs` measures the built package, with its memory.
 */
it('a turn with nothing to load, save or print makes few promises', async () => {
  const answer = JSON.stringify({ choices: [{ index: 0, message: { role: 'assistant', content: 'Hello.' }, finish_reason: 'stop' }] });
  // No real Response: what its streams make differs from one version of Node to the next.
  const fetch = async () => ({ ok: true, status: 200, headers: new Headers({ 'content-type': 'application/json' }), text: async () => answer });
  const turn = () => new Agent({
    instructions: 'Be brief.', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: 'http://127.0.0.1:9/v1', stream: false, verbose: false, rules: false, fetch,
  } as any).chat('Hello');
  await turn(); // loads what is loaded once

  let promises = 0;
  const hook = createHook({ init: (_id, type) => { if (type === 'PROMISE') promises++; } }).enable();
  try {
    expect(await turn()).toBe('Hello.');
  } finally {
    hook.disable();
  }
  // 62 when this was written, and 114 before the steps without work were skipped.
  expect(promises).toBeLessThanOrEqual(66);
});
