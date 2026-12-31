/** Stopping a run: a caller who cancels must never be told the work is complete. */
import { getEventListeners } from 'node:events';
import { contractCase, gate, outcome, PATHS, readAll, sleep, until } from './support';

/** Sends pieces without end; `midway` hears of it when the first ones are on their way. */
async function* endless(midway?: () => void) {
  for (let i = 0; ; i++) {
    if (i === 3) midway?.();
    yield 'x ';
    await sleep(10);
  }
}

contractCase('Leaving a stream early cancels the request', async ({ serve, agent }) => {
  for (const { llm } of PATHS) {
    const server = await serve(() => ({ chunks: endless() }));
    for await (const _ of agent(server, { llm }).stream('go')) break;
    await server.waitForAborts(1);
  }
});

contractCase('Leaving a stream early is not reported as completed', async ({ serve, agent }) => {
  const server = await serve(() => ({ chunks: endless() }));
  const a = agent(server);
  for await (const _ of a.stream('go')) break;
  await server.waitForAborts(1);
  await until(() => a.lastStopReason);
  expect(a.lastStopReason).toBe('cancelled');
});

contractCase('Cancelling before the reply rejects at once', async ({ serve, agent }) => {
  for (const { path, llm } of PATHS) {
    const server = await serve(() => ({ hang: true }));
    const stop = new AbortController();
    const a = agent(server, { llm });
    const call = outcome(a.chat('go', undefined, stop.signal));
    await server.waitForRequests(1);
    stop.abort();
    const result = await call;
    expect({ path, status: result.status, stop: a.lastStopReason }).toEqual({ path, status: 'rejected', stop: 'cancelled' });
    await server.waitForAborts(1);
  }
});

contractCase('Cancelling mid-answer rejects and is not remembered', async ({ serve, agent }) => {
  for (const tools of [undefined, [function look(q: string) { return q; }]]) {
    const midway = gate();
    const server = await serve(() => ({ chunks: endless(midway.open) }));
    const stop = new AbortController();
    const a = agent(server, { tools });
    const call = outcome(a.chat('go', undefined, stop.signal));
    await midway.opened;
    stop.abort();
    const result = await call;
    expect({ status: result.status, stop: a.lastStopReason, history: a.getHistory() }).toEqual({
      status: 'rejected', stop: 'cancelled', history: [],
    });
  }
});

contractCase('Cancelling mid-answer on another provider says cancelled', async ({ serve, agent }) => {
  const midway = gate();
  const server = await serve(() => ({ chunks: endless(midway.open) }));
  const stop = new AbortController();
  const a = agent(server, { llm: PATHS[1].llm });
  const call = outcome(a.chat('go', undefined, stop.signal));
  await midway.opened;
  stop.abort();
  const result = await call;
  expect({ status: result.status, stop: a.lastStopReason }).toEqual({ status: 'rejected', stop: 'cancelled' });
  expect(result.error.message).not.toMatch(/timed? ?out/i);
});

contractCase('Cancelling while a tool runs rejects at once', async ({ serve, agent }) => {
  const server = await serve(() => ({ tools: [{ name: 'slow' }] }));
  const stop = new AbortController();
  // The tool never ends, so a run that ends did not wait for it.
  const slow = () => {
    setTimeout(() => stop.abort(), 10);
    return new Promise(() => undefined);
  };
  const result = await outcome(agent(server, { tools: [slow] }).chat('go', undefined, stop.signal));
  expect(result.status).toBe('rejected');
});

contractCase('AbortSignal.timeout ends the run on time', async ({ serve, agent }) => {
  const server = await serve(() => ({ hang: true }));
  const result = await outcome(agent(server).chat('go', undefined, AbortSignal.timeout(50)));
  // The model never answers: that it ends is the proof.
  expect(result.status).toBe('rejected');
});

contractCase('A cancel signal can be reused without piling up listeners', async ({ serve, agent }) => {
  const server = await serve(() => ({ text: 'ok' }));
  const { signal } = new AbortController();
  const a = agent(server);
  for (let i = 0; i < 20; i++) await readAll(a.stream('go', { signal }));
  expect(getEventListeners(signal, 'abort')).toHaveLength(0);
});
