/** Stopping a run: a caller who cancels must never be told the work is complete. */
import { getEventListeners } from 'node:events';
import { contractCase, outcome, PATHS, readAll, sleep } from './support';

async function* endless() {
  for (let i = 0; i < 200; i++) {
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
  await sleep(20);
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
    const server = await serve(() => ({ chunks: endless() }));
    const stop = new AbortController();
    const a = agent(server, { tools });
    const call = outcome(a.chat('go', undefined, stop.signal));
    await server.waitForRequests(1);
    await sleep(40);
    stop.abort();
    const result = await call;
    expect({ status: result.status, stop: a.lastStopReason, history: a.getHistory() }).toEqual({
      status: 'rejected', stop: 'cancelled', history: [],
    });
  }
});

contractCase('Cancelling mid-answer on another provider says cancelled', async ({ serve, agent }) => {
  const server = await serve(() => ({ chunks: endless() }));
  const stop = new AbortController();
  const a = agent(server, { llm: PATHS[1].llm });
  const call = outcome(a.chat('go', undefined, stop.signal));
  await server.waitForRequests(1);
  await sleep(40);
  stop.abort();
  const result = await call;
  expect({ status: result.status, stop: a.lastStopReason }).toEqual({ status: 'rejected', stop: 'cancelled' });
  expect(result.error.message).not.toMatch(/timed? ?out/i);
});

contractCase('Cancelling while a tool runs rejects at once', async ({ serve, agent }) => {
  const server = await serve(() => ({ tools: [{ name: 'slow' }] }));
  const stop = new AbortController();
  let finished = false;
  const slow = async () => {
    setTimeout(() => stop.abort(), 10);
    await sleep(300);
    finished = true;
    return 'late';
  };
  const result = await outcome(agent(server, { tools: [slow] }).chat('go', undefined, stop.signal));
  expect({ status: result.status, finished }).toEqual({ status: 'rejected', finished: false });
});

contractCase('AbortSignal.timeout ends the run on time', async ({ serve, agent }) => {
  const server = await serve(() => ({ hang: true }));
  const result = await outcome(agent(server).chat('go', undefined, AbortSignal.timeout(50)));
  expect(result.status).toBe('rejected');
  expect(result.ms).toBeLessThan(1000);
});

contractCase('A cancel signal can be reused without piling up listeners', async ({ serve, agent }) => {
  const server = await serve(() => ({ text: 'ok' }));
  const { signal } = new AbortController();
  const a = agent(server);
  for (let i = 0; i < 20; i++) await readAll(a.stream('go', { signal }));
  expect(getEventListeners(signal, 'abort')).toHaveLength(0);
});
