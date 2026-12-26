/** Providers fail in many ways: recover from the short ones, report the rest honestly. */
import { contractCase, mentions, outcome, PATHS } from './support';
import { quickBackOff } from '../../helpers/quick-back-off';

/** Tells the client to retry almost at once, so no test waits for a back-off. */
const soon = { 'retry-after-ms': '1' };
const [openai, other] = PATHS;
const cutAnswer = { chunks: ['The ', 'answer ', 'is ', '42'], cutAfter: 2 };

contractCase('Two rate limits or server errors in a row are recovered', async ({ serve, agent }) => {
  for (const { path, llm } of PATHS) {
    for (const status of [429, 500]) {
      for (const stream of [true, false]) {
        const server = await serve([{ status, headers: soon }, { status, headers: soon }, { text: 'ok' }]);
        const result = await outcome(agent(server, { llm, stream }).chat('go'));
        expect({ path, status, stream, value: result.value }).toEqual({ path, status, stream, value: 'ok' });
        expect(server.requests).toHaveLength(3);
      }
    }
  }
});

contractCase('The Retry-After header is honoured', async ({ serve, agent }) => {
  const server = await serve([{ status: 429, headers: { 'retry-after': '0.1' } }, { text: 'ok' }]);
  const timers = jest.spyOn(globalThis, 'setTimeout');
  expect(await agent(server).chat('go')).toBe('ok');
  const asked = timers.mock.calls.map(([, ms]) => ms ?? 0);
  timers.mockRestore();
  expect(server.requests[1].at - server.requests[0].at).toBeGreaterThanOrEqual(95);
  // The client's own first back-off is between 375 and 1000 ms.
  expect(asked).toContain(100);
  expect(asked.filter((ms) => ms >= 375 && ms <= 1000)).toEqual([]);
});

contractCase('A connection reset before the reply is recovered', async ({ serve, agent }) => {
  const server = await serve([{ reset: true }, { text: 'ok' }]);
  const restore = quickBackOff();
  expect(await agent(server).chat('go').finally(restore)).toBe('ok');
  expect(server.requests).toHaveLength(2);
});

contractCase('No credit left fails at once with its code', async ({ serve, agent }) => {
  const server = await serve(() => ({
    status: 429,
    error: { type: 'insufficient_quota', code: 'insufficient_quota', message: 'You exceeded your current quota' },
    headers: soon,
  }));
  const result = await outcome(agent(server).chat('go'));
  expect({ status: result.status, code: result.error?.code, requests: server.requests.length }).toEqual({
    status: 'rejected', code: 'insufficient_quota', requests: 1,
  });
});

for (const [name, { llm }] of [
  ['A wrong key fails at once with its status', openai],
  ['A wrong key on another provider fails at once with its status', other],
] as const) {
  contractCase(name, async ({ serve, agent }) => {
    for (const stream of [true, false]) {
      const server = await serve(() => ({ status: 401, error: { message: 'bad key' } }));
      const result = await outcome(agent(server, { llm, stream }).chat('go'));
      expect({ stream, status: result.status, requests: server.requests.length }).toEqual({
        stream, status: 'rejected', requests: 1,
      });
      expect({ stream, saysStatus: mentions(result.error, '401') }).toEqual({ stream, saysStatus: true });
    }
  });
}

contractCase('A lasting rate limit on another provider is tried at most three times', async ({ serve, agent }) => {
  const server = await serve(() => ({ status: 429, headers: soon }));
  const stop = new AbortController();
  const call = outcome(agent(server, { llm: other.llm, stream: false }).chat('go', undefined, stop.signal));
  // A fourth request already answers the question; do not sit out the rest.
  await Promise.race([call, server.waitForRequests(4).then(() => stop.abort(), () => undefined)]);
  expect(server.requests.length).toBeLessThanOrEqual(3);
  expect((await call).status).toBe('rejected');
});

contractCase('A connection reset mid-answer is an error', async ({ serve, agent }) => {
  for (const { path, llm } of PATHS) {
    const server = await serve(() => cutAnswer);
    const a = agent(server, { llm });
    const result = await outcome(a.chat('go'));
    expect({ path, status: result.status, stop: a.lastStopReason }).toEqual({ path, status: 'rejected', stop: 'error' });
  }
});

contractCase('A connection reset mid-answer keeps the text received so far', async ({ serve, agent }) => {
  const server = await serve(() => cutAnswer);
  const result = await outcome(agent(server).chat('go'));
  expect(mentions(result.error, 'The answer')).toBe(true);
});

for (const [name, { llm }] of [
  ['A stream that ends early is not a finished answer', openai],
  ['A stream that ends early on another provider is not a finished answer', other],
] as const) {
  contractCase(name, async ({ serve, agent }) => {
    const server = await serve(() => ({ ...cutAnswer, cutWith: 'end' }));
    const a = agent(server, { llm });
    const { status } = await outcome(a.chat('go'));
    expect(status).toBe('rejected');
    expect(a.lastStopReason).not.toBe('completed');
  });
}

contractCase('A stream cut inside tool arguments does not run the tool', async ({ serve, agent }) => {
  const pay = { name: 'pay', args: { to: 'bob', amount: '100' } };
  const server = await serve((_, index) =>
    index === 0 ? { tools: [pay], cutInToolArgs: true, cutWith: 'end' } : { text: 'ok' },
  );
  let paid = 0;
  const pays = function pay(to: string, amount: string) { paid++; return to + amount; };
  const { status } = await outcome(agent(server, { tools: [pays] }).chat('go'));
  expect({ status, paid }).toEqual({ status: 'rejected', paid: 0 });
});

for (const [name, finish] of [
  ['An answer cut by the token limit is flagged or continued', 'length'],
  ['An answer stopped by a content filter is flagged', 'content_filter'],
] as const) {
  contractCase(name, async ({ serve, agent }) => {
    for (const { path, llm } of PATHS) {
      const server = await serve((_, index) => (index === 0 ? { text: 'The first half', finish } : { text: 'and the rest' }));
      const a = agent(server, { llm });
      const { status } = await outcome(a.chat('go'));
      expect({ path, status }).not.toEqual({ path, status: 'waiting' });
      const continued = finish === 'length' && server.requests.length > 1;
      expect({ path, looksComplete: a.lastStopReason === 'completed' && !continued }).toEqual({ path, looksComplete: false });
    }
  });
}

const tooLong = {
  status: 400,
  error: { type: 'invalid_request_error', code: 'context_length_exceeded', message: 'maximum context length is 8192 tokens' },
};

contractCase('A conversation that is too long gives a clear error', async ({ serve, agent }) => {
  const server = await serve(() => tooLong);
  const result = await outcome(agent(server).chat('go'));
  expect(result.status).toBe('rejected');
  expect(result.error).toMatchObject({ status: 400, code: 'context_length_exceeded' });
});

contractCase('A conversation that is too long is shortened and sent again', async ({ serve, agent }) => {
  const server = await serve(({ messages }) => (JSON.stringify(messages).length > 6000 ? tooLong : { text: 'ok' }));
  const a = agent(server, { context: true });
  a.setHistory(
    Array.from({ length: 20 }, (_, i) => ({ role: i % 2 ? 'assistant' : 'user', content: 'z'.repeat(500) }) as const),
  );
  expect(await outcome(a.chat('go'))).toMatchObject({ status: 'resolved', value: 'ok' });
});

contractCase('A retry after a tool ran does not run the tool again', async ({ serve, agent }) => {
  let failures = 0;
  const server = await serve((request) => {
    if (!request.toolMessages.length) return { tools: [{ name: 'pay', args: { to: 'bob' } }] };
    return failures++ < 2 ? { status: 429, headers: soon } : { text: 'paid' };
  });
  let paid = 0;
  const pay = (to: string) => { paid++; return `sent to ${to}`; };
  const a = agent(server, { stream: false, retry: { maxRetries: 2, baseDelay: 0.001 }, tools: [pay] });
  const result = await outcome(a.chat('pay bob once'));
  expect({ value: result.value, paid }).toEqual({ value: 'paid', paid: 1 });
});
