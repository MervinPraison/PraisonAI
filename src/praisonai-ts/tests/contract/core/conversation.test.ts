/** Streaming, memory between turns, and many callers on one agent. */
import { contractCase, conversation, gate, lastUserText, outcome, PATHS, readAll, together } from './support';

contractCase('Text arrives while the model is still writing', async ({ serve, agent }) => {
  for (const { path, llm } of PATHS) {
    // The server holds the second piece until the reader has the first.
    const firstRead = gate();
    async function* pieces() {
      yield 'one ';
      await firstRead.opened;
      yield 'two';
    }
    const server = await serve(() => ({ chunks: pieces() }));
    const seen: string[] = [];
    const reading = (async () => {
      for await (const piece of agent(server, { llm }).stream('go')) {
        seen.push(piece);
        firstRead.open();
      }
    })();
    const result = await outcome(reading);
    firstRead.open();
    expect({ path, status: result.status, seen }).toEqual({ path, status: 'resolved', seen: ['one ', 'two'] });
  }
});

contractCase('Streamed text and tool events keep their order', async ({ serve, agent }) => {
  const server = await serve([
    { text: 'Checking.', tools: [{ name: 'look', args: { q: '1' } }] },
    { text: 'Done.' },
  ]);
  const events: string[] = [];
  for await (const event of agent(server, { tools: [function look(q: string) { return `r${q}`; }] }).streamEvents('go')) {
    events.push(event.type === 'text' ? event.delta : event.type);
  }
  expect(events).toEqual(['Checking.', 'tool_call', 'tool_result', 'Done.', 'finish']);
});

const rememberedTurns = ['user:my name is Bob', 'assistant:ok', 'user:what is my name'];

contractCase('chat() remembers the turn before', async ({ serve, agent }) => {
  const server = await serve([{ text: 'ok' }, { text: 'ok' }]);
  const a = agent(server);
  await a.chat('my name is Bob');
  await a.chat('what is my name');
  expect(conversation(server.requests[1].body)).toEqual(rememberedTurns);
});

contractCase('start() remembers the turn before', async ({ serve, agent }) => {
  const server = await serve([{ text: 'ok' }, { text: 'ok' }]);
  const a = agent(server);
  await a.start('my name is Bob');
  await a.start('what is my name');
  expect(conversation(server.requests[1].body)).toEqual(rememberedTurns);
});

contractCase('stream() remembers the turn before', async ({ serve, agent }) => {
  const server = await serve([{ text: 'ok' }, { text: 'ok' }]);
  const a = agent(server);
  await readAll(a.stream('my name is Bob'));
  await readAll(a.stream('what is my name'));
  expect(conversation(server.requests[1].body)).toEqual(rememberedTurns);
});

contractCase('A tool result is still there in the next turn', async ({ serve, agent }) => {
  const server = await serve([{ tools: [{ name: 'look', args: { q: 'x' } }] }, { text: 'ok' }, { text: 'ok' }]);
  const a = agent(server, { tools: [function look() { return 'code 42'; }] });
  await a.chat('look it up');
  await a.chat('what did it say');
  expect(server.requests[2].toolMessages.map((m) => m.content)).toEqual(['code 42']);
});

contractCase('Overlapping chats on one agent get their own replies', async ({ serve, agent }) => {
  // No reply goes out before all three requests are in, so a slow machine cannot miss the overlap.
  const all = together(3);
  const server = await serve(({ body }) => ({
    text: `re:${lastUserText(body)}`,
    waitFor: all(),
    delayMs: lastUserText(body) === 'A' ? 40 : 5,
  }));
  const a = agent(server);
  expect(await Promise.all(['A', 'B', 'C'].map((q) => a.chat(q)))).toEqual(['re:A', 're:B', 're:C']);
  expect(server.peakInFlight).toBe(3);
});

contractCase('200 overlapping streams on one agent get their own replies', async ({ serve, agent }) => {
  const server = await serve(({ body }) => ({ chunks: ['re:', lastUserText(body)] }));
  const a = agent(server);
  const asked = Array.from({ length: 200 }, (_, i) => `q${i}`);
  const replies = await Promise.all(asked.map((q) => readAll(a.stream(q))));
  expect(replies).toEqual(asked.map((q) => `re:${q}`));
});

contractCase('A failed turn leaves no trace in the conversation', async ({ serve, agent }) => {
  const server = await serve([{ text: 'one' }, { status: 400 }, { text: 'three' }]);
  const a = agent(server);
  await a.chat('first');
  expect((await outcome(a.chat('second'))).status).toBe('rejected');
  await a.chat('third');
  expect(conversation(server.requests[2].body)).toEqual(['user:first', 'assistant:one', 'user:third']);
});

contractCase('A failed turn leaves no question behind in the database', async ({ serve, agent }) => {
  const server = await serve([{ text: 'one' }, { status: 400 }, { text: 'three' }]);
  const rows: any[] = [];
  const db = {
    getMessages: async () => [...rows],
    saveMessage: async (row: any) => void rows.push(row),
    deleteMessages: async () => undefined,
  };
  const a = agent(server, { db });
  await a.chat('first');
  await outcome(a.chat('second'));
  await a.chat('third');
  expect(rows.map((row) => `${row.role}:${row.content}`)).toEqual([
    'user:first', 'assistant:one', 'user:third', 'assistant:three',
  ]);
});

contractCase('The context limit bounds what is sent', async ({ serve, agent }) => {
  const server = await serve(() => ({ text: 'y'.repeat(2000) }));
  const a = agent(server, { context: { maxTokens: 2000 } });
  for (let turn = 0; turn < 8; turn++) await a.chat('z'.repeat(2000));
  // About four characters a token, with room for the JSON around them.
  const largest = Math.max(...server.requests.map((r) => JSON.stringify(r.messages).length));
  expect(largest).toBeLessThan(2000 * 4 * 1.25);
});
