/** A turn is the same however it is asked for and whichever client reaches the model. */
import { contractCase, conversation, gate, outcome, PATHS, readAll, type Agent } from './support';
import type { ModelScript } from '../../helpers/http-model-server';

const answered = (body: any) => body.messages.some((m: any) => m.role === 'tool');
/** One tool call, then an answer. */
const lookFirst: ModelScript = ({ body }) =>
  answered(body) ? { text: 'It is sunny.' } : { text: 'Let me look.', tools: [{ name: 'look', args: { q: 'Paris' } }] };
/** What a request says, call by call, without ids. */
const said = (body: any) =>
  body.messages.flatMap((m: any) => [
    ...(m.role === 'system' ? [] : [`${m.role}: ${typeof m.content === 'string' ? m.content : ''}`]),
    ...(m.tool_calls ?? []).map((call: any) => `calls ${call.function.name} ${call.function.arguments}`),
  ]);

async function events(agent: Agent, prompt = 'go', options: any = {}): Promise<any[]> {
  const seen: any[] = [];
  for await (const event of agent.streamEvents(prompt, options)) seen.push(event);
  return seen;
}
/** Event types; a run of text pieces counts once. */
const types = (seen: any[]) => seen.map((event) => event.type).filter((type, i, all) => type !== all[i - 1]);

contractCase('chat, start, stream and streamEvents send the same requests', async ({ serve, agent }) => {
  const ways: Record<string, (a: Agent) => Promise<unknown>> = {
    chat: (a) => a.chat('go'),
    start: (a) => a.start('go'),
    stream: (a) => readAll(a.stream('go')),
    streamEvents: (a) => events(a),
  };
  const sent = new Set<string>();
  for (const { llm } of PATHS) {
    for (const ask of Object.values(ways)) {
      for (const stream of [true, false]) {
        const server = await serve(lookFirst);
        await ask(agent(server, { llm, stream, output: 'silent', tools: [(function look(q: string) { return `sunny in ${q}`; })] }));
        sent.add(JSON.stringify(server.requests.map(({ body, toolNames }) => [said(body), toolNames])));
      }
    }
  }
  expect([...sent].map((text) => JSON.parse(text))).toEqual([[
    [['user: go'], ['look']],
    [['user: go', 'assistant: Let me look.', 'calls look {"q":"Paris"}', 'tool: sunny in Paris'], ['look']],
  ]]);
});

contractCase('Events and hooks of a turn with a tool come in one order', async ({ serve, agent }) => {
  for (const { path, llm } of PATHS) {
    const server = await serve(lookFirst);
    const order: string[] = [];
    const names = ['agent_start', 'pre_llm_call', 'post_llm_call', 'pre_tool_call', 'post_tool_call', 'agent_complete'];
    const hooks = Object.fromEntries(names.map((name) => [name, () => { order.push(name); }]));
    const a = agent(server, { llm, hooks, tools: [(function look(q: string) { order.push('look'); return q; })] });
    expect({ path, events: types(await events(a)) }).toEqual({ path, events: ['text', 'tool_call', 'tool_result', 'text', 'finish'] });
    expect({ path, order }).toEqual({
      path,
      order: ['agent_start', 'pre_llm_call', 'post_llm_call', 'pre_tool_call', 'look', 'post_tool_call', 'pre_llm_call', 'post_llm_call', 'agent_complete'],
    });
  }
});

contractCase('The model that repeats one call is asked for an answer', async ({ serve, agent }) => {
  for (const { path, llm } of PATHS) {
    const server = await serve(({ body }) =>
      body.tool_choice === 'none' ? { text: 'That is all.' } : { tools: [{ name: 'look', args: { q: 'Paris' } }] });
    let ran = 0;
    const a = agent(server, { llm, tools: [(function look(q: string) { ran++; return q; })] });
    expect({ path, answer: await a.chat('go'), stop: a.lastStopReason }).toEqual({ path, answer: 'That is all.', stop: 'max_steps' });
    // Long before the step limit of 20.
    expect(ran).toBeLessThan(10);
  }
});

contractCase('An answer cut at the token limit says so, with tools and without', async ({ serve, agent }) => {
  for (const { path, llm } of PATHS) {
    for (const stream of [true, false]) {
      for (const tools of [[], [(function look(q: string) { return q; })]]) {
        const server = await serve(() => ({ text: 'Once upon', finish: 'length' }));
        const a = agent(server, { llm, stream, tools, outputContinuation: false });
        const answer = await a.chat('go');
        expect({ path, stream, tools: tools.length, answer, stop: a.lastStopReason }).toEqual({
          path, stream, tools: tools.length, answer: 'Once upon', stop: 'length_truncated',
        });
      }
    }
  }
});

contractCase('A tool forced by name is forced once', async ({ serve, agent }) => {
  const server = await serve(lookFirst);
  const a = agent(server, { tools: [(function look(q: string) { return q; }), (function wait(q: string) { return q; })] });
  expect(await a.chat('go', { toolChoice: 'look' })).toBe('It is sunny.');
  expect(server.requests.map(({ body }) => body.tool_choice?.function?.name ?? body.tool_choice ?? 'auto')).toEqual(['look', 'auto']);
});

contractCase('A fallback model goes on after the tools that ran', async ({ serve, agent }) => {
  const server = await serve((request, index) =>
    request.body.model === 'main' && answered(request.body)
      ? { status: 404, error: { message: 'The model main does not exist', code: 'model_not_found' } }
      : (lookFirst as Function)(request, index));
  let ran = 0;
  const a = agent(server, { llm: { model: 'main', fallbackModels: ['second'] }, tools: [(function look(q: string) { ran++; return q; })] });
  expect(await a.chat('go')).toBe('It is sunny.');
  expect(server.requests.map(({ body }) => [body.model, said(body).length])).toEqual([['main', 1], ['main', 4], ['second', 4]]);
  expect(ran).toBe(1);
});

contractCase('Overlapping runs with tools keep their own conversation', async ({ serve, agent }) => {
  for (const { path, llm } of PATHS) {
    const server = await serve(({ body }) => {
      const question = body.messages.filter((m: any) => m.role === 'user').at(-1).content;
      const tool = body.messages.findLast((m: any) => m.role === 'tool' || m.role === 'user');
      return tool.role === 'tool' ? { text: `${question} got ${tool.content}` } : { tools: [{ name: 'look', args: { q: question } }] };
    });
    const all = gate();
    let inside = 0;
    const a = agent(server, { llm, tools: [(async function look(q: string) { if (++inside === 3) all.open(); await all.opened; return `<${q}>`; })] });
    const answers = await Promise.all(['one', 'two', 'three'].map((question) => a.chat(question)));
    expect({ path, answers }).toEqual({ path, answers: ['one got <one>', 'two got <two>', 'three got <three>'] });
    for (const { body } of server.requests) expect(said(body).filter((line: string) => line.startsWith('user:'))).toHaveLength(1);
  }
});

contractCase('Cancelling in a hook, or in the wait between two tries, ends the run', async ({ serve, agent }) => {
  for (const { path, llm } of PATHS) {
    const stop = new AbortController();
    const server = await serve(lookFirst);
    const inHook = agent(server, { llm, hooks: { post_llm_call: () => stop.abort() }, tools: [(function look(q: string) { return q; })] });
    expect({ path, status: (await outcome(inHook.chat('go', { signal: stop.signal }))).status }).toEqual({ path, status: 'rejected' });
    expect({ path, requests: server.requests.length }).toEqual({ path, requests: 1 });

    const later = new AbortController();
    const busy = await serve(() => ({ status: 503, headers: { 'retry-after': '30' } }));
    const waiting = agent(busy, { llm }).chat('go', { signal: later.signal });
    const result = outcome(waiting);
    await busy.waitForRequests(1);
    setTimeout(() => later.abort(), 20);
    expect({ path, status: (await result).status }).toEqual({ path, status: 'rejected' });
    expect(busy.requests).toHaveLength(1);
  }
});

contractCase('An answer from the cache asks nobody and is remembered', async ({ serve, agent }) => {
  const server = await serve(({ messages }) => ({ text: `answer ${messages.filter((m: any) => m.role === 'user').length}` }));
  const a = agent(server, { cache: true });
  expect([await a.chat('one'), await a.chat('one')]).toEqual(['answer 1', 'answer 1']);
  expect(server.requests).toHaveLength(1);
  expect(a.getResult()).toBe('answer 1');
  await a.chat('two');
  expect(conversation(server.requests[1].body)).toContain('assistant:answer 1');
});

contractCase('A critique after a tool sees the answer, and its tokens are counted', async ({ serve, agent }) => {
  const server = await serve((request, index) =>
    request.body.response_format
      ? { text: '{"reflection":"good","satisfactory":"yes"}', usage: { prompt: 7, completion: 3 } }
      : { ...(lookFirst as Function)(request, index), usage: { prompt: 10, completion: 5 } });
  const a = agent(server, { reflection: true, tools: [(function look(q: string) { return q; })] });
  expect(await a.chat('go')).toBe('It is sunny.');
  expect(server.requests).toHaveLength(3);
  expect(JSON.stringify(server.requests[2].messages)).toContain('It is sunny.');
  expect([a.costSummary.tokensIn, a.costSummary.tokensOut]).toEqual([27, 13]);
});
