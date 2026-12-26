/** Handoffs, teams and approvals. */
import { PassThrough } from 'node:stream';
import { contractCase, lastUserText, mentions, outcome, sdk, sleep } from './support';

const isSpecialist = (body: any) => body.messages[0].content.startsWith('SPECIALIST');
const specialist = { name: 'Specialist', instructions: 'SPECIALIST' };
/** The first agent hands off, then repeats what came back. */
const handOff = (request: any, args: object = { reason: 'needs a specialist' }) =>
  request.toolMessages.length
    ? { text: request.toolMessages[0].content }
    : { tools: [{ name: request.toolNames[0], args }] };

contractCase('A handoff returns the specialist answer', async ({ serve, agent }) => {
  const server = await serve((request) => (isSpecialist(request.body) ? { text: 'expert answer' } : handOff(request)));
  const a = agent(server, { handoffs: [agent(server, specialist)] });
  expect(await a.chat('hello')).toContain('expert answer');
  expect(lastUserText(server.requests[1].body)).toContain('hello');
});

contractCase('Handoffs in overlapping runs answer their own question', async ({ serve, agent }) => {
  const questions = Array.from({ length: 20 }, (_, i) => `question <${i + 1}>`);
  const server = await serve((request) => {
    const asked = lastUserText(request.body);
    // The specialist repeats the question it was asked. Earlier questions may be in
    // its context: the runs share one agent, and so one conversation.
    if (isSpecialist(request.body)) return { text: asked };
    return { ...handOff(request), delayMs: questions.indexOf(asked) % 5 };
  });
  const a = agent(server, { handoffs: [agent(server, specialist)] });
  const answers = await Promise.all(questions.map((question) => a.chat(question)));
  const mentioned = answers.map((answer) => questions.filter((question) => answer.includes(question)));
  expect(mentioned).toEqual(questions.map((question) => [question]));
});

contractCase('A handoff obeys its time limit', async ({ serve, agent }) => {
  const server = await serve((request) =>
    isSpecialist(request.body) ? { text: 'late answer', delayMs: 400 } : handOff(request),
  );
  const handoff = new sdk.Handoff({ agent: agent(server, specialist), timeoutSeconds: 0.05 } as any);
  const result = await outcome(agent(server, { handoffs: [handoff] }).chat('hello'));
  expect(result.status).not.toBe('waiting');
  expect(result.value ?? '').not.toContain('late answer');
  expect(mentions([result.value, result.error], 'timed out')).toBe(true);
});

contractCase('A handoff calls its callbacks', async ({ serve, agent }) => {
  const server = await serve((request) => (isSpecialist(request.body) ? { text: 'expert' } : handOff(request)));
  const calls: string[] = [];
  const handoff = new sdk.Handoff({
    agent: agent(server, specialist),
    onHandoff: () => void calls.push('start'),
    onComplete: () => void calls.push('complete'),
  } as any);
  await agent(server, { handoffs: [handoff] }).chat('hello');
  expect(calls).toEqual(['start', 'complete']);
});

contractCase('Agents that hand off in a circle are stopped', async ({ serve, agent }) => {
  const limit = 40;
  const server = await serve((request, index) => (index >= limit ? { text: 'gave up' } : handOff(request, {})));
  const second: any = agent(server, { name: 'Second' });
  const first = agent(server, { name: 'First', handoffs: [second] });
  second.attachHandoffs([first]);
  expect((await outcome(first.chat('hello'))).status).not.toBe('waiting');
  expect(server.requests.length).toBeLessThan(limit);
});

// ------------------------------------------------------------------- teams

const who = (body: any): string => body.messages[0].content.split('\n')[0];
const threeTasks = ['first', 'second', 'third'];
const crew = (agent: any, server: any) =>
  ['ANN', 'BEN', 'CAT'].map((name) => agent(server, { name, instructions: name }));

contractCase('A team in sequence passes each result on', async ({ serve, agent }) => {
  const server = await serve(({ body }) => ({ text: `${who(body)} result` }));
  const team = new sdk.AgentTeam({ agents: crew(agent, server), tasks: threeTasks, verbose: false });
  expect(await team.start()).toEqual(['ANN result', 'BEN result', 'CAT result']);
  expect(lastUserText(server.requests[1].body)).toContain('ANN result');
  expect(lastUserText(server.requests[2].body)).toContain('BEN result');
});

contractCase('A team in parallel works at the same time', async ({ serve, agent }) => {
  const server = await serve(({ body }) => ({ text: who(body), delayMs: 50 }));
  const team = new sdk.AgentTeam({ agents: crew(agent, server), tasks: threeTasks, process: 'parallel', verbose: false });
  expect(await team.start()).toEqual(['ANN', 'BEN', 'CAT']);
  expect(server.peakInFlight).toBe(3);
});

contractCase('One failure in a parallel team keeps the other results', async ({ serve, agent }) => {
  const server = await serve(({ body }) =>
    who(body) === 'BEN' ? { status: 400, error: { message: 'BEN failed' } } : { text: `${who(body)} result` },
  );
  const team = new sdk.AgentTeam({ agents: crew(agent, server), tasks: threeTasks, process: 'parallel', verbose: false });
  const { value, error } = await outcome<unknown>(team.start());
  const reported = [value, error];
  expect(['ANN result', 'BEN failed', 'CAT result'].map((text) => mentions(reported, text))).toEqual([true, true, true]);
});

/** Plays the manager: runs the first open task, stops when none is left. */
const manage = (body: any) => {
  const text = lastUserText(body);
  if (!text.includes('current status of all tasks')) return undefined;
  const open = JSON.parse(text.slice(text.indexOf('['), text.lastIndexOf(']') + 1)).find((t: any) => t.status !== 'completed');
  return JSON.stringify({ task_id: open?.task_id ?? open?.id ?? 0, agent_name: open?.agent ?? '', action: open ? 'execute' : 'stop' });
};

const managedTeam = (agent: any, server: any) => {
  // The manager has no agent of its own to take an address from.
  process.env.OPENAI_BASE_URL = server.url;
  return new sdk.AgentTeam({
    agents: crew(agent, server).slice(0, 2),
    tasks: ['first', 'second'],
    process: 'hierarchical',
    managerLlm: 'gpt-4o-mini',
    verbose: false,
  } as any);
};

contractCase('A manager hands out the tasks of a team', async ({ serve, agent }) => {
  const server = await serve(({ body }) => ({ text: manage(body) ?? `${who(body)} result` }));
  expect(await managedTeam(agent, server).start()).toEqual(['ANN result', 'BEN result']);
});

contractCase('A team says so when its manager fails', async ({ serve, agent }) => {
  const server = await serve(({ body }) =>
    manage(body) ? { status: 401, error: { message: 'manager key refused' } } : { text: `${who(body)} result` },
  );
  const { value, error } = await outcome<unknown>(managedTeam(agent, server).start());
  expect(mentions([value, error], '401') || mentions([value, error], 'manager key refused')).toBe(true);
});

contractCase('A team can stream', async () => {
  const team: any = sdk.AgentTeam.prototype;
  expect([typeof team.stream, typeof team.streamEvents]).toContain('function');
});

contractCase('A team run can be cancelled', async ({ serve, agent }) => {
  const server = await serve(() => ({ hang: true }));
  const stop = new AbortController();
  const team: any = new sdk.AgentTeam({ agents: crew(agent, server), tasks: threeTasks, verbose: false, signal: stop.signal } as any);
  const call = outcome(team.start(undefined, { signal: stop.signal }), 600);
  await server.waitForRequests(1);
  stop.abort();
  expect((await call).status).toBe('rejected');
});

// --------------------------------------------------------------- approvals

const callDelete = (request: any) =>
  request.toolMessages.length ? { text: request.toolMessages[0].content } : { tools: [{ name: 'remove', args: { file: 'x' } }] };
const remover = () => {
  const calls: string[] = [];
  return { calls, tools: [function remove(file: string) { calls.push(file); return 'removed'; }] };
};

contractCase('A tool waits for approval, denial or a later reply', async ({ serve, agent }) => {
  const server = await serve(callDelete);
  for (const answer of [true, false]) {
    const approval = new sdk.ApprovalManager();
    approval.onApprovalRequest(async () => answer);
    const { calls, tools } = remover();
    const reply = await agent(server, { approval, tools }).chat('go');
    expect({ answer, ran: calls.length }).toEqual({ answer, ran: answer ? 1 : 0 });
    expect(reply).toMatch(answer ? /^removed$/ : /denied/);
  }
  const approval = new sdk.ApprovalManager();
  approval.on('approval-request', (request: any) => {
    setTimeout(() => approval.respond({ requestId: request.requestId, approved: true, timestamp: Date.now() }), 10);
  });
  expect(await agent(server, { approval, ...remover() }).chat('go')).toBe('removed');
});

contractCase('Cancelling while a tool waits for approval rejects at once', async ({ serve, agent }) => {
  const server = await serve(callDelete);
  const approval = new sdk.ApprovalManager({ defaultTimeout: 800 });
  const stop = new AbortController();
  approval.on('approval-request', () => setTimeout(() => stop.abort(), 5));
  const result = await outcome(agent(server, { approval, ...remover() }).chat('go', undefined, stop.signal), 500);
  expect(result.status).toBe('rejected');
});

contractCase('Approval without a terminal refuses clearly', async ({ serve, agent }) => {
  const server = await serve(callDelete);
  const stdin = Object.getOwnPropertyDescriptor(process, 'stdin')!;
  // A pipe that stays open and never says anything, as under a server.
  Object.defineProperty(process, 'stdin', { value: new PassThrough(), configurable: true });
  try {
    const { calls, tools } = remover();
    const result = await outcome<unknown>(agent(server, { approval: true, tools }).chat('go'), 1000);
    expect({ status: result.status === 'waiting', ran: calls.length }).toEqual({ status: false, ran: 0 });
    expect(mentions([result.value, result.error], 'pprov')).toBe(true);
  } finally {
    Object.defineProperty(process, 'stdin', stdin);
    await sleep(0);
  }
});
