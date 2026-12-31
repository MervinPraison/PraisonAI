/** Watching a flow: `streamEvents`, `hooks`, `getHistory`, cancelling. */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { alarm } from '../../helpers/wait';
import { Agent, AgentFlow, Include, Parallel, Repeat, Task, type FlowEvent, type WorkflowHooksConfig } from '../../../src';
import { toUIMessageStreamResponse } from '../../../src/ai/ui-message';

let server: ModelServer;
beforeEach(async () => {
  server = await startModelServer(({ messages }) => ({ text: `about ${messages[messages.length - 1].content.split('\n')[0]}` }));
});
afterEach(() => server.close());

const agent = (name: string, more: object = {}) =>
  new Agent({ name, instructions: name, llm: 'gpt-4o-mini', apiKey: 'dummy', baseURL: server.url, verbose: false, ...more });
const read = async (events: AsyncIterable<FlowEvent>) => {
  const seen: any[] = [];
  for await (const event of events) seen.push(event);
  return seen;
};
const textOf = (events: any[], step: string) =>
  events.filter((event) => event.type === 'text' && event.step === step).map((event) => event.delta).join('');

it('streams what every step says, tagged with the step and the agent', async () => {
  const flow = new AgentFlow({ steps: [agent('R'), (text: string) => text.toUpperCase(), agent('W')] });
  const events = await read(flow.streamEvents('tea'));

  expect(events[0]).toEqual({ type: 'step_start', step: 'R', stepId: 0, agent: 'R' });
  expect(textOf(events, 'R')).toBe('about tea');
  expect(textOf(events, 'W')).toBe('about ABOUT TEA');
  expect(events.filter((event) => event.type === 'step_finish').map(({ stepId, status, text }) => [stepId, status, text])).toEqual([
    [0, 'completed', 'about tea'], [1, 'completed', 'ABOUT TEA'], [2, 'completed', 'about ABOUT TEA'],
  ]);
  const last = events[events.length - 1];
  expect(last).toMatchObject({ type: 'finish', text: 'about ABOUT TEA', result: { status: 'completed' } });
  expect(last.result.results).toHaveLength(3);
  expect(server.requests.every((request) => request.stream)).toBe(true);
});

it('steps that run at the same time can be told apart, also with one name', async () => {
  const events = await read(new AgentFlow({ steps: [new Parallel([agent('A'), agent('A')])] }).streamEvents('x'));
  for (const id of [0, 1]) {
    expect(events.filter((event) => event.type === 'text' && event.stepId === id).map((event) => event.delta).join('')).toBe('about x');
  }
});

it('reports tool calls, retries, and the steps of an included flow', async () => {
  server.setScript([{ tools: [{ name: 'add', args: { a: 1 } }] }, { text: 'done' }]);
  const add = Object.assign(({ a }: { a: number }) => a + 1, { toolName: 'add' });
  let tries = 0;
  const flaky = new Task({ name: 'flaky', onError: 'retry', maxRetries: 1, execute: async () => { if (!tries++) throw new Error('busy'); return 'ok'; } });
  const inner = new AgentFlow({ name: 'inner', steps: [flaky] });
  const tools = [{ type: 'function', function: { name: 'add', parameters: { type: 'object', properties: { a: { type: 'number' } } } } }];
  const flow = new AgentFlow({ steps: [agent('T', { tools, toolFunctions: { add } }), new Include(null, inner)] });
  const events = await read(flow.streamEvents('x'));
  expect(events.find((event) => event.type === 'tool_call')).toMatchObject({ name: 'add', step: 'T', stepId: 0 });
  expect(events.filter((event) => event.step === 'flaky').map((event) => event.type)).toEqual(['step_start', 'step_retry', 'step_finish']);
  expect(events.find((event) => event.type === 'step_retry')).toMatchObject({ attempt: 1, reason: 'busy' });
});

it('ends with `error` and what was finished when a step stops the flow', async () => {
  const flow = new AgentFlow({ steps: [async () => 'one', new Task({ name: 'bad', execute: async () => { throw new Error('no'); } }), agent('W')] });
  const events = await read(flow.streamEvents('x'));
  expect(events[events.length - 1]).toMatchObject({ type: 'error', result: { status: 'failed', error: 'no' } });
  expect(events[events.length - 1].result.results.map((result: any) => result.status)).toEqual(['completed', 'failed']);
  expect(server.requests).toHaveLength(0);
});

it.each(['a signal', 'leaving the loop'])('%s stops the agent at work and every later step', async (how) => {
  server.setScript(() => ({ hang: true }));
  const later = jest.fn();
  const flow = new AgentFlow({ steps: [agent('A'), later] });
  const stop = new AbortController();
  const events: any[] = [];
  for await (const event of flow.streamEvents('x', { signal: stop.signal })) {
    events.push(event);
    if (event.type !== 'step_start') continue;
    await server.waitForRequests(1);
    if (how === 'leaving the loop') break;
    stop.abort();
  }
  await server.waitForAborts(1);
  if (how === 'a signal') expect(events[events.length - 1]).toMatchObject({ type: 'error', result: { status: 'cancelled' } });
  expect(later).not.toHaveBeenCalled();
});

it('run({ signal }) rejects, and stops an agent in a pattern', async () => {
  server.setScript(() => ({ hang: true }));
  const stop = new AbortController();
  const run = new AgentFlow({ steps: [new Parallel([agent('A'), agent('B')])] }).run('x', { signal: stop.signal });
  const ended = expect(run).rejects.toMatchObject({ code: 'CANCELLED' });
  await server.waitForRequests(2);
  stop.abort();
  await ended;
  await server.waitForAborts(2);
});

it('a run without an own signal hands the agent no signal', async () => {
  const chat = jest.fn(async (_prompt: string) => 'hi');
  await new AgentFlow({ steps: [{ name: 'own', chat }] }).run('x');
  expect(chat.mock.calls).toEqual([['x']]);
});

it('a chat page gets the answer of the flow, not what each step writes', async () => {
  const flow = new AgentFlow({ steps: [agent('R'), agent('W')] });
  const body = await toUIMessageStreamResponse(flow.streamEvents('tea')).text();
  const said = [...body.matchAll(/^data: (\{.*"text-delta".*\})$/gm)].map(([, chunk]) => JSON.parse(chunk).delta).join('');
  expect(said).toBe('about about tea');
});

describe('hooks', () => {
  const record = (seen: any[]): WorkflowHooksConfig => ({
    onWorkflowStart: (flow, input) => { seen.push(['start', flow.name, input]); },
    onWorkflowComplete: (_flow, result) => { seen.push(['complete', result.output]); },
    onWorkflowError: (_flow, error) => { seen.push(['error', error.message]); },
    onStepStart: (step, { stepIndex, totalSteps }) => { seen.push(['step', step, stepIndex, totalSteps]); },
    onStepComplete: (step, result, { previousResults }) => { seen.push(['done', step, result, previousResults]); },
    onStepError: (step, error) => { seen.push(['failed', step, error.message]); },
  });
  const step = (name: string, execute: () => any) => new Task({ name, execute });

  it('are called for the flow and each step', async () => {
    const seen: any[] = [];
    await new AgentFlow({ name: 'f', hooks: record(seen), steps: [step('a', () => 1), step('b', () => 2)] }).run('x');
    expect(seen).toEqual([
      ['start', 'f', 'x'], ['step', 'a', 0, 2], ['done', 'a', 1, {}], ['step', 'b', 1, 2], ['done', 'b', 2, { a: 1 }], ['complete', 2],
    ]);
  });

  it('hear what failed', async () => {
    const seen: any[] = [];
    await new AgentFlow({ hooks: record(seen), steps: [step('a', () => { throw new Error('no'); })] }).run('x');
    expect(seen.slice(2)).toEqual([['failed', 'a', 'no'], ['error', 'no']]);
  });

  it('that throw do not stop the flow', async () => {
    const said = jest.spyOn(console, 'error').mockImplementation(() => undefined);
    const { output } = await new AgentFlow({ hooks: { onStepStart: () => { throw new Error('hook'); } }, steps: [step('a', () => 1)] }).run('x');
    expect(output).toBe(1);
    said.mockRestore();
  });
});

describe('getHistory', () => {
  it('has every step of the last run', async () => {
    const flow = new AgentFlow({ history: true, steps: [new Repeat(async (x: string) => `${x}!`, { maxIterations: 2 }), new Task({ name: 'long', execute: () => 'x'.repeat(900) })] });
    await flow.start('first');
    await flow.start('hi');
    const history = flow.getHistory();
    expect(history.map(({ output, success }) => [output.length > 10 ? output.length : output, success])).toEqual([['hi!', true], ['hi!!', true], [500, true]]);
    expect(history[2].step).toBe('long');
    expect(new Date(history[0].timestamp).toISOString()).toBe(history[0].timestamp);
  });

  it('says why a step failed, and is empty unless it was asked for', async () => {
    const steps = () => [new Task({ name: 'bad', execute: () => { throw new Error('no'); } })];
    const flow = new AgentFlow({ history: true, steps: steps() });
    await flow.run('x');
    expect(flow.getHistory()).toMatchObject([{ step: 'bad', success: false, output: '', error: 'no' }]);
    const plain = new AgentFlow({ steps: steps() });
    await plain.run('x');
    expect(plain.getHistory()).toEqual([]);
  });
});

it.each([['planning', { planning: true }], ['autonomy', { autonomy: 'full_auto' }]])(
  'an agent with %s takes as many requests as in run()', async (_, more) => {
    server.setScript((_request, i) => ({ text: `1. Look at part ${i}\n2. Write about part ${i}` }));
    const flow = () => new AgentFlow({ steps: [agent('A', more)] });
    await flow().run('Refactor the module and add tests for each part');
    const alone = server.requests.length;
    const events = await read(flow().streamEvents('Refactor the module and add tests for each part'));
    expect(events[events.length - 1].type).toBe('finish');
    expect(server.requests.length - alone).toBe(alone);
  });

it('the time limit of a step stops the request at work, and not the run', async () => {
  server.setScript(({ messages }) => (messages[messages.length - 1].content === 'x' ? { hang: true } : { text: 'later' }));
  const slow = agent('Slow');
  const step = new Task({ name: 'slow', timeout: 100, onError: 'skip', execute: (input, context) => new AgentFlow({ steps: [slow] }).run(input, { signal: context.signal }) });
  const named = new AgentFlow({ steps: [step, (_input: string) => 'go', agent('W')] });
  const time = alarm(100);
  const run = named.run('x');
  await server.waitForRequests(1);
  await time.ring();
  time.restore();
  const { output, results } = await run;
  await server.waitForAborts(1);
  expect(results.map(({ status }) => status)).toEqual(['skipped', 'completed', 'completed']);
  expect(results[0].error?.message).toBe('Step slow timed out after 100ms');
  expect(output).toBe('later');
});
