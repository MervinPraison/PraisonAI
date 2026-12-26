/** Which agent of a team, or step of a flow, is at work: the `data-task` and `data-step` parts of a `useChat` message. */
import { convertToModelMessages as aiModelMessages, readUIMessageStream, uiMessageChunkSchema, type UIMessage } from 'ai';
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { Agent, AgentFlow, AgentTeam, Loop, Parallel, Task } from '../../../src';
import { createRouteHandler } from '../../../src/ai/nextjs';
import { toUIMessageStreamResponse, type StepDataPart, type TaskDataPart } from '../../../src/ai';

type Message = UIMessage<never, { task: TaskDataPart; step: StepDataPart }>;

let server: ModelServer;
let logged: jest.SpyInstance;
beforeEach(async () => {
  server = await startModelServer(({ messages }) => ({ text: `about ${messages[messages.length - 1].content.split('\n')[0]}` }));
  logged = jest.spyOn(console, 'error').mockImplementation(() => {});
});
afterEach(async () => {
  jest.restoreAllMocks();
  await server.close();
});

const agent = (name: string, more: object = {}) =>
  new Agent({ name, instructions: name, llm: 'gpt-4o-mini', apiKey: 'dummy', baseURL: server.url, verbose: false, ...more });

/** Every chunk, after ai's own schema, and the message that ai's own reader makes of them. */
async function read(response: Response) {
  const lines = (await response.text()).split('\n\n').filter(Boolean).map((line) => line.slice('data: '.length));
  expect(lines.pop()).toBe('[DONE]');
  const chunks: any[] = lines.map((line) => JSON.parse(line));
  for (const chunk of chunks) expect(await uiMessageChunkSchema().validate!(chunk)).toMatchObject({ success: true });
  let message: Message | undefined;
  let error: unknown;
  const stream = new ReadableStream({ start(controller) { lines.forEach((line) => controller.enqueue(JSON.parse(line))); controller.close(); } });
  for await (const state of readUIMessageStream<Message>({ stream, onError: (e) => { error = e; } })) message = state;
  return { chunks, parts: message?.parts ?? [], message: message!, error };
}
const show = async (source: AsyncIterable<unknown>, options: object = { showTasks: true }) => read(toUIMessageStreamResponse(source, options));
const progress = (chunks: any[]) => chunks.filter((chunk) => chunk.type.startsWith('data-'))
  .map(({ id, data }) => [id, data.task ?? data.step, data.agent, data.status]);
const shown = (parts: any[]) => parts.filter((part) => part.type.startsWith('data-'));
const said = (parts: any[]) => parts.filter((part) => part.type === 'text').map((part) => part.text).join('|');

const lookUp = {
  tools: [{ type: 'function', function: { name: 'look', description: 'l', parameters: { type: 'object', properties: {} } } }],
  toolFunctions: { look: async () => 'clear' },
};
/** An agent with that tool calls it once. */
const callsOnce = ({ messages, body }: any) => (body.tools && !messages.some((message: any) => message.role === 'tool')
  ? { tools: [{ name: 'look', args: {} }] } : { text: 'Clear.' });

describe('a team', () => {
  const team = (process: 'sequential' | 'parallel', more: object = {}) => new AgentTeam({
    agents: [agent('Researcher'), agent('Writer')],
    tasks: [new Task({ name: 'research', description: 'Find the secret plan' }), new Task({ name: 'write', description: 'Write' })],
    process, verbose: false, ...more,
  });

  it('shows each task in a row, and one part for each at the end', async () => {
    const { chunks, parts } = await show(team('sequential').streamEvents());
    expect(progress(chunks)).toEqual([
      ['task-0', 'research', 'Researcher', 'running'], ['task-0', 'research', 'Researcher', 'completed'],
      ['task-1', 'write', 'Writer', 'running'], ['task-1', 'write', 'Writer', 'completed'],
    ]);
    expect(shown(parts)).toEqual([
      { type: 'data-task', id: 'task-0', data: { task: 'research', agent: 'Researcher', status: 'completed' } },
      { type: 'data-task', id: 'task-1', data: { task: 'write', agent: 'Writer', status: 'completed' } },
    ]);
    // What a task is asked and answers stays inside.
    expect(JSON.stringify(chunks)).not.toContain('secret plan');
    expect(said(parts)).toBe('about Write');
  });

  it('shows tasks that run at the same time', async () => {
    const { chunks, parts } = await show(team('parallel').streamEvents());
    expect(progress(chunks).slice(0, 2).map(([id, , , status]) => [id, status])).toEqual([['task-0', 'running'], ['task-1', 'running']]);
    expect(shown(parts).map((part) => part.data.status)).toEqual(['completed', 'completed']);
  });

  it('shows a task that is tried again, and one that failed without what went wrong', async () => {
    const picky = new AgentTeam({
      agents: [agent('A'), agent('B')], verbose: false,
      tasks: [
        new Task({ name: 'again', description: 'x', guardrail: () => [server.requests.length > 1, 'no'] }),
        new Task({ name: 'breaks', description: 'y', handler: () => { throw new Error('private detail'); }, onError: 'continue' }),
      ],
    });
    const { chunks } = await show(picky.streamEvents());
    expect(progress(chunks).map(([id, , , status]) => [id, status])).toEqual([
      ['task-0', 'running'], ['task-0', 'retrying'], ['task-0', 'completed'], ['task-1', 'running'], ['task-1', 'failed'],
    ]);
    expect(JSON.stringify(chunks)).not.toContain('private detail');
  });

  it('names the agent and the task of a tool call', async () => {
    server.setScript(callsOnce);
    const { parts, message } = await show(team('sequential', { agents: [agent('Researcher', lookUp), agent('Writer')] }).streamEvents());
    expect(parts.find((part) => part.type === 'tool-look')).toMatchObject({
      state: 'output-available', callProviderMetadata: { praisonai: { agent: 'Researcher', task: 'research' } },
    });
    // A page sends the message back with the next question.
    expect(JSON.stringify(await aiModelMessages([message]))).toContain('Clear.');
  });

  it('shows no agent and no task unless the server says so, in a route too', async () => {
    server.setScript(callsOnce);
    const quiet = () => team('sequential', { agents: [agent('Researcher', lookUp), agent('Writer')] });
    const ask = (config: object) => createRouteHandler({ agent: quiet() as any, streaming: 'ui-message', ...config })(
      new Request('http://localhost', { method: 'POST', body: JSON.stringify({ message: 'go' }) }));
    for (const response of [toUIMessageStreamResponse(quiet().streamEvents()), await ask({})]) {
      const { chunks } = await read(response);
      expect(chunks.map((chunk) => chunk.type)).toEqual([
        'start', 'start-step', 'tool-input-available', 'tool-output-available', 'finish-step', 'start-step',
        'text-start', 'text-delta', 'text-end', 'finish-step', 'finish',
      ]);
      expect(JSON.stringify(chunks)).not.toMatch(/Researcher|research/);
    }
    expect(progress((await read(await ask({ showTasks: true }))).chunks)).toHaveLength(4);
  });

  it('that is stopped shows its task as cancelled', async () => {
    server.setScript(() => ({ hang: true }));
    const stop = new AbortController();
    void server.waitForRequests(1).then(() => stop.abort());
    const { parts } = await show(team('sequential').streamEvents(undefined, { signal: stop.signal }));
    expect(shown(parts).map((part) => part.data.status)).toEqual(['cancelled']);
  });
});

describe('a flow', () => {
  it('shows each step, also each round of a loop and one that is skipped', async () => {
    const flow = new AgentFlow({
      variables: { cities: ['Paris', 'Rome'] },
      steps: [
        new Loop(agent('Worker'), { over: 'cities' }),
        new Task({ name: 'extra', execute: () => 'x', condition: () => false }),
      ],
    });
    const { chunks, parts } = await show(flow.streamEvents('go'));
    expect(progress(chunks)).toEqual([
      ['step-0', 'Worker', 'Worker', 'running'], ['step-0', 'Worker', 'Worker', 'completed'],
      ['step-1', 'Worker', 'Worker', 'running'], ['step-1', 'Worker', 'Worker', 'completed'],
      ['step-2', 'extra', undefined, 'running'], ['step-2', 'extra', undefined, 'skipped'],
    ]);
    expect(shown(parts)).toEqual([0, 1, 2].map((n) => ({
      type: 'data-step', id: `step-${n}`,
      data: n < 2 ? { step: 'Worker', agent: 'Worker', status: 'completed' } : { step: 'extra', status: 'skipped' },
    })));
  });

  it('shows steps that a stop or a failure cut short as cancelled', async () => {
    server.setScript(() => ({ hang: true }));
    const stop = new AbortController();
    void server.waitForRequests(2).then(() => stop.abort());
    const { parts, error } = await show(new AgentFlow({ steps: [new Parallel([agent('A'), agent('B')])] }).streamEvents('x', { signal: stop.signal }));
    expect(shown(parts).map((part) => [part.data.agent, part.data.status])).toEqual([['A', 'cancelled'], ['B', 'cancelled']]);
    expect(String(error)).toContain('An error occurred.');
    expect(logged).not.toHaveBeenCalledWith('Chat stream error:', expect.anything());
  });

  it('names the agent and the step of a tool call', async () => {
    server.setScript(callsOnce);
    const { parts } = await show(new AgentFlow({ steps: [agent('Finder', lookUp)] }).streamEvents('x'));
    expect(parts.find((part) => part.type === 'tool-look')).toMatchObject({
      callProviderMetadata: { praisonai: { agent: 'Finder', step: 'Finder' } },
    });
  });
});

it('one agent sends what it sent before', async () => {
  const { chunks } = await show(agent('Solo').streamEvents('tea'));
  expect(chunks.map((chunk) => chunk.type)).toEqual(['start', 'start-step', 'text-start', 'text-delta', 'text-delta', 'text-end', 'finish-step', 'finish']);
});
