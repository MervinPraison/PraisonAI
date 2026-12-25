import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { PassThrough } from 'stream';
import { Agent } from '../../../src/agent/simple';
import { tool } from '../../../src/tools/decorator';
import {
  ApprovalManager, createCLIApprovalPrompt, setApprovalManager, ToolApprovalDeniedError, withApproval,
} from '../../../src/ai/tool-approval';

/** `approval: true` on a tool, in a process where nobody can answer. */
describe('a tool that needs approval when nothing can give it', () => {
  let server: ModelServer | undefined;
  const wasTTY = process.stdin.isTTY;
  const ran: string[] = [];
  const wipe = () => tool({
    name: 'wipe', description: 'Wipe the disk', approval: true,
    parameters: { type: 'object', properties: {} },
    execute: async () => { ran.push('wipe'); return 'wiped'; },
  });
  /** Settles within 150 ms, or says that it did not. */
  const soon = <T>(work: Promise<T>) =>
    Promise.race([work, new Promise<'still waiting'>((r) => setTimeout(() => r('still waiting'), 150))]);

  beforeEach(() => {
    ran.length = 0;
    process.stdin.isTTY = false as never;
    setApprovalManager(new ApprovalManager());
    jest.spyOn(console, 'warn').mockImplementation(() => undefined);
  });
  afterEach(async () => {
    process.stdin.isTTY = wasTTY;
    setApprovalManager(new ApprovalManager());
    jest.restoreAllMocks();
    await server?.close();
    server = undefined;
  });

  it('is refused at once, and the model is told', async () => {
    server = await startModelServer([{ tools: [{ name: 'wipe', args: {} }] }, { text: 'I could not.' }]);
    const agent = new Agent({ instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, tools: [wipe()], verbose: false });
    const answer = await agent.start('wipe it');
    expect(answer).toBe('I could not.');
    expect(server.requests[1].toolMessages[0].content).toMatch(/denied/i);
    expect(ran).toEqual([]);
  }, 3000);

  it('is refused at once when it is run directly or through withApproval', async () => {
    await expect(soon(wipe().run({}))).rejects.toBeInstanceOf(ToolApprovalDeniedError);
    const guarded = withApproval({ name: 'wipe', needsApproval: true, execute: async () => 'wiped' });
    await expect(soon(guarded({}))).rejects.toBeInstanceOf(ToolApprovalDeniedError);
  });

  it('still waits for a listener, a handler or a manager of its own', async () => {
    const manager = new ApprovalManager();
    setApprovalManager(manager);
    manager.on('approval-request', (request) => setTimeout(() =>
      manager.respond({ requestId: request.requestId, approved: true, timestamp: Date.now() }), 5));
    await expect(soon(wipe().run({}))).resolves.toBe('wiped');

    const own = new ApprovalManager();
    const guarded = withApproval({ name: 'wipe', needsApproval: true, execute: async () => 'done', approvalManager: own });
    const work = guarded({});
    await new Promise((r) => setTimeout(r, 5));
    own.respond({ requestId: own.getPendingRequests()[0].requestId, approved: true, timestamp: Date.now() });
    await expect(work).resolves.toBe('done');
  });

  it('stops waiting when the run is cancelled', async () => {
    const manager = new ApprovalManager();
    setApprovalManager(manager);
    manager.on('approval-request', () => undefined);
    const stop = new AbortController();
    const work = wipe().run({}, { signal: stop.signal });
    setTimeout(() => stop.abort(), 5);
    await expect(soon(work)).rejects.toBeInstanceOf(ToolApprovalDeniedError);
  });

  it('asks one question at a time, so one answer never approves two calls', async () => {
    jest.spyOn(console, 'log').mockImplementation(() => undefined);
    const input = new PassThrough();
    const ask = createCLIApprovalPrompt({ input, output: new PassThrough() });
    const request = { requestId: 'r', toolInvocationId: 't', toolName: 'wipe', input: {}, timestamp: 0 };
    const first = ask(request);
    const second = ask(request);
    await new Promise((r) => setTimeout(r, 5));
    input.write('y\n');
    await expect(first).resolves.toBe(true);
    await expect(soon(second)).resolves.toBe('still waiting');
    input.write('n\n');
    await expect(second).resolves.toBe(false);
  });
});
