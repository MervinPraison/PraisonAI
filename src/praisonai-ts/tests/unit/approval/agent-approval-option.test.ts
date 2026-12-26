/**
 * `new Agent({ approval })`: which gate answers, and what happens when nobody can.
 *
 * Runs the real loop against a local HTTP model server, because the faults were
 * in the hook-up between the agent, the global manager and the prompt.
 */
import * as http from 'http';
import type { AddressInfo } from 'net';
import { PassThrough } from 'stream';

jest.unmock('openai');

import { Agent } from '../../../src/agent/simple';
import {
  ApprovalManager,
  createCLIApprovalPrompt,
  getApprovalManager,
  setApprovalManager,
} from '../../../src/ai/tool-approval';
import { AutoApproveBackend, CallbackBackend, setApprovalBackend } from '../../../src/approval/backends';

/** First request asks for the `wipe` tool; any request that carries a tool result gets "done". */
async function startServer() {
  const bodies: any[] = [];
  const server = http.createServer((req, res) => {
    let raw = '';
    req.on('data', (part) => { raw += part; });
    req.on('end', () => {
      const body = JSON.parse(raw);
      bodies.push(body);
      const answered = body.messages.some((m: any) => m.role === 'tool');
      const message = answered
        ? { role: 'assistant', content: 'done' }
        : {
            role: 'assistant',
            content: null,
            tool_calls: [{ id: 'call_1', type: 'function', function: { name: 'wipe', arguments: '{"path":"/tmp/x"}' } }],
          };
      res.setHeader('content-type', 'application/json');
      res.end(JSON.stringify({ id: 'x', object: 'chat.completion', choices: [{ index: 0, message, finish_reason: 'stop' }] }));
    });
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  return {
    url: `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1`,
    toolResult: () => bodies[bodies.length - 1].messages.find((m: any) => m.role === 'tool')?.content,
    close: () => new Promise<void>((resolve) => { server.closeAllConnections(); server.close(() => resolve()); }),
  };
}

describe('Agent approval option', () => {
  let server: Awaited<ReturnType<typeof startServer>>;
  const ran: string[] = [];
  const terminal = Object.getOwnPropertyDescriptor(process.stdin, 'isTTY');
  let stdout: jest.SpyInstance;
  let warn: jest.SpyInstance;

  const agentWith = (extra: Record<string, unknown>) => new Agent({
    instructions: 'x',
    apiKey: 'test',
    baseURL: server.url,
    stream: false,
    verbose: false,
    tools: [{ type: 'function', function: { name: 'wipe', parameters: { type: 'object', properties: { path: { type: 'string' } } } } }],
    toolFunctions: { wipe: ({ path }: any) => { ran.push(path); return 'wiped'; } },
    ...extra,
  } as any);

  beforeEach(async () => {
    server = await startServer();
    ran.length = 0;
    setApprovalManager(new ApprovalManager());
    Object.defineProperty(process.stdin, 'isTTY', { value: undefined, configurable: true });
    stdout = jest.spyOn(process.stdout, 'write').mockReturnValue(true);
    warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
  });
  afterEach(async () => {
    stdout.mockRestore();
    warn.mockRestore();
    if (terminal) Object.defineProperty(process.stdin, 'isTTY', terminal);
    else delete (process.stdin as any).isTTY;
    setApprovalManager(new ApprovalManager());
    await server.close();
  });

  it('approval: true is answered by the backend set globally, with no prompt', async () => {
    setApprovalBackend(new AutoApproveBackend());
    await expect(agentWith({ approval: true }).chat('go')).resolves.toBe('done');
    expect(ran).toEqual(['/tmp/x']);
    expect(stdout).not.toHaveBeenCalled();
  });

  it('a backend set after the agent was made is used too, and its refusal is final', async () => {
    const agent = agentWith({ approval: true });
    const asked: unknown[] = [];
    setApprovalBackend(new CallbackBackend((name, args) => { asked.push([name, args]); return false; }));
    await agent.chat('go');
    expect(asked).toEqual([['wipe', { path: '/tmp/x' }]]);
    expect(ran).toEqual([]);
    expect(server.toolResult()).toMatch(/denied by the approval gate/);
  });

  it('autonomy uses the backend as well', async () => {
    setApprovalBackend(new AutoApproveBackend());
    await agentWith({ autonomy: 'suggest' }).chat('go');
    expect(ran).toEqual(['/tmp/x']);
  });

  it.each([{ approval: true }, { autonomy: 'suggest' }])('%j refuses at once when there is no terminal', async (option) => {
    const started = Date.now();
    await expect(agentWith(option).chat('go')).resolves.toBe('done');
    expect(Date.now() - started).toBeLessThan(1000);
    expect(ran).toEqual([]);
    expect(server.toolResult()).toMatch(/denied by the approval gate/);
    expect(stdout).not.toHaveBeenCalled();
  });

  it('a function is no backend: that is an error, not a silent refusal of every tool', async () => {
    const answer = createCLIApprovalPrompt({ input: new PassThrough() });
    expect(() => setApprovalBackend(answer as any)).toThrow(/CallbackBackend.*onApprovalRequest/);
    expect(getApprovalManager().hasBackend).toBe(false);
    setApprovalBackend(undefined as any);
    expect(getApprovalManager().hasBackend).toBe(false);
  });

  it('removing the backend goes back to the prompt rule', async () => {
    setApprovalBackend(new AutoApproveBackend());
    setApprovalBackend(null);
    await agentWith({ approval: true }).chat('go');
    expect(ran).toEqual([]);
  });

  it.each(['auto', 'read_only', 'true', 1, {}, [], new AutoApproveBackend()])('rejects approval: %p', (approval) => {
    expect(() => agentWith({ approval })).toThrow(/approval.*true, false or an ApprovalManager/);
  });

  it.each([undefined, null, false])('approval: %p leaves tools ungated', async (approval) => {
    await agentWith({ approval }).chat('go');
    expect(ran).toEqual(['/tmp/x']);
  });

  it('accepts a manager from another copy of the package', async () => {
    const real = new ApprovalManager();
    real.onApprovalRequest(async () => false);
    const foreign = {
      requestApproval: (o: any) => real.requestApproval(o),
      onApprovalRequest: (h: any) => real.onApprovalRequest(h),
      addAutoApprove: () => undefined,
      addAutoDeny: () => undefined,
    };
    await agentWith({ approval: foreign }).chat('go');
    expect(ran).toEqual([]);
  });

  it.each(['waiting for respond()', 'waiting in a handler'])('cancelling stops the run while %s', async (mode) => {
    const manager = new ApprovalManager();
    const controller = new AbortController();
    const asked = new Promise<void>((resolve) => {
      if (mode.includes('handler')) manager.onApprovalRequest(() => { resolve(); return new Promise<boolean>(() => undefined); });
      else manager.on('approval-request', () => resolve());
    });
    const run = agentWith({ approval: manager }).chat('go', undefined, controller.signal);
    const outcome = expect(run).rejects.toMatchObject({ code: 'CANCELLED', cause: new Error('stop now') });
    await asked;
    controller.abort(new Error('stop now'));
    await outcome;
    expect(ran).toEqual([]);
    expect(manager.getPendingRequests()).toEqual([]);
  });
});

describe('a run cancelled while its approval is being decided', () => {
  it('is denied when the rule that approves it has cancelled it', async () => {
    const manager = new ApprovalManager();
    const controller = new AbortController();
    manager.addAutoApprove('wipe', () => { controller.abort(); return true; });
    await expect(manager.requestApproval({ toolName: 'wipe', input: {}, signal: controller.signal })).resolves.toBe(false);
  });

  it.each(['a rule', 'a handler'])('is denied at once when %s cancels it', async (which) => {
    const manager = new ApprovalManager({ defaultTimeout: 200 });
    const controller = new AbortController();
    const asked = jest.fn();
    manager.on('approval-request', asked);
    if (which === 'a rule') {
      manager.addAutoApprove('wipe', () => { controller.abort(); return false; });
    } else {
      manager.onApprovalRequest(() => { controller.abort(); return new Promise<boolean>(() => undefined); });
    }
    const request = manager.requestApproval({ toolName: 'wipe', input: {}, signal: controller.signal });
    const waited = new Promise((resolve) => { setTimeout(resolve, 100, 'still waiting').unref(); });
    await expect(Promise.race([request, waited])).resolves.toBe(false);
    expect(asked).not.toHaveBeenCalled();
  });
});

describe('createCLIApprovalPrompt', () => {
  const request = { requestId: 'r', toolInvocationId: 't', toolName: 'wipe', input: {}, timestamp: 0 };
  let log: jest.SpyInstance;
  beforeEach(() => { log = jest.spyOn(console, 'log').mockImplementation(() => undefined); });
  afterEach(() => log.mockRestore());

  it('reads an input stream that was passed explicitly', async () => {
    const input = new PassThrough();
    const prompt = createCLIApprovalPrompt({ input, output: new PassThrough() });
    const answer = prompt(request);
    input.write('y\n');
    await expect(answer).resolves.toBe(true);
  });

  it('refuses when the input ends without an answer', async () => {
    const input = new PassThrough();
    const answer = createCLIApprovalPrompt({ input, output: new PassThrough() })(request);
    input.end();
    await expect(answer).resolves.toBe(false);
  });
});
