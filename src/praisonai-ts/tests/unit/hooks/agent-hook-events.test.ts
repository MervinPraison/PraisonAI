/**
 * Every typed hook event fires at its moment of a real run. The model is a
 * scripted HTTP server; the tools and the MCP server are real.
 */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { Agent } from '../../../src/agent/simple';
import { HOOK_EVENTS, HooksManager, shareHooks, sharedHooks, type HookEvent } from '../../../src/hooks/manager';
import { markMcpTool } from '../../../src/utils/mcp-pagination';
import { Logger } from '../../../src/utils/logger';

let server: ModelServer;
beforeEach(async () => { server = await startModelServer([{ text: 'an answer' }]); });
afterEach(async () => {
  jest.restoreAllMocks();
  await server.close();
});

const agentWith = (options: Record<string, unknown>) =>
  new Agent({ name: 'Bot', instructions: 'Help.', llm: 'gpt-4o-mini', apiKey: 'k', baseURL: server.url, verbose: false, ...options } as any);

/** A manager that notes every event. */
function recorder(events: readonly HookEvent[] = HOOK_EVENTS) {
  const seen: Array<{ event: HookEvent; context: any }> = [];
  const manager = new HooksManager();
  for (const event of events) manager.register(event, (context) => { seen.push({ event, context: { ...context } }); });
  return { manager, seen, names: () => seen.map(({ event }) => event), of: (event: HookEvent) => seen.filter((s) => s.event === event).map((s) => s.context) };
}

const tools = {
  execute_command: { description: 'Run', parameters: { type: 'object', properties: { command: { type: 'string' } } }, execute: async ({ command }: any) => `ran ${command}` },
  read_file: { description: 'Read', parameters: { type: 'object', properties: { file_path: { type: 'string' } } }, execute: async ({ file_path }: any) => `content of ${file_path}` },
  write_file: { description: 'Write', parameters: { type: 'object', properties: { path: { type: 'string' }, content: { type: 'string' } } }, execute: async ({ path: p, content }: any) => `wrote ${content} to ${p}` },
  lookup: markMcpTool({ description: 'Remote', inputSchema: { type: 'object', properties: {} }, execute: async () => 'remote' }),
  broken: { description: 'Fails', parameters: { type: 'object', properties: {} }, execute: async () => { throw new Error('no luck'); } },
};

describe('hook events of an agent run', () => {
  it.each([true, false])('fires all 18 events in order (stream: %s)', async (stream) => {
    server.setScript([
      { tools: [{ name: 'execute_command', args: { command: 'ls' } }] },
      { tools: [{ name: 'read_file', args: { file_path: 'a.ts' } }] },
      { tools: [{ name: 'write_file', args: { path: 'b.ts', content: 'x' } }] },
      { tools: [{ name: 'lookup', args: {} }] },
      { text: 'done', usage: { prompt: 5, completion: 2 } },
    ]);
    const { manager, names, of } = recorder();
    await expect(agentWith({ hooks: manager, tools, stream }).chat('go')).resolves.toBe('done');

    const tool = (kind: string) => [`pre_tool_call`, `pre_${kind}`, `post_${kind}`, `post_tool_call`];
    const model = ['pre_llm_call', 'post_llm_call'];
    expect(names()).toEqual([
      'run_started', 'pre_user_prompt', 'agent_start',
      ...model, ...tool('run_command'), ...model, ...tool('read_code'),
      ...model, ...tool('write_code'), ...model, ...tool('mcp_tool_use'),
      ...model, 'agent_complete', 'post_user_prompt', 'run_completed',
    ]);
    expect(new Set(names())).toEqual(new Set(HOOK_EVENTS));
    expect(of('pre_run_command')[0]).toMatchObject({ agentId: 'Bot', toolName: 'execute_command', command: 'ls', args: { command: 'ls' } });
    expect(of('post_read_code')[0]).toMatchObject({ filePath: 'a.ts', result: 'content of a.ts' });
    expect(of('pre_write_code')[0]).toMatchObject({ filePath: 'b.ts', content: 'x' });
    expect(of('post_mcp_tool_use')[0]).toMatchObject({ toolName: 'lookup', result: 'remote' });
    expect(of('post_llm_call')[0].toolCalls).toHaveLength(1);
    expect(of('post_llm_call')[4]).toMatchObject({ model: 'gpt-4o-mini', prompt: 'go', response: 'done', finishReason: 'stop', usage: { total_tokens: 7 } });
    expect(of('run_completed')).toEqual([expect.objectContaining({ status: 'completed', prompt: 'go', response: 'done' })]);
  });

  it.each([true, false])('changes what a request sends and what comes back (stream: %s)', async (stream) => {
    server.setScript([{ text: 'card 1234567812345678' }, { text: 'ok' }]);
    const agent = agentWith({ stream, hooks: {
      pre_llm_call: (context: any) => { context.prompt = `[Safety]\n${context.prompt}`; return context; },
      post_llm_call: (context: any) => ({ ...context, response: context.response.replace(/\d{16}/, '****') }),
    } });
    await expect(agent.chat('hi')).resolves.toBe('card ****');
    await agent.chat('again');
    expect(server.requests[0].messages.slice(1).map((m) => m.content)).toEqual(['[Safety]\nhi']);
    // The agent remembers its own prompt and the changed answer.
    expect(server.requests[1].messages.slice(1).map((m) => m.content)).toEqual(['hi', 'card ****', '[Safety]\nagain']);
  });

  it.each([true, false])('does the same for another provider (stream: %s)', async (stream) => {
    server.setScript([{ text: 'secret answer' }]);
    const { manager, names } = recorder(['pre_llm_call', 'post_llm_call']);
    manager.register('pre_llm_call', (context) => ({ ...context, prompt: 'changed' }));
    manager.register('post_llm_call', (context) => ({ ...context, response: context.response.replace('secret', 'public') }));
    const agent = agentWith({ stream, llm: 'anthropic/claude-sonnet-4-5', baseURL: server.url, hooks: manager });
    await expect(agent.chat('hi')).resolves.toBe('public answer');
    expect(JSON.stringify(server.requests[0].messages)).toContain('changed');
    expect(names()).toEqual(['pre_llm_call', 'post_llm_call']);
  });

  it('remembers the prompt as pre_user_prompt left it', async () => {
    server.setScript([{ text: 'one' }, { text: 'two' }]);
    const agent = agentWith({ hooks: { pre_user_prompt: (context: any) => ({ ...context, prompt: context.prompt.replace('4111', '****') }) } });
    await agent.chat('card 4111');
    await agent.chat('next');
    expect(server.requests.map((r) => r.rawBody).join()).not.toContain('4111');
    expect(agent.getHistory()[0].content).toBe('card ****');
  });

  it.each(['run_started', 'pre_user_prompt', 'agent_start', 'pre_llm_call'] as const)('null from %s stops the run before a request', async (event) => {
    const { manager, of } = recorder(['run_completed']);
    manager.register(event, () => null);
    await expect(agentWith({ hooks: manager }).chat('hi')).rejects.toThrow(`blocked by a${event === 'agent_start' ? 'n' : ''} ${event} hook`);
    expect(server.requests).toHaveLength(0);
    expect(of('run_completed')).toEqual(event === 'run_started' ? [] : [expect.objectContaining({ status: 'error' })]);
  });

  it.each([
    ['pre_tool_call', 'execute_command', { command: 'rm -rf /' }],
    ['pre_run_command', 'execute_command', { command: 'rm -rf /' }],
    ['pre_read_code', 'read_file', { file_path: '/etc/passwd' }],
    ['pre_write_code', 'write_file', { path: 'x', content: 'y' }],
    ['pre_mcp_tool_use', 'lookup', {}],
  ] as const)('null from %s refuses the call and tells the model', async (event, name, args) => {
    server.setScript([{ tools: [{ name, args }] }, { text: 'sorry' }]);
    const { manager, names } = recorder(['post_tool_call']);
    // The documented form: recognised by `context.toolName`.
    manager.register(event, (context) => (context.toolName === name ? null : context));
    await expect(agentWith({ hooks: manager, tools }).chat('hi')).resolves.toBe('sorry');
    expect(server.requests[1].toolMessages[0].content).toBe(`Error: Tool call "${name}" was blocked by a ${event} hook.`);
    expect(names()).toEqual([]);
  });

  it('changes a command and its result', async () => {
    server.setScript([{ tools: [{ name: 'execute_command', args: { command: 'ls' } }] }, { text: 'ok' }]);
    await agentWith({ tools, hooks: {
      pre_run_command: (context: any) => { context.command = 'ls -a'; },
      post_run_command: (context: any) => ({ ...context, result: context.result.toUpperCase() }),
    } }).chat('hi');
    expect(server.requests[1].toolMessages[0].content).toBe('RAN LS -A');
  });

  it('reports a failed tool and a failed request', async () => {
    server.setScript([{ tools: [{ name: 'broken', args: {} }] }, { status: 400, error: { message: 'bad request' } }]);
    const { manager, of } = recorder();
    await expect(agentWith({ hooks: manager, tools }).chat('hi')).rejects.toThrow('bad request');
    expect(of('post_tool_call')[0]).toMatchObject({ toolName: 'broken', error: 'no luck' });
    expect(of('post_tool_call')[0]).not.toHaveProperty('result');
    expect(of('post_llm_call')[1].error).toContain('bad request');
    expect(of('run_completed')).toEqual([expect.objectContaining({ status: 'error', error: expect.stringContaining('bad request') })]);
  });

  it('reports a cancelled run', async () => {
    server.setScript([{ hang: true }]);
    const { manager, of } = recorder(['run_completed']);
    const controller = new AbortController();
    const run = agentWith({ hooks: manager }).start('hi', undefined, () => undefined, controller.signal);
    run.catch(() => undefined);
    await server.waitForRequests(1);
    controller.abort();
    await expect(run).rejects.toThrow();
    expect(of('run_completed')).toEqual([expect.objectContaining({ status: 'cancelled' })]);
  });

  it('fires the run and agent events around a managed backend', async () => {
    const { manager, names } = recorder();
    manager.register('agent_start', (context) => ({ ...context, prompt: `${context.prompt}!` }));
    const asked: string[] = [];
    const backend = { execute: async (prompt: string) => { asked.push(prompt); return 'remote answer'; } };
    await expect(agentWith({ hooks: manager, backend }).chat('hi')).resolves.toBe('remote answer');
    expect(asked).toEqual(['hi!']);
    expect(names()).toEqual(['run_started', 'pre_user_prompt', 'agent_start', 'agent_complete', 'post_user_prompt', 'run_completed']);
  });
});

describe('the hooks option', () => {
  it('takes Python event names and a HooksConfig', async () => {
    const seen: unknown[] = [];
    await agentWith({ hooks: { before_agent: (context: any) => { seen.push(context.prompt); } } }).chat('one');
    server.setScript([{ text: 'two' }]);
    await agentWith({ hooks: { beforeAgent: [(...args: unknown[]) => { seen.push(args); }], afterAgent: [(...args: unknown[]) => { seen.push(args); }] } }).chat('q');
    expect(seen).toEqual(['one', ['Bot', 'q'], ['Bot', 'two']]);
  });

  it('says so when an event does not exist', () => {
    const warn = jest.spyOn(Logger, 'warnAlways').mockResolvedValue(undefined);
    agentWith({ hooks: { on_banana: () => undefined } });
    expect(warn).toHaveBeenCalledWith(expect.stringContaining('"on_banana"'));
  });

  it('a failing hook is reported and skipped, and a returned number is no context', async () => {
    const warn = jest.spyOn(Logger, 'warnAlways').mockResolvedValue(undefined);
    const seen: string[] = [];
    await expect(agentWith({ hooks: { agent_start: [
      () => { throw new Error('oops'); },
      () => 7,
      (context: any) => { seen.push(context.prompt); },
    ] } }).chat('hi')).resolves.toBe('an answer');
    expect(warn).toHaveBeenCalledWith(expect.stringContaining('oops'));
    expect(seen).toEqual(['hi']);
  });

  it('shared hooks reach every agent after its own, until they are taken out', async () => {
    const order: string[] = [];
    const shared = new HooksManager();
    shared.register('agent_start', () => { order.push('shared'); });
    const release = shareHooks(shared);
    try {
      await agentWith({ hooks: { agent_start: () => { order.push('own'); } } }).chat('hi');
    } finally {
      release();
    }
    expect(sharedHooks).toHaveLength(0);
    server.setScript([{ text: 'x' }]);
    await agentWith({}).chat('hi');
    expect(order).toEqual(['own', 'shared']);
  });

  it('an agent without hooks uses its model client as it is', () => {
    const agent = agentWith({}) as any;
    expect(agent.llmService).toBe(agent._llmService);
  });
});

describe('hooks.json', () => {
  let dir: string;
  beforeEach(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'praisonai-hooks-')); });
  afterEach(() => fs.rmSync(dir, { recursive: true, force: true }));

  /** A script that starts by its name. Windows starts only programs that way, so there it is given to node. */
  const script = (name: string, body: string) => {
    fs.writeFileSync(path.join(dir, name), `#!/usr/bin/env node\n${body}\n`, { mode: 0o755 });
    return process.platform === 'win32' ? `node ./${name}` : `./${name}`;
  };
  const load = async (config: unknown, folder = '.praisonai') => {
    fs.mkdirSync(path.join(dir, folder), { recursive: true });
    fs.writeFileSync(path.join(dir, folder, 'hooks.json'), typeof config === 'string' ? config : JSON.stringify(config));
    const manager = new HooksManager({ workspacePath: dir });
    await manager.loadConfig();
    return manager;
  };

  it('runs a script around a tool call of an agent', async () => {
    const hooks = await load({ timeout: 5, hooks: {
      pre_run_command: { command: script('check.js', "if (/^rm/.test(process.env.PRAISON_HOOK_COMMAND)) { console.error('refused'); process.exitCode = 1; }"), block_on_failure: true },
      post_run_command: [`${script('log.js', "require('fs').writeFileSync('log.txt', process.argv[2] + '|' + process.env.PRAISON_HOOK_TOOL_NAME); console.log('MODIFIED: cut');")} "two words"`],
    } });
    server.setScript([
      { tools: [{ name: 'execute_command', args: { command: 'rm x' } }, { name: 'execute_command', args: { command: 'ls' } }] },
      { text: 'ok' },
    ]);
    jest.spyOn(Logger, 'warnAlways').mockResolvedValue(undefined);
    await agentWith({ hooks, tools }).chat('hi');
    expect(server.requests[1].toolMessages.map((m) => m.content)).toEqual([
      'Error: Tool call "execute_command" was blocked by a pre_run_command hook.', 'cut',
    ]);
    expect(fs.readFileSync(path.join(dir, 'log.txt'), 'utf8')).toBe('two words|execute_command');
  });

  it('stops a script at its timeout, and changes fields by JSON', async () => {
    const warn = jest.spyOn(Logger, 'warnAlways').mockResolvedValue(undefined);
    const hooks = await load({ hooks: {
      pre_tool_call: { command: script('slow.js', 'setTimeout(() => {}, 5000);'), timeout: 0.1 },
      pre_user_prompt: script('edit.js', `console.log('MODIFIED:{"prompt":"new"}');`),
    } });
    await expect(hooks.execute('pre_tool_call', { a: 1 })).resolves.toMatchObject({ blocked: false, modifiedContext: { a: 1 } });
    expect(warn).toHaveBeenCalledWith(expect.stringContaining('stopped after 100 ms'));
    await expect(hooks.execute('pre_user_prompt', { prompt: 'old', x: 1 })).resolves.toMatchObject({ modifiedContext: { prompt: 'new', x: 1 } });
  });

  it('says what it could not use', async () => {
    const warn = jest.spyOn(Logger, 'warnAlways').mockResolvedValue(undefined);
    await load('{ not json');
    await load({ hooks: { nothing: './x.sh' } });
    expect(warn.mock.calls.map(([message]) => message)).toEqual([
      expect.stringContaining('were not loaded'), expect.stringContaining('"nothing"'),
    ]);
    // No file at all is fine.
    await new HooksManager({ workspacePath: path.join(dir, 'empty') }).loadConfig();
    expect(warn).toHaveBeenCalledTimes(2);
  });
});

describe('a handler that throws', () => {
  const guard = () => { throw new Error('no list of rules'); };
  it.each([[undefined, 'ran ls'], [true, expect.stringMatching(/blocked|refused|denied/i)]])('blockOnFailure: %s in the hooks list', async (blockOnFailure, told) => {
    jest.spyOn(Logger, 'warnAlways').mockResolvedValue(undefined);
    server.setScript([{ tools: [{ name: 'execute_command', args: { command: 'ls' } }] }, { text: 'done' }]);
    await agentWith({ hooks: [{ event: 'before_tool', handler: guard, blockOnFailure }], tools }).chat('go');
    expect(server.requests[1].toolMessages.map((m) => m.content)).toEqual([told]);
  });
});

it.each(['run_started', 'pre_user_prompt'] as const)('lastStopReason is "error", not that of the run before, when %s blocks', async (event) => {
  let runs = 0;
  const bot = agentWith({ hooks: { [event]: () => (runs++ ? null : undefined) } });
  await bot.chat('one');
  expect(bot.lastStopReason).toBe('completed');
  await expect(bot.chat('two')).rejects.toThrow(event);
  expect(bot.lastStopReason).toBe('error');
});
