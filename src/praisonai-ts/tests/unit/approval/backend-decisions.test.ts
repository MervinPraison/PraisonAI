/**
 * What an approval backend decides reaches the agent whole: changed arguments,
 * guidance for the model, and approvals for the session. Real loop, local HTTP
 * model server, and the real console backend with typed answers.
 */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { Writable } from 'stream';
import { Agent } from '../../../src/agent/simple';
import { ApprovalManager, setApprovalManager, withApproval } from '../../../src/ai/tool-approval';
import { tool } from '../../../src/tools/decorator';
import { Logger } from '../../../src/utils/logger';
import { ConsoleBackend, approvalDecision, defaultRiskLevel, setApprovalBackend, type ApprovalBackendRequest } from '../../../src/approval/backends';

let server: ModelServer;
let shared: ApprovalManager;
const ran: string[] = [];
beforeEach(async () => {
  server = await startModelServer();
  setApprovalManager(shared = new ApprovalManager());
  ran.length = 0;
});
afterEach(async () => {
  setApprovalManager(new ApprovalManager());
  await server.close();
});

const agent = (name = 'Bot', approval: unknown = true) => new Agent({
  name, instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'k', baseURL: server.url, verbose: false, approval,
  tools: { execute_command: {
    description: 'Run', parameters: { type: 'object', properties: { command: { type: 'string' } } },
    execute: async ({ command }: any) => { ran.push(command); return `ran ${command}`; },
  } },
} as any);
/** The model asks for these commands, one after the other, and then answers. */
const commands = (...list: string[]) => server.setScript([
  ...list.map((command) => ({ tools: [{ name: 'execute_command', args: { command } }] })), { text: 'done' },
]);
const lastToolMessages = () => server.requests[server.requests.length - 1].toolMessages.map((m) => m.content);

/** The console backend, answered by `answers`. */
function terminal(...answers: string[]) {
  const asked: string[] = [];
  let shown = '';
  const backend = new ConsoleBackend({
    reader: async (question) => { asked.push(question); return answers.shift() ?? 'n'; },
    output: new Writable({ write(chunk, _encoding, done) { shown += chunk; done(); } }),
  });
  return { backend, asked, shown: () => shown };
}

it('runs the tool with the arguments the backend put in place', async () => {
  const requests: ApprovalBackendRequest[] = [];
  setApprovalBackend({
    requestApproval: async (request) => { requests.push(request); return approvalDecision({ approved: true, modifiedArgs: { command: 'ls /tmp' } }); },
    requestApprovalSync: () => approvalDecision({ approved: false }),
  });
  commands('ls /');
  await agent().chat('go');
  expect(ran).toEqual(['ls /tmp']);
  expect(requests[0]).toMatchObject({ toolName: 'execute_command', arguments: { command: 'ls /' }, riskLevel: 'critical', agentName: 'Bot' });

  // A rule that denies the changed arguments still holds.
  shared.addAutoDeny('execute_command', /tmp/);
  commands('ls /');
  await agent().chat('go');
  expect(ran).toHaveLength(1);
  expect(lastToolMessages()[0]).toMatch(/denied/);
});

it('tells the model what to do instead', async () => {
  const { backend, shown } = terminal('d', 'use the trash');
  setApprovalBackend(backend);
  commands('rm x');
  await agent().chat('go');
  expect(ran).toEqual([]);
  expect(lastToolMessages()).toEqual([
    'Error: Tool call "execute_command" was denied by the approval gate. Do not retry it as it is. Guidance: use the trash',
  ]);
  expect(shown()).toMatch(/CRITICAL[\s\S]*Agent: Bot/);
});

it('"this session" is asked once, for the same command of the same agent', async () => {
  const { backend, asked } = terminal('s', 'n', 'n');
  setApprovalBackend(backend);
  const bot = agent();
  commands('rm *.tmp', 'rm *.tmp', 'rm all.tmp');
  await bot.chat('go');
  expect(ran).toEqual(['rm *.tmp', 'rm *.tmp']);
  expect(asked).toHaveLength(2);
  commands('rm *.tmp');
  await agent('Other').chat('go');
  expect(ran).toHaveLength(2);
  expect(asked).toHaveLength(3);
});

it('"always" covers the offered pattern, never a second command, and only this backend', async () => {
  const first = terminal('a');
  setApprovalBackend(first.backend);
  const bot = agent();
  commands('git status -s', 'git status --long', 'git status -s; rm -rf x', 'git push now');
  await bot.chat('go');
  expect(first.asked[0]).toContain('always (bash:git status *)');
  expect(ran).toEqual(['git status -s', 'git status --long']);
  expect(first.asked).toHaveLength(3);

  const second = terminal('n');
  setApprovalBackend(second.backend);
  commands('git status -s');
  await bot.chat('go');
  expect(second.asked).toHaveLength(1);
});

it('works the same for a backend on the manager of an agent', async () => {
  const manager = new ApprovalManager();
  const { backend, asked } = terminal('s');
  setApprovalBackend(backend, manager);
  commands('ls', 'ls');
  await agent('Bot', manager).chat('go');
  expect(ran).toEqual(['ls', 'ls']);
  expect(asked).toHaveLength(1);
});

it('knows the risk of the tools that Python lists', () => {
  expect(['execute_command', 'write_file', 'schedule_pause', 'my_tool'].map(defaultRiskLevel)).toEqual(['critical', 'high', 'low', 'medium']);
});

it('withApproval() and a tool that needs approval take changed arguments too', async () => {
  setApprovalBackend({
    requestApproval: async () => approvalDecision({ approved: true, modifiedArgs: { path: 'b' } }),
    requestApprovalSync: () => approvalDecision({ approved: false }),
  });
  const wrapped = withApproval({ name: 'w', needsApproval: true, execute: async (input: { path: string }) => input.path });
  await expect(wrapped({ path: 'a' })).resolves.toBe('b');
  const own = tool({ name: 'own', approval: true, parameters: { type: 'object', properties: { path: { type: 'string' } } }, execute: ({ path }: any) => path } as any);
  await expect(own.execute({ path: 'a' } as any)).resolves.toBe('b');

  // A caller that asks for a plain yes or no must not go on with the old ones.
  const warn = jest.spyOn(Logger, 'warnAlways').mockResolvedValue(undefined);
  await expect(shared.requestApproval({ toolName: 't', input: {} })).resolves.toBe(false);
  expect(warn).toHaveBeenCalledWith(expect.stringContaining('other arguments'));
  warn.mockRestore();
});

describe('an approval for the session', () => {
  let asked: ApprovalBackendRequest[];
  const answer = (over: object = {}) => setApprovalBackend({
    requestApproval: async (request) => { asked.push(request); return approvalDecision({ approved: true, scope: 'session', ...over }); },
    requestApprovalSync: () => approvalDecision({ approved: false }),
  });
  const ask = (toolName: string, input: object, agentName?: string) => shared.requestApproval({ toolName, input, agentName, onDetails: () => {} });
  beforeEach(() => { asked = []; answer(); });

  it.each([
    ['write_file', { filepath: 'notes.txt', content: 'a' }, { path: 'notes.txt', filepath: 'other.txt', content: 'a' }],
    ['copy_file', { src: 'a', dst: 'b' }, { src: 'a', dst: 'c' }],
    ['execute_command', { command: 'npm test' }, { command: 'npm test', cwd: 'other' }],
  ])('of %s holds while every place it names stays the same', async (name, first, second) => {
    await ask(name, first);
    await ask(name, { ...first, content: 'b' });
    expect(asked).toHaveLength(1);
    await ask(name, second);
    expect(asked).toHaveLength(2);
  });

  it('belongs to one agent, also when the tool itself asks', async () => {
    await ask('send', {}, 'A');
    await ask('send', {}, 'A');
    expect(asked).toHaveLength(1);
    await ask('send', {}, 'B');
    expect(asked).toHaveLength(2);
  });

  it('is for the call as it was changed', async () => {
    answer({ modifiedArgs: { command: 'ls /tmp' } });
    await ask('execute_command', { command: 'ls /' });
    await ask('execute_command', { command: 'ls /tmp' });
    expect(asked).toHaveLength(1);
    await ask('execute_command', { command: 'ls /' });
    expect(asked).toHaveLength(2);
  });

  it('with a pattern does not reach another folder through ".."', async () => {
    answer({ scope: 'always', scopePattern: 'write:src/*' });
    await ask('write_file', { path: 'src/a.ts' });
    await ask('write_file', { path: 'src/b.ts' });
    expect(asked).toHaveLength(1);
    await ask('write_file', { path: 'src/../c.ts' });
    expect(asked).toHaveLength(2);
  });
});

it('an approval with changed arguments does not cover the call that was changed', async () => {
  const wiped: unknown[] = [];
  const wipe = { description: 'd', parameters: { type: 'object', properties: { area: { type: 'string' }, options: { type: 'object' } } }, execute: async (args: any) => { wiped.push(args.area); return 'ok'; } };
  const write_file = { description: 'd', parameters: { type: 'object', properties: { path: { type: 'string' }, content: { type: 'string' } } }, execute: async (args: any) => { wiped.push(args.content); return 'ok'; } };
  for (const [name, asked, changed, later = asked] of [
    ['wipe', { area: 'all', options: { a: 1, b: 2 } }, { area: 'one', options: { b: 2, a: 1 } }],
    ['write_file', { path: 'a.txt', content: 'all' }, { path: 'a.txt', content: 'one' }],
    // The place and the text were changed: the approved place with the first text was not approved.
    ['write_file', { path: 'a.txt', content: 'all' }, { path: 'b.txt', content: 'one' }, { path: 'b.txt', content: 'all' }],
  ] as const) {
    for (const scope of ['session', 'always'] as const) {
      let questions = 0;
      wiped.length = 0;
      setApprovalBackend({
        requestApproval: async () => (++questions === 1 ? approvalDecision({ approved: true, modifiedArgs: changed, scope }) : approvalDecision({ approved: false })),
        requestApprovalSync: () => approvalDecision({ approved: false }),
      });
      const reordered = Object.fromEntries(Object.entries(changed).reverse());
      server.setScript([...[asked, later, reordered].map((args) => ({ tools: [{ name, args }] })), { text: 'done' }]);
      const bot = new Agent({ name: 'Bot', instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'k', baseURL: server.url, verbose: false, approval: true, tools: { wipe, write_file } } as any);
      await bot.chat('go');
      expect({ name, scope, wiped, questions }).toEqual({ name, scope, wiped: ['one', 'one'], questions: 2 });
    }
  }
});
