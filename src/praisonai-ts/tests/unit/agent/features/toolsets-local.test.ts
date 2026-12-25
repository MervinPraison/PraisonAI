/** `toolsets` and `web` on an Agent: which tools the model is offered, and that they run. */
import { startModelServer } from '../../../helpers/http-model-server';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { Agent } from '../../../../src/agent';
import { registerTool, removeTool, tool } from '../../../../src/tools/decorator';
import { registerToolset, resolveToolset } from '../../../../src/toolsets';
import { ApprovalManager, getApprovalManager, setApprovalManager } from '../../../../src/ai/tool-approval';

const quiet = { verbose: false, stream: false } as const;
const before = process.cwd();
let root: string;
let manager: ApprovalManager;

beforeEach(() => {
  root = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'toolsets-')));
  process.chdir(root);
  manager = getApprovalManager();
  for (const key of ['TAVILY_API_KEY', 'EXA_API_KEY', 'BRAVE_API_KEY']) delete process.env[key];
});
afterEach(() => {
  process.chdir(before);
  setApprovalManager(manager);
  fs.rmSync(root, { recursive: true, force: true });
});

const answering = (yes: boolean, asked: string[] = []) => {
  const own = new ApprovalManager();
  own.onApprovalRequest(async ({ toolName }) => { asked.push(toolName); return yes; });
  return own;
};

/** The names a model is offered, and what it is told after calling `calls`. */
async function run(options: object, calls: Array<{ name: string; args: object }> = []) {
  const server = await startModelServer([...(calls.length ? [{ tools: calls }] : []), { text: 'done' }]);
  try {
    const agent = new Agent({ instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, ...quiet, ...options } as any);
    await agent.chat('go');
    const offered = ((server.requests[0].body as any).tools ?? []).map((one: any) => one.function.name);
    return { offered, told: (server.requests[1]?.toolMessages ?? []).map((message: any) => message.content as string) };
  } finally {
    await server.close();
  }
}

describe('toolsets', () => {
  it.each(['files', 'code', 'system', 'scraping', 'coding', 'development', 'safe', 'research'])('%s offers all of its tools', async (name) => {
    const names = resolveToolset(name).map((one) => ({ tavily_search: 'tavilySearch', exa_search: 'webSearch' } as Record<string, string>)[one] ?? one);
    const { offered } = await run({ toolsets: [name] });
    // duckduckgo is internet_search under a second name, so it is offered once.
    expect(offered.sort()).toEqual(names.filter((one) => one !== 'duckduckgo').sort());
  });

  it('allowGlobalTools finds a tool of registerTool() that the agent does not carry', async () => {
    registerTool(tool({ name: 'global_echo', description: 'x', execute: async () => 'from the registry' }));
    const calls = [{ name: 'global_echo', args: {} }];
    const own = tool({ name: 'own', description: 'x', execute: async () => 'x' });
    try {
      expect((await run({ tools: [own], toolConfig: { allowGlobalTools: true } }, calls)).told).toEqual(['from the registry']);
      expect((await run({ tools: [own] }, calls)).told[0]).toContain('not registered');
    } finally {
      removeTool('global_echo');
    }
  });

  it('nothing local is offered without a toolset', async () => {
    expect((await run({})).offered).toEqual([]);
  });

  it('the model reads and writes files in the working folder, and is told why it cannot leave it', async () => {
    fs.writeFileSync('a.txt', 'hello');
    const asked: string[] = [];
    const { told } = await run(
      { toolsets: ['files'], approval: answering(true, asked) },
      [
        { name: 'read_file', args: { filepath: 'a.txt' } },
        { name: 'write_file', args: { filepath: 'b.txt', content: 'new' } },
        { name: 'read_file', args: { filepath: '../../etc/passwd' } },
      ],
    );
    expect(told[0]).toBe('1\thello');
    expect(told[2]).toContain('outside the working folder');
    expect(fs.readFileSync('b.txt', 'utf8')).toBe('new');
    // The agent's own approval is enough: the tool does not ask a second time.
    expect(asked).toEqual(['read_file', 'write_file', 'read_file']);
  });

  it.each(['research', 'safe'])('%s does not read keys when nobody can approve it', async (name) => {
    fs.writeFileSync('.env', 'TOKEN=abc');
    const { told } = await run({ toolsets: [name] }, [{ name: 'read_file', args: { filepath: '.env' } }]);
    expect(told[0]).toMatch(/can hold keys/);
    expect(told[0]).not.toContain('abc');
  });

  it('autonomy: auto_edit asks before it reads or renames a file of keys, full_auto does not', async () => {
    fs.writeFileSync('.env', 'TOKEN=abc');
    fs.writeFileSync('a.txt', 'hello');
    const asked: string[] = [];
    const options = { toolsets: ['files', 'coding'], approval: answering(false, asked) };
    const calls = [
      { name: 'read_file', args: { filepath: 'a.txt' } },
      { name: 'read_file', args: { filepath: '.env' } },
      { name: 'apply_patch', args: { patch: '*** Move File: .env -> b.txt' } },
    ];
    const { told } = await run({ ...options, autonomy: { level: 'auto_edit' } }, calls);
    expect(told[0]).toBe('1\thello');
    expect(told.slice(1).join()).not.toContain('abc');
    expect(asked).toEqual(['read_file', 'apply_patch']);
    expect(fs.existsSync('b.txt')).toBe(false);
    expect((await run({ ...options, autonomy: { level: 'full_auto' } }, calls.slice(0, 2))).told[1]).toContain('abc');
  });

  it('a command is refused when nobody can approve it', async () => {
    const { told } = await run({ toolsets: ['system'] }, [{ name: 'execute_command', args: { command: 'touch made.txt' } }]);
    expect(told[0]).toMatch(/approv|denied/i);
    expect(fs.existsSync('made.txt')).toBe(false);
  });

  it("an agent's approval that says no is final", async () => {
    const shared = new ApprovalManager();
    shared.addAutoApprove(/.*/);
    setApprovalManager(shared);
    await run({ toolsets: ['system'], approval: answering(false) }, [{ name: 'execute_command', args: { command: 'touch made.txt' } }]);
    expect(fs.existsSync('made.txt')).toBe(false);
  });

  it('finds the tools of your own toolset by the name they are registered with', async () => {
    registerTool(tool({ name: 'my_own_tool', parameters: { type: 'object', properties: {} }, execute: () => 'mine' }));
    registerToolset('my-own-set', ['my_own_tool', 'grep', 'not_there']);
    try {
      const { offered, told } = await run({ toolsets: ['my-own-set'] }, [{ name: 'my_own_tool', args: {} }]);
      expect(offered).toEqual(['my_own_tool', 'grep']);
      expect(told).toEqual(['mine']);
    } finally {
      removeTool('my_own_tool');
    }
  });
});

describe('web', () => {
  it('needs no key: true searches with what is set up, and a provider can be named', async () => {
    expect((await run({ web: true })).offered).toEqual(['search_web']);
    for (const web of ['duckduckgo', 'searxng', 'brave', 'auto', { provider: 'duckduckgo', maxResults: 3 }]) {
      expect((await run({ web })).offered).toEqual(['search_web']);
    }
    process.env.TAVILY_API_KEY = 'test';
    expect((await run({ web: true })).offered).toEqual(['tavilySearch']);
  });
});
