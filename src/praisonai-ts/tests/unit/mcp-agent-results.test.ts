/** What an agent tells its model about the calls of MCP tools: over HTTP, with each MCP client. */
import { startModelServer, type ModelServer } from '../helpers/http-model-server';
import { startOfficialServer } from '../helpers/official-mcp-server';
import { Agent } from '../../src/agent/simple';
import { createMCP, mcpToolsToAITools } from '../../src/ai/mcp';
import { ApprovalManager, setApprovalManager } from '../../src/ai/tool-approval';
import { approvalDecision, setApprovalBackend, type ApprovalBackendRequest, type ApprovalBackendDecision } from '../../src/approval/backends';
import { MCPClient } from '../../src/mcp';
import { MCP, type MCPOptions } from '../../src/tools/mcp';

let model: ModelServer;
let mcpServer: Awaited<ReturnType<typeof startOfficialServer>>;
let url: string;
const cleanups: Array<() => Promise<unknown>> = [];
beforeEach(async () => {
  jest.spyOn(console, 'error').mockImplementation(() => undefined); // failed calls are logged
  setApprovalManager(new ApprovalManager());
  model = await startModelServer();
  mcpServer = await startOfficialServer({ setup: server => {
    server.registerTool('silent', {}, async () => ({ content: [], isError: true }));
    const picture = { type: 'image' as const, data: 'iVBORw0KGgo=', mimeType: 'image/png' };
    server.registerTool('photo', {}, async () => ({ content: [{ type: 'text', text: 'the door' }, picture] }));
    server.registerTool('measured', {}, async () => ({ content: [picture], structuredContent: { width: 3 } }));
    server.registerTool('broken', {}, async () => ({ content: [picture], isError: true }));
  } });
  url = `${mcpServer.base}/mcp`;
});
afterEach(async () => {
  for (const cleanup of cleanups.splice(0)) await cleanup();
  setApprovalManager(new ApprovalManager());
  await Promise.all([model.close(), mcpServer.close()]);
  jest.restoreAllMocks();
});

async function connect(options?: MCPOptions): Promise<MCP> {
  const mcp = new MCP(url, options);
  cleanups.push(() => mcp.close());
  await mcp.initialize();
  return mcp;
}

/** The model calls `name`: the events of its result, and what the model is told. */
async function call(tools: any, name: string, args: object = {}, options: object = {}) {
  model.setScript([{ tools: [{ name, args }] }, { text: 'done' }]);
  const results: Array<{ ok: boolean; output: unknown }> = [];
  const agent = new Agent({ name: 'Ada', instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'k', baseURL: model.url, verbose: false, tools, ...options });
  await agent.start('go', undefined, () => undefined, undefined, event => {
    if (event.type === 'tool_result') results.push({ ok: event.ok, output: event.output });
  });
  return { ok: results.map(result => result.ok), told: model.requests[model.requests.length - 1].toolMessages[0].content };
}

it.each<[string, () => Promise<any>]>([
  ['MCP', () => connect()],
  ['MCPClient.getToolsAsAISDK()', async () => {
    const client = new MCPClient({ serverUrl: url });
    cleanups.push(() => client.disconnect());
    return client.getToolsAsAISDK();
  }],
  ['createMCP().tools()', async () => {
    const client = await createMCP({ transport: { type: 'http', url } });
    cleanups.push(() => client.close());
    return client.tools();
  }],
  ['mcpToolsToAITools()', async () => {
    const client = await createMCP({ transport: { type: 'http', url } });
    cleanups.push(() => client.close());
    return mcpToolsToAITools(await client.tools());
  }],
])('%s: a tool that failed is reported as failed', async (_name, open) => {
  const tools = await open();
  const failed = await call(tools, 'fail');
  expect(failed.ok).toEqual([false]);
  expect(failed.told).toMatch(/^Error: .*the disk is full/);
  const silent = await call(tools, 'silent');
  expect(silent.ok).toEqual([false]);
  expect(silent.told).toContain("MCP tool 'silent' reported an error");
  expect(await call(tools, 'add', { a: 1, b: 2 })).toEqual({ ok: [true], told: '3' });

  // A picture goes to the model as a picture, and its text stays what it was.
  const lastMessage = () => model.requests[model.requests.length - 1].messages.slice(-1)[0];
  const shown = { role: 'user', content: [expect.objectContaining({ type: 'text' }), { type: 'image_url', image_url: { url: 'data:image/png;base64,iVBORw0KGgo=' } }] };
  expect(await call(tools, 'photo')).toEqual({ ok: [true], told: 'the door\n[image: image/png]' });
  expect(lastMessage()).toEqual(shown);
  expect(await call(tools, 'measured')).toEqual({ ok: [true], told: '{"width":3}\n[image: image/png]' });
  expect(lastMessage()).toEqual(shown);
  expect((await call(tools, 'broken')).ok).toEqual([false]);
  expect(lastMessage().role).toBe('tool');
});

it('a picture stays a short text for a caller that is no Agent', async () => {
  const client = new MCPClient({ serverUrl: url });
  cleanups.push(() => client.disconnect());
  const photo = (await client.getToolsAsAISDK()).find((each) => each.function.name === 'photo');
  expect(await photo.execute({})).toBe('the door\n[image: image/png]');
  const own = [...(await connect())].find((each: any) => each.name === 'photo') as any;
  expect(await own.execute({})).toBe('the door\n[image: image/png]');
});

describe('a tool that needs approval', () => {
  const asked: ApprovalBackendRequest[] = [];
  const answer = (decision: Partial<ApprovalBackendDecision> & { approved: boolean }) => {
    asked.length = 0;
    setApprovalBackend({
      requestApproval: async request => { asked.push(request); return approvalDecision(decision); },
      requestApprovalSync: () => approvalDecision({ approved: false }),
    });
  };

  it('runs with the arguments the approver put in place, and names the agent', async () => {
    answer({ approved: true, modifiedArgs: { a: 5, b: 5 } });
    expect(await call(await connect({ approval: 'always' }), 'add', { a: 1, b: 2 })).toEqual({ ok: [true], told: '10' });
    expect(asked).toMatchObject([{ toolName: 'add', arguments: { a: 1, b: 2 }, agentName: 'Ada' }]);
  });

  it('tells the model what the approver said', async () => {
    answer({ approved: false, feedback: 'use smaller numbers' });
    const { ok, told } = await call(await connect({ approval: 'always' }), 'add', { a: 1, b: 2 });
    expect(ok).toEqual([false]);
    expect(told).toContain('Guidance: use smaller numbers');
  });

  it('asks once when the agent asks about every tool', async () => {
    answer({ approved: true });
    expect(await call(await connect({ approval: 'always' }), 'add', { a: 1, b: 2 }, { approval: true })).toEqual({ ok: [true], told: '3' });
    expect(asked).toHaveLength(1);
  });
});
