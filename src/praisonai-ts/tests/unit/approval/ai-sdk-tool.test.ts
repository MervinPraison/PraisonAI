/** `needsApproval` of an AI SDK tool asks as `tool({ approval })` does. */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { tool as aiTool } from 'ai';
import { z } from 'zod/v4';
import { Agent } from '../../../src/agent/simple';
import { EnhancedAgent } from '../../../src/agent/enhanced';
import { coerceToFunctionTool } from '../../../src/tools/decorator';
import { ApprovalManager, setApprovalManager, type ToolApprovalRequest } from '../../../src/ai/tool-approval';

let model: ModelServer;
let asked: ToolApprovalRequest[];
let ran: unknown[];
beforeEach(async () => {
  jest.spyOn(console, 'error').mockImplementation(() => undefined); // refused calls are logged
  model = await startModelServer([]);
  asked = [];
  ran = [];
});
afterEach(async () => {
  setApprovalManager(new ApprovalManager());
  await model.close();
  jest.restoreAllMocks();
});

const answering = (approved: boolean, modifiedArgs?: Record<string, unknown>) => {
  const manager = new ApprovalManager();
  manager.onApprovalRequest(async (request, context) => {
    asked.push(request);
    if (modifiedArgs) context?.onDetails?.({ modifiedArgs });
    return approved;
  });
  return manager;
};

async function removeFile(needsApproval: any, options: object = {}, args: object = { path: 'a.txt' }) {
  const remove = aiTool({
    inputSchema: z.object({ path: z.string() }), needsApproval, execute: async ({ path }: { path: string }) => { ran.push(path); return `removed ${path}`; },
  });
  model.setScript([{ tools: [{ name: 'remove', args, id: 'c1' }] }, { text: 'done' }]);
  await new Agent({
    name: 'A', instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: model.url, stream: false, verbose: false, tools: { remove }, ...options,
  }).chat('go');
  return model.requests.at(-1)!.toolMessages[0].content;
}

it('runs after a yes', async () => {
  setApprovalManager(answering(true));
  expect(await removeFile(true)).toBe('removed a.txt');
  expect(asked).toEqual([expect.objectContaining({ toolName: 'remove', input: { path: 'a.txt' }, agentName: 'A' })]);
});

it('does not run after a no, or when nobody can answer', async () => {
  setApprovalManager(answering(false));
  expect(await removeFile(true)).toBe('Error: Tool approval denied for: remove');
  setApprovalManager(new ApprovalManager());
  expect(await removeFile(true)).toBe('Error: Tool approval denied for: remove');
  expect(ran).toEqual([]);
});

it('runs with the arguments the approver put in place, which are checked too', async () => {
  setApprovalManager(answering(true, { path: 'b.txt' }));
  expect(await removeFile(true)).toBe('removed b.txt');
  setApprovalManager(answering(true, { path: 1 }));
  expect(await removeFile(true)).toContain("Invalid arguments for tool 'remove'");
  expect(ran).toEqual(['b.txt']);
});

it('a function decides for each call', async () => {
  setApprovalManager(answering(false));
  const needsApproval = jest.fn(async ({ path }: any) => path.endsWith('.txt'));
  expect(await removeFile(needsApproval)).toBe('Error: Tool approval denied for: remove');
  expect(needsApproval).toHaveBeenCalledWith({ path: 'a.txt' }, expect.objectContaining({ toolCallId: 'c1', messages: [] }));
  expect(await removeFile(needsApproval, {}, { path: 'a.log' })).toBe('removed a.log');
  expect(asked).toHaveLength(1);
  expect(await removeFile(false)).toBe('removed a.txt');
  expect(asked).toHaveLength(1);
});

it('is asked about once: not again by the tool when the agent has `approval`', async () => {
  setApprovalManager(answering(false));
  expect(await removeFile(true, { approval: answering(true) })).toBe('removed a.txt');
  expect(asked).toHaveLength(1);
});

it('is asked about once with `toolsRunOn`, before the place is chosen', async () => {
  const placed = jest.fn(async (_name: string, _args: object, here: () => Promise<unknown>) => here());
  const toolsRunOn = { placeName: 'test', runTool: placed };
  setApprovalManager(answering(true));
  expect(await removeFile(true, { toolsRunOn })).toBe('removed a.txt');
  expect(asked).toHaveLength(1);
  setApprovalManager(answering(false));
  expect(await removeFile(true, { toolsRunOn })).toBe('Error: Tool approval denied for: remove');
  expect(placed).toHaveBeenCalledTimes(1);
});

it('asks for a registered tool and for a tool of EnhancedAgent as well', async () => {
  setApprovalManager(answering(false));
  const execute = jest.fn(async () => 'removed');
  const remove = { name: 'remove_file', parameters: { type: 'object', properties: {} }, needsApproval: true, execute };
  await expect(coerceToFunctionTool(remove).execute({})).rejects.toThrow('denied');
  const agent = new EnhancedAgent({ instructions: 'x', tools: [remove] });
  await expect(agent.getTools()[0].execute({})).rejects.toThrow('denied');
  expect(execute).not.toHaveBeenCalled();
  setApprovalManager(answering(true));
  expect(await coerceToFunctionTool(remove).execute({})).toBe('removed');
  expect(asked).toHaveLength(3);
});
