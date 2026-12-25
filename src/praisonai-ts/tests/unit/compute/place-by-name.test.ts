/**
 * `toolsRunOn: 'local'` and `'docker'` name the compute places, also in a
 * program that never imported `praisonai/compute`: from `praisonai/core`,
 * `praisonai/mobile`, or a bundle that dropped the unused exports.
 */
import { Agent } from '../../../src/agent/simple';
import { ApprovalManager, setApprovalManager } from '../../../src/ai/tool-approval';
import { approvalDecision, setApprovalBackend, type ApprovalBackendRequest } from '../../../src/approval/backends';
import { tool } from '../../../src/tools/decorator';
import { startModelServer } from '../../helpers/http-model-server';

type Place = {
  placeName: string;
  setCommand(tool: string, command: string): void;
  runTool(tool: string, args: Record<string, unknown>, local: () => Promise<unknown>): Promise<unknown>;
  shutdown(): Promise<void>;
};

const placeOf = (toolsRunOn: string) =>
  new Agent({ instructions: 'x', verbose: false, toolsRunOn }).getToolPlace() as unknown as Place;

describe('a place chosen by name, without importing compute', () => {
  it('runs the command a tool was given', async () => {
    const place = placeOf('local');
    place.setCommand('greet', 'echo hello-{{who}}');
    expect(String(await place.runTool('greet', { who: 'world' }, async () => 'HOST')).trim()).toBe('hello-world');
    await place.shutdown();
  });

  it('runs a tool without a command in this process', async () => {
    expect(await placeOf('local').runTool('greet', {}, async () => 'HOST')).toBe('HOST');
  });

  it('keeps one place, so the host warning comes once and a sandbox is started once', async () => {
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
    try {
      const place = placeOf('docker');
      expect(place.placeName).toBe('docker');
      await place.runTool('greet', {}, async () => 'HOST');
      await place.runTool('greet', {}, async () => 'HOST');
      expect(warn.mock.calls.filter(([text]) => /HOST/.test(String(text)))).toHaveLength(1);
    } finally {
      warn.mockRestore();
    }
  });

  it('asks about a tool that needs approval, whether a command or its function runs it', async () => {
    const server = await startModelServer();
    setApprovalManager(new ApprovalManager());
    const asked: ApprovalBackendRequest[] = [];
    let decision: object = { approved: false };
    setApprovalBackend({
      requestApproval: async (request) => { asked.push(request); return approvalDecision(decision as any); },
      requestApprovalSync: () => approvalDecision({ approved: false }),
    });
    const greet = tool({
      name: 'greet', description: 'x', approval: 'high',
      parameters: { type: 'object', properties: { who: { type: 'string' } }, required: ['who'] },
      execute: ({ who }: any) => `function ${who}`,
    } as any);
    const run = async (command?: string) => {
      asked.length = 0;
      server.setScript([{ tools: [{ name: 'greet', args: { who: 'a' } }] }, { text: 'done' }]);
      const agent = new Agent({ instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'k', baseURL: server.url, verbose: false, stream: false, toolsRunOn: 'local', tools: [greet] } as any);
      if (command) (agent.getToolPlace() as unknown as Place).setCommand('greet', command);
      await agent.chat('go');
      return String(server.requests[server.requests.length - 1].toolMessages[0].content).trim();
    };
    try {
      expect(await run('echo command {{who}}')).toMatch(/denied/);
      expect(asked).toHaveLength(1);
      decision = { approved: true, modifiedArgs: { who: 'b' } };
      expect(await run('echo command {{who}}')).toBe('command b');
      expect(asked).toMatchObject([{ toolName: 'greet', riskLevel: 'high', arguments: { who: 'a' } }]);
      expect(await run()).toBe('function b');
      expect(asked).toHaveLength(1);
    } finally {
      setApprovalManager(new ApprovalManager());
      await server.close();
    }
  });
});
