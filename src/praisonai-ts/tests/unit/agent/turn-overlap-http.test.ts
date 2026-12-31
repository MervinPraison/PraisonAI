/** What two runs of one agent that overlap must not take from each other, around the loop. */
import { startModelServer, type RecordedRequest, type ScriptedReply } from '../../helpers/http-model-server';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { z } from 'zod';
import { Agent, type AgentEvent, type SimpleAgentConfig } from '../../../src/agent/simple';

/** A promise that the test settles. */
function gate() {
  let open!: () => void;
  const opened = new Promise<void>((resolve) => { open = resolve; });
  return { open, opened };
}

describe('overlapping runs of one agent', () => {
  let server: Awaited<ReturnType<typeof startModelServer>>;
  beforeAll(async () => { server = await startModelServer(); });
  afterAll(() => server.close());

  const agent = (config: Partial<SimpleAgentConfig>) => new Agent({
    name: 'Shared', instructions: 'Assist', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, stream: false, verbose: false, ...config,
  });
  const lastText = ({ messages }: RecordedRequest) => String(messages[messages.length - 1].content);
  const rounds = ({ messages }: RecordedRequest) => messages.filter((m) => m.role === 'tool').length;

  it('counts the tool calls of a run for the learning nudge once it is over, whatever ran beside it', async () => {
    const storePath = fs.mkdtempSync(path.join(os.tmpdir(), 'praisonai-nudge-'));
    const held = gate();
    const systems: Record<string, string> = {};
    server.setScript(async (request): Promise<ScriptedReply> => {
      if (request.messages[0].role !== 'system') return { text: '{}' }; // what was learned
      const prompt = String(request.messages.filter((m) => m.role === 'user').pop().content);
      systems[prompt] ??= request.messages[0].content;
      if (prompt !== 'long') return { text: 'ok' };
      if (rounds(request) === 1) await held.opened;
      return rounds(request) < 2 ? { tools: [{ name: 'lookup', args: { n: rounds(request) } }] } : { text: 'ok' };
    });
    try {
      const shared = agent({
        learn: { mode: 'propose', storePath, nudgeInterval: 1, nudgeMinToolIters: 2 },
        toolFunctions: { lookup: () => 'found' },
      });
      const before = server.requests.length;
      const long = shared.chat('long');
      await server.waitForRequests(before + 2); // its first tool has run
      await shared.chat('beside');
      held.open();
      await long;
      await shared.chat('after');
      expect(systems.beside).not.toContain('[System nudge]');
      expect(systems.after).toContain('[System nudge]');
    } finally {
      held.open();
      fs.rmSync(storePath, { recursive: true, force: true });
    }
  });

  it('gives the reason of its own reflection for the answer it takes back', async () => {
    const checking = gate();
    const begun = gate();
    server.setScript((request): ScriptedReply => {
      const said = JSON.stringify(request.messages);
      const mine = said.includes('first question') ? 'first' : 'second';
      if (!lastText(request).startsWith('Now regenerate')) {
        if (!lastText(request).includes('Reflect on your previous response')) return { text: '{"n":1}' };
        const done = said.includes('Now regenerate');
        return { text: JSON.stringify({ reflection: `about the ${mine}`, satisfactory: done || mine === 'second' ? 'yes' : 'no' }) };
      }
      return { text: '{"n":2}' };
    });
    // Checking the improved answer of the first run takes until the second one is over.
    const Answer = z.object({ n: z.number() }).refine(async ({ n }) => {
      if (n === 2) { begun.open(); await checking.opened; }
      return true;
    });
    // With tools, the draft of a structured answer is streamed, so there is something to take back.
    const shared = agent({ reflection: true, stream: true, toolFunctions: { lookup: () => 'found' } });
    const events: AgentEvent[] = [];
    const first = (async () => {
      for await (const event of shared.streamEvents('first question', { outputPydantic: Answer as any })) events.push(event);
    })();
    try {
      await begun.opened;
      await shared.chat('second question');
    } finally {
      checking.open();
    }
    await first;
    const retry = events.find((event) => event.type === 'retry');
    expect(retry).toMatchObject({ reason: 'about the first' });
    // The getter shows the run that reflected last.
    expect(shared.lastReflections.map(({ reflection }) => reflection)).toEqual(['about the second']);
  });

  describe('selfImprove', () => {
    const reviewOf = ({ toolNames }: RecordedRequest) => toolNames.includes('skill_manage');
    const replies = (request: RecordedRequest): ScriptedReply => {
      if (reviewOf(request)) return { tools: [{ name: 'skill_manage', args: { action: 'create', name: /first/.test(lastText(request)) ? 'first' : 'second' } }] };
      return rounds(request) === 0 ? { tools: [{ name: 'lookup', args: {} }] } : { text: 'ok' };
    };

    it('reviews a run that ends while another one is being reviewed', async () => {
      const held = gate();
      server.setScript(async (request) => {
        if (reviewOf(request) && /first/.test(lastText(request))) await held.opened;
        return replies(request);
      });
      const proposed: string[] = [];
      const shared = agent({
        toolFunctions: { lookup: () => 'found' },
        selfImprove: { shouldReview: () => true, reviewPrompt: ({ prompt }: any) => `Review: ${prompt}`, onProposal: ({ name }: any) => { proposed.push(name); } },
      });
      const before = server.requests.length;
      const first = shared.chat('first');
      try {
        await server.waitForRequests(before + 3); // two for the answer, one for the review
        await shared.chat('second');
      } finally {
        held.open();
      }
      await first;
      expect(proposed).toEqual(['second', 'first']);
      expect(shared.lastSkillProposals).toMatchObject([{ name: 'first' }]);
    });

    it('does not review a run that a proposal started', async () => {
      server.setScript(replies);
      const proposed: string[] = [];
      const shared: Agent = agent({
        toolFunctions: { lookup: () => 'found' },
        selfImprove: {
          shouldReview: () => true,
          reviewPrompt: ({ prompt }: any) => `Review: ${prompt}`,
          onProposal: async ({ name }: any) => { proposed.push(name); await shared.chat('second'); },
        },
      });
      await shared.chat('first');
      expect(proposed).toEqual(['first']);
    });

    it.each(['shouldReview', 'reviewPrompt', 'onProposal'])('gives the answer although the policy fails in %s', async (method) => {
      server.setScript(replies);
      const policy = { shouldReview: () => true, reviewPrompt: () => 'Review', onProposal: () => undefined, [method]: () => { throw new Error('policy'); } };
      await expect(agent({ toolFunctions: { lookup: () => 'found' }, selfImprove: policy }).chat('first')).resolves.toBe('ok');
    });
  });

  it('a run on a managed backend keeps its own stop reason while another one fails', async () => {
    const answered = gate();
    const failed = gate();
    const shared = agent({
      backend: { execute: async (prompt: string) => { if (prompt === 'bad') throw new Error('down'); return 'fine'; } },
      hooks: { agent_complete: async () => { answered.open(); await failed.opened; } },
    });
    const good = shared.run('good', { returnOutcome: true });
    await answered.opened;
    expect(await shared.run('bad', { returnOutcome: true })).toMatchObject({ reason: 'failed', stopReason: 'error' });
    failed.open();
    expect(await good).toMatchObject({ reason: 'completed', stopReason: 'completed', output: 'fine' });
  });
});
