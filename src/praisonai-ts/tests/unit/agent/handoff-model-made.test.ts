/**
 * Handoffs that the MODEL makes (it calls the transfer tool), over a real local
 * server. Each one is a conversation of its own, and every option set on the
 * Handoff applies, as in Python's `Handoff.to_tool_function`.
 */
import { startTinyChatServer, talk, type TinyChatServer, type TinyReply } from '../../helpers/tiny-chat-server';
import { alarm, together, until } from '../../helpers/wait';
import { Agent, type SimpleAgentConfig } from '../../../src/agent/simple';
import { handoff, parallelHandoffs, type HandoffContext, type HandoffResult } from '../../../src/agent/handoff';

const system = (body: any): string => body.messages[0].content;
const question = (body: any): string => body.messages.filter((m: any) => m.role === 'user').pop().content;
const toolResult = (body: any): string | undefined =>
  body.messages[body.messages.length - 1].role === 'tool' ? body.messages[body.messages.length - 1].content : undefined;
const toolNames = (body: any): string[] => (body.tools ?? []).map((t: any) => t.function.name);

describe('handoffs made by the model', () => {
  let server: TinyChatServer;
  let quiet: jest.SpyInstance[];
  /** What an agent answers, by the first word of its instructions. */
  let script: Record<string, (body: any) => TinyReply>;

  /** Hand off on the first round, then repeat what came back. */
  const passOn = (tool: string, args: Record<string, unknown> = { reason: 'r' }) => (body: any): TinyReply =>
    toolResult(body) !== undefined ? { text: toolResult(body) } : { tool: { name: tool, args } };

  beforeEach(async () => {
    quiet = [
      jest.spyOn(process.stdout, 'write').mockImplementation(() => true),
      jest.spyOn(console, 'error').mockImplementation(() => undefined),
      jest.spyOn(console, 'warn').mockImplementation(() => undefined),
    ];
    script = {
      TRIAGE: passOn('transfer_to_spec'),
      SPEC: (body) => ({ text: `spec heard <${question(body)}>` }),
    };
    server = await startTinyChatServer((body) => script[system(body).split(/\s/)[0]](body));
  });
  afterEach(async () => {
    quiet.forEach((spy) => spy.mockRestore());
    await server.close();
  });

  const agent = (name: string, config: Partial<SimpleAgentConfig> = {}) =>
    new Agent({ name, instructions: name.toUpperCase(), llm: 'gpt-4o-mini', apiKey: 'k', baseURL: server.url, verbose: false, ...config });
  const sentTo = (name: string) => server.requests.filter((b) => system(b).startsWith(name));

  describe('a conversation of its own', () => {
    it.each([['start'], ['chat'], ['stream']])('keeps 200 overlapping handoffs apart (%s)', async (how) => {
      script.TRIAGE = (body) => ({ ...passOn('transfer_to_spec')(body), delayMs: Math.random() * 20 });
      const spec = agent('Spec');
      const triage = agent('Triage', { handoffs: [handoff({ agent: spec, maxConcurrent: 50 })] });
      const ask = async (prompt: string) => {
        if (how !== 'stream') return (triage as any)[how](prompt);
        let text = '';
        for await (const token of triage.stream(prompt)) text += token;
        return text;
      };
      const users = Array.from({ length: 200 }, (_, i) => `I am user ${i}.`);
      const answers = await Promise.all(users.map(ask));
      expect(answers).toEqual(users.map((u) => `spec heard <${u}>`));
      expect(spec.getHistory()).toEqual([]);
    }, 60_000);

    it('works the same where the runtime has no AsyncLocalStorage', async () => {
      const original = (process as any).getBuiltinModule;
      (process as any).getBuiltinModule = undefined;
      try {
        await jest.isolateModulesAsync(async () => {
          const { Agent: Fresh } = await import('../../../src/agent/simple');
          const make = (name: string, config = {}) =>
            new Fresh({ name, instructions: name.toUpperCase(), llm: 'gpt-4o-mini', apiKey: 'k', baseURL: server.url, verbose: false, ...config });
          const triage = make('Triage', { handoffs: [make('Spec')] });
          const users = Array.from({ length: 40 }, (_, i) => `I am user ${i}.`);
          const answers = await Promise.all(users.map((u) => triage.start(u)));
          expect(answers).toEqual(users.map((u) => `spec heard <${u}>`));
        });
      } finally {
        (process as any).getBuiltinModule = original;
      }
    });

    it('neither reads nor adds to what the target discussed elsewhere', async () => {
      const spec = agent('Spec', { cache: true });
      await spec.chat('private talk');
      const triage = agent('Triage', { handoffs: [spec] });
      await triage.chat('first');
      await agent('Triage', { handoffs: [spec] }).chat('second');
      expect(sentTo('SPEC').map(talk)).toEqual([['user: private talk'], ['user: first'], ['user: second']]);
      expect(spec.getHistory()).toHaveLength(2);
    });

    it('keeps the seed of overlapping runs apart', async () => {
      script.TRIAGE = (body) => ({ ...passOn('look')(body), delayMs: question(body) === 'p1' ? 40 : 5 });
      // The seed is added to a finished request, so let the transport measure it.
      const send: typeof fetch = (url, init) => {
        const headers = new Headers(init?.headers);
        headers.delete('content-length');
        return fetch(url, { ...init, headers });
      };
      const a = agent('Triage', { fetch: send, tools: [async function look(reason: string) { return reason; }] });
      await Promise.all([1, 2, 3].map((seed) => a.chat(`p${seed}`, undefined, undefined, { seed })));
      await a.chat('p0');
      expect(server.requests).toHaveLength(8);
      for (const body of server.requests) {
        const n = Number(question(body).slice(1));
        expect(body.seed).toBe(n === 0 ? undefined : n);
      }
    });
  });

  describe('overlapping runs of one agent', () => {
    it('each ends with its own stop reason', async () => {
      let answer!: () => void;
      const waitFor = new Promise<void>((done) => { answer = done; });
      script.TRIAGE = (body) => (question(body) === 'loop'
        ? { tool: { name: 'look', args: { q: 'x' } } }
        : question(body) === 'fine' ? { text: 'ok', waitFor } : { text: 'cut short' });
      const a = agent('Triage', { maxIterations: 1, tools: [async function look(q: string) { return q; }] });
      const slow = a.chat('fine');
      await expect(a.chat('loop')).resolves.toBe('cut short');
      expect(a.lastStopReason).toBe('max_steps');
      answer();
      await slow;
      expect(a.lastStopReason).toBe('completed');
    });

    it('one finishing does not take the tool search away from another', async () => {
      let finished!: () => void;
      const waitFor = new Promise<void>((done) => { finished = done; });
      script.TRIAGE = (body) => (question(body) === 'quick' ? { text: 'done' } : { ...passOn('tool_search', { query: 'look' })(body), waitFor });
      const a = agent('Triage', {
        toolSearch: 'on',
        tools: [{ type: 'function', function: { name: 'mcp_look', description: 'look up', parameters: { type: 'object', properties: {} } } }],
        toolFunctions: { mcp_look: () => 'x' },
      });
      const [found] = await Promise.all([a.chat('search'), a.chat('quick').then(finished)]);
      expect(toolNames(server.requests[0])).toContain('tool_search');
      expect(found).toContain('mcp_look');
    });
  });

  describe('options', () => {
    it('sends no tools list for a target that has none left', async () => {
      const triage = agent('Triage', { handoffs: [agent('Spec')] });
      expect(await triage.start('hi')).toBe('spec heard <hi>');
      expect(sentTo('SPEC')[0]).not.toHaveProperty('tools');
    });

    it('an empty per-call tools list is not sent either', async () => {
      expect(await agent('Spec').chat('hi', undefined, undefined, { tools: [] })).toBe('spec heard <hi>');
      expect(server.requests[0]).not.toHaveProperty('tools');
    });

    it('calls onHandoff and onComplete', async () => {
      const seen: Array<HandoffContext | HandoffResult> = [];
      const triage = agent('Triage', {
        handoffs: [handoff({ agent: agent('Spec'), onHandoff: (c) => { seen.push(c); }, onComplete: (r) => { seen.push(r); } })],
      });
      await triage.start('hi');
      expect(seen).toHaveLength(2);
      expect(seen[0]).toMatchObject({ lastMessage: 'hi', metadata: { reason: 'r' }, sourceAgent: { name: 'Triage' } });
      expect(seen[1]).toMatchObject({ handedOffTo: 'Spec', response: 'spec heard <hi>' });
    });

    it.each([[undefined, 8], [2, 2]])('with maxConcurrent %s, %i of 8 conversations hand over at once', async (maxConcurrent, atOnce) => {
      // Nobody is answered before that many have asked, and then one more has the time to ask.
      const all = together(atOnce);
      script.SPEC = () => ({ text: 'done', waitFor: all(), delayMs: 300 });
      const askedBeforeAnswer: number[] = [];
      const shared = handoff({ agent: agent('Spec'), maxConcurrent, onComplete: () => { askedBeforeAnswer.push(sentTo('SPEC').length); } });
      await Promise.all(Array.from({ length: 8 }, () => agent('Triage', { handoffs: [shared] }).start('hi')));
      expect(askedBeforeAnswer).toHaveLength(8);
      expect(askedBeforeAnswer[0]).toBe(atOnce);
    });

    it('stops at timeoutSeconds, tells the model, and cancels the target\'s request', async () => {
      const time = alarm(40);
      script.SPEC = () => ({ waitFor: new Promise(() => undefined) });
      const errors: Error[] = [];
      const triage = agent('Triage', {
        handoffs: [handoff({ agent: agent('Spec'), timeoutSeconds: 0.04, onError: (e) => { errors.push(e); } })],
      });
      const run = triage.start('hi');
      await until(() => sentTo('SPEC').length);
      await time.ring();
      time.restore();
      expect(await run).toBe('Error: Handoff to Spec timed out after 0.04s');
      expect(errors.map((e) => e.name)).toEqual(['HandoffTimeoutError']);
      await until(() => server.dropped === 1);
    });

    it('cancelling the caller cancels the target', async () => {
      script.SPEC = () => ({ waitFor: new Promise(() => undefined) });
      const stop = new AbortController();
      const triage = agent('Triage', { handoffs: [agent('Spec')] });
      const run = triage.chat('hi', undefined, stop.signal);
      await until(() => sentTo('SPEC').length);
      stop.abort();
      await expect(run).rejects.toBeDefined();
      await until(() => server.dropped === 1);
    });

    const passthrough = { toolPolicy: { mode: 'passthrough' as const } };

    it('refuses a cycle', async () => {
      const a = agent('Triage');
      const b = agent('Spec', { handoffs: [handoff({ agent: a, ...passthrough })] });
      (a as any).attachHandoffs([handoff({ agent: b, ...passthrough })]);
      script.SPEC = passOn('transfer_to_triage');
      expect(await a.start('hi')).toBe('Error: Handoff cycle detected: Triage -> Triage');
      expect(server.requests).toHaveLength(4);
    });

    it('refuses a chain deeper than maxDepth', async () => {
      const last = agent('Last');
      const spec = agent('Spec', { handoffs: [handoff({ agent: last, maxDepth: 1, ...passthrough })] });
      script.SPEC = passOn('transfer_to_last');
      script.LAST = () => ({ text: 'never' });
      const triage = agent('Triage', { handoffs: [handoff({ agent: spec, ...passthrough })] });
      expect(await triage.start('hi')).toBe('Error: Max handoff depth exceeded: 2 > 1');
      expect(sentTo('LAST')).toHaveLength(0);
      // Asked directly it is the first handoff, so it is allowed.
      expect(await spec.start('hi')).toBe('never');
    });

    it.each([
      ['full', ['user: q1', 'assistant: a1', 'user: q2', 'assistant: a2', 'user: now']],
      ['summary', ['assistant: a1', 'user: q2', 'assistant: a2', 'user: now']],
      ['last_n', ['assistant: a2', 'user: now']],
      ['none', ['user: now']],
    ] as const)('contextPolicy %s decides what the target sees', async (contextPolicy, expected) => {
      const triage = agent('Triage', { handoffs: [handoff({ agent: agent('Spec'), contextPolicy, maxContextMessages: 1 })] });
      triage.setHistory([
        { role: 'user', content: 'q1' }, { role: 'assistant', content: 'a1' },
        { role: 'user', content: 'q2' }, { role: 'assistant', content: 'a2' },
      ]);
      await triage.start('now');
      expect(talk(sentTo('SPEC')[0])).toEqual(expected);
    });

    it('shows the target what the user said when an earlier turn used tools', async () => {
      const lookup = async function lookup(id: string) { return `order ${id}`; };
      const triage = agent('Triage', { tools: [lookup], handoffs: [handoff({ agent: agent('Spec') })] });
      script.TRIAGE = (body) => (toolResult(body) ? { text: 'It is on its way.' } : { tool: { name: 'lookup', args: { id: '7' } } });
      await triage.start('My order is 7');
      script.TRIAGE = passOn('transfer_to_spec');
      await triage.start('I was charged twice');
      expect(sentTo('SPEC')[0].messages.slice(1).map((m: any) => `${m.role}: ${m.content}`)).toEqual([
        'user: My order is 7', 'assistant: ', 'tool: order 7', 'assistant: It is on its way.', 'user: I was charged twice',
      ]);
    });

    it('drops half of a tool exchange that the policy cut in two', async () => {
      const triage = agent('Triage', { handoffs: [handoff({ agent: agent('Spec'), contextPolicy: 'last_n', maxContextMessages: 2 })] });
      triage.setHistory([
        { role: 'user', content: 'q' },
        { role: 'assistant', content: null, tool_calls: [{ id: 'x', type: 'function', function: { name: 'f', arguments: '{}' } }] },
        { role: 'tool', content: 'result', tool_call_id: 'x', name: 'f' },
        { role: 'assistant', content: 'a' },
      ]);
      await triage.start('now');
      expect(talk(sentTo('SPEC')[0])).toEqual(['assistant: a', 'user: now']);
    });

    it('honours condition, and checks and passes on a typed input', async () => {
      const inputType = { type: 'object', properties: { order: { type: 'number' } }, required: ['order'] };
      const never = agent('Triage', { handoffs: [handoff({ agent: agent('Spec'), condition: () => false })] });
      expect(await never.start('hi')).toContain('was not triggered');

      const typed = agent('Triage', { handoffs: [handoff({ agent: agent('Spec'), inputType })] });
      expect(await typed.start('hi')).toBe("Error: Invalid input for handoff 'transfer_to_spec': missing required field 'order'");
      script.TRIAGE = passOn('transfer_to_spec', { order: 7 });
      expect(await typed.start('refund me')).toBe('spec heard <[Handoff from Triage] Context: {"order":7} refund me>');
    });
  });

  describe('tool policy', () => {
    const shared = async function shared(q: string) { return `shared ${q}`; };
    let ran: string[];
    const own = async function own(q: string) { ran.push(q); return `own ${q}`; };
    beforeEach(() => { ran = []; });

    const intersect = { toolPolicy: { mode: 'intersect' as const } };

    it('by default the target keeps its own tools', async () => {
      script.SPEC = passOn('own', { q: '1' });
      const triage = agent('Triage', { tools: [shared], handoffs: [agent('Spec', { tools: [shared, own] })] });
      expect(await triage.start('hi')).toBe('own 1');
      expect(toolNames(sentTo('SPEC')[0])).toEqual(['shared', 'own']);
      expect(ran).toEqual(['1']);
    });

    it('intersect leaves the target only the tools both agents have', async () => {
      const triage = agent('Triage', { tools: [shared], handoffs: [handoff({ agent: agent('Spec', { tools: [shared, own] }), ...intersect })] });
      await triage.start('hi');
      expect(toolNames(sentTo('SPEC')[0])).toEqual(['shared']);
    });

    it('a tool that was held back does not run, even if the model names it', async () => {
      script.SPEC = passOn('own', { q: '1' });
      const triage = agent('Triage', { tools: [shared], handoffs: [handoff({ agent: agent('Spec', { tools: [shared, own] }), ...intersect })] });
      expect(await triage.start('hi')).toContain('own is not available');
      expect(ran).toEqual([]);
    });

    it('passthrough lets the target use its own tools', async () => {
      script.SPEC = passOn('own', { q: '1' });
      const triage = agent('Triage', { handoffs: [handoff({ agent: agent('Spec', { tools: [own] }), toolPolicy: { mode: 'passthrough' } })] });
      expect(await triage.start('hi')).toBe('own 1');
      expect(ran).toEqual(['1']);
    });
  });

  it('parallelHandoffs takes normal Agents and leaves no trace in them', async () => {
    const [triage, spec] = [agent('Triage'), agent('Spec')];
    const results = await parallelHandoffs(triage, Array.from({ length: 20 }, (_, i) => [spec, `q${i}`] as [Agent, string]));
    expect(results.map((r) => r.response)).toEqual(Array.from({ length: 20 }, (_, i) => `spec heard <q${i}>`));
    expect(spec.getHistory()).toEqual([]);
  });
});
