import { Agent } from '../../../src/index';
import { withRunScope } from '../../../src/agent/run-scope';

function setUp(failures: number) {
  const rows: any[] = [
    { id: '1', sessionId: 's', role: 'user', content: 'old', createdAt: 1 },
    { id: '2', sessionId: 's', role: 'assistant', content: 're: old', createdAt: 2 },
  ];
  const state = { failures, saving: true };
  const db: any = {
    getMessages: async () => { if (state.failures-- > 0) throw new Error('down'); return [...rows]; },
    saveMessage: async (m: any) => { if (!state.saving) throw new Error('down'); rows.push(m); },
  };
  const agent = new Agent({ name: 'a', instructions: 'h', llm: 'gpt-4o-mini', apiKey: 'd', db, sessionId: 's', verbose: false } as any);
  (agent as any).runTurn = async (prompt: string) => `re: ${prompt}`;
  return { agent, rows, state, texts: () => agent.getHistory().map((m) => m.content) };
}

describe('a saved chat that cannot be read at first', () => {
  beforeEach(() => { jest.spyOn(console, 'warn').mockImplementation(() => undefined); });
  afterEach(() => { jest.restoreAllMocks(); });

  it.each([true, false])('is loaded by a later turn, keeping the turns in between once (saving works: %s)', async (saving) => {
    const { agent, state, texts } = setUp(Infinity);
    state.saving = saving;
    await agent.chat('one');
    expect(texts()).toEqual(['one', 're: one']);
    state.failures = 0;
    state.saving = true;
    await agent.chat('two');
    expect(texts()).toEqual(['old', 're: old', 'one', 're: one', 'two', 're: two']);
  });

  it('keeps what another agent saved to it in the meantime', async () => {
    const { agent, rows, state, texts } = setUp(Infinity);
    await agent.chat('one');
    rows.push({ id: 'other', sessionId: 's', role: 'user', content: 'from another process', createdAt: Date.now() + 1 });
    state.failures = 0;
    await agent.chat('two');
    expect(texts()).toEqual(['old', 're: old', 'one', 're: one', 'from another process', 'two', 're: two']);
  });

  it('leaves saved branch turns out of the restored chat, while keeping them marked in the store', async () => {
    const { agent, rows, state, texts } = setUp(Infinity);
    await agent.chat('branch', undefined, undefined, withRunScope(undefined, { history: [], branch: true }) as any);
    state.failures = 0;
    await agent.chat('two');
    expect(texts()).toEqual(['old', 're: old', 'two', 're: two']);
    const branchRows = rows.filter((r) => r.metadata?.branch);
    expect(branchRows.map((r) => r.content)).toEqual(['branch', 're: branch']);
  });

  it('stops following saved rows once setHistory() gives the conversation', async () => {
    const { agent } = setUp(Infinity);
    await agent.chat('one');
    agent.setHistory([]);
    await agent.chat('two');
    expect((agent as any)._savedUnrestored).toBeUndefined();
  });

  it.each([true, false])('does not come back after clearHistory(%s)', async (clearDb) => {
    const { agent, state, texts } = setUp(Infinity); // deleteMessages() fails too
    await agent.chat('one');
    await agent.clearHistory(clearDb);
    state.failures = 0;
    await agent.chat('two');
    expect(texts()).toEqual(['two', 're: two']);
  });

  it('stops trying when setHistory() came while the read was failing', async () => {
    const { agent } = setUp(1);
    const turn = agent.chat('one');
    agent.setHistory([]);
    await turn;
    expect((agent as any)._savedUnrestored).toBeUndefined();
  });

  it('is loaded in the same turn after one short failure', async () => {
    const { agent, texts } = setUp(1);
    await agent.chat('one');
    expect(texts()).toEqual(['old', 're: old', 'one', 're: one']);
  });
});
