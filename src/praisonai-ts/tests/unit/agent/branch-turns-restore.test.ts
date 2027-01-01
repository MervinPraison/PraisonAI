/**
 * The turns of parallel workflow branches are saved as a record of the run. They are
 * not part of the agent's own chat, before a restart or after it.
 */
import { Agent, AgentFlow, parallel } from '../../../src/index';
import { BRANCH_ROW, readOwnChat } from '../../../src/agent/features/conversation-window';
import { createDbAdapter } from '../../../src/db';
import type { DbAdapter } from '../../../src/db/types';

function agentOn(db: DbAdapter, options: object = {}): Agent {
  const agent = new Agent({ name: 'w', instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'd', db, sessionId: 's1', verbose: false, ...options } as any);
  (agent as any).runTurn = async (prompt: string) => `re: ${prompt}`;
  return agent;
}

const texts = (agent: Agent) => agent.getHistory().map((message) => message.content);

const runBranches = (agent: Agent, input: string) =>
  new AgentFlow({ name: 'f', steps: [parallel([agent, agent])] } as any).run(input);

describe('the turns of parallel branches', () => {
  let db: DbAdapter;
  beforeEach(() => { db = createDbAdapter({ type: 'memory' }); });

  it('are saved and marked, and are left out of the chat after a restart', async () => {
    const agent = agentOn(db);
    await agent.chat('my own question');
    await runBranches(agent, 'branch input');
    expect(texts(agent)).toEqual(['my own question', 're: my own question']);

    const rows = await db.getMessages('s1');
    expect(rows).toHaveLength(6);
    expect(rows.filter((row) => row.metadata?.branch === true)).toHaveLength(4);
    expect(rows.filter((row) => row.content?.includes('my own question') && row.metadata?.branch)).toHaveLength(0);

    const again = agentOn(db);
    await again.chat('again');
    expect(texts(again)).toEqual(['my own question', 're: my own question', 'again', 're: again']);
  });

  it('do not use up the history limit', async () => {
    const agent = agentOn(db);
    for (const question of ['one', 'two', 'three']) await agent.chat(question);
    for (let i = 0; i < 5; i++) await runBranches(agent, `branch ${i}`);

    const again = agentOn(db, { historyLimit: 4 });
    await again.chat('again');
    expect(texts(again)).toEqual(['two', 're: two', 'three', 're: three', 'again', 're: again']);
  });

  it('stay out when the history limit is 0, which restores nothing', async () => {
    const agent = agentOn(db);
    await agent.chat('one');
    await runBranches(agent, 'branch');

    const again = agentOn(db, { historyLimit: 0 });
    await again.chat('again');
    expect(texts(again)).toEqual(['again', 're: again']);
  });

  it('leaves a chat that was saved without marks as it is', async () => {
    const agent = agentOn(db);
    await agent.chat('one');
    await agent.chat('two');

    const again = agentOn(db, { historyLimit: 2 });
    await again.chat('again');
    expect(texts(again)).toEqual(['two', 're: two', 'again', 're: again']);
  });

  it('freezes BRANCH_ROW and caps expanded readOwnChat results at limit', async () => {
    expect(Object.isFrozen(BRANCH_ROW)).toBe(true);
    const rows = [
      { id: '1', sessionId: 's1', role: 'user' as const, content: 'a', createdAt: 1 },
      { id: '2', sessionId: 's1', role: 'assistant' as const, content: 'b', createdAt: 2 },
      { id: '3', sessionId: 's1', role: 'user' as const, content: 'c', createdAt: 3 },
      { id: '4', sessionId: 's1', role: 'assistant' as const, content: 'd', createdAt: 4 },
    ];
    // A store that ignores `limit` and returns every row.
    const result = await readOwnChat({ getMessages: async () => rows }, 's1', 2);
    expect(result).toEqual({ rows: rows.slice(2), limited: true });
  });
});
