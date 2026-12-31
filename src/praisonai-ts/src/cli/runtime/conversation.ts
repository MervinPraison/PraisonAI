/**
 * The conversation that `--session` names: what was said before, and a way to add to it.
 */
import { randomUUID } from '../../utils/uuid';
import { openStore } from './local-store';

export interface Turn { role: 'user' | 'assistant'; content: string }

export interface Conversation {
  history: Turn[];
  save(question: string, answer: string): Promise<void>;
  /** Keep these messages only. */
  replace(turns: Turn[]): Promise<void>;
}

/** Without `--session` nothing is read or kept. */
export async function openConversation(options: { session?: unknown; db?: unknown }): Promise<Conversation> {
  const id = options.session;
  if (id === undefined) return { history: [], save: async () => undefined, replace: async () => undefined };
  if (typeof id !== 'string' || !id) throw new Error('--session needs a session ID');
  const { store } = await openStore(options);
  const history = (await store.getMessages(id)).flatMap(({ role, content, metadata }) =>
    !metadata?.branch && (role === 'user' || role === 'assistant') && content ? [{ role, content }] : []);
  const add = async (turns: Turn[]) => {
    const now = Date.now();
    if (!(await store.getSession(id))) await store.createSession({ id, createdAt: now, updatedAt: now });
    for (const { role, content } of turns) {
      await store.saveMessage({ id: randomUUID(), sessionId: id, role, content, createdAt: now });
    }
  };
  return {
    history,
    save: (question, answer) => add([{ role: 'user', content: question }, { role: 'assistant', content: answer }]),
    replace: async (turns) => {
      const branchRows = (await store.getMessages(id)).filter((m) => m.metadata?.branch);
      await store.deleteSession(id);
      await add(turns);
      for (const row of branchRows) {
        await store.saveMessage({ ...row, id: row.id || randomUUID(), sessionId: id });
      }
    },
  };
}
