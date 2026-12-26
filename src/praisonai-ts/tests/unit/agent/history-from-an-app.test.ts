/**
 * Apps keep a chat themselves: getHistory(), shorten or filter it, setHistory().
 * Since tool rounds are part of the history, what comes back can hold half of
 * one. Providers refuse a request with a call but no result, or the reverse.
 */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { Agent } from '../../../src/agent/simple';
import { MemoryDbAdapter } from '../../../src/db/memory-adapter';

let server: ModelServer;
beforeEach(async () => { server = await startModelServer(() => ({ text: 'ok' })); });
afterEach(() => server.close());

const call = (id: string, extra = {}) => ({ id, type: 'function', function: { name: 'look', arguments: '{}' }, ...extra });
const chat: any[] = [
  { role: 'user', content: 'one' },
  { role: 'assistant', content: '', tool_calls: [call('a', { thoughtSignature: 'sig' }), call('b')] },
  { role: 'tool', content: '1', tool_call_id: 'a', name: 'look' },
  { role: 'tool', content: '2', tool_call_id: 'b', name: 'look' },
  { role: 'assistant', content: 'done' },
  { role: 'user', content: 'two' },
  { role: 'assistant', content: 'fine' },
];
const agent = (config = {}) => new Agent({
  instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'k', baseURL: server.url, verbose: false, stream: false, ...config,
} as any);
const gemini = () => agent({ llm: 'google/gemini-3.8-flash', baseURL: server.geminiUrl });
const sentRoles = async (history: any[]) => {
  const a = agent();
  a.setHistory(history);
  await a.chat('three');
  return server.requests[server.requests.length - 1].body.messages.slice(1).map((m: any) => m.role + (m.tool_calls ? '*' : ''));
};

describe('a history that an app kept', () => {
  it('may be cut anywhere', async () => {
    const plain = ['assistant', 'user', 'assistant', 'user'];
    expect(await sentRoles(chat.slice(-4))).toEqual(plain);
    expect(await sentRoles(chat.slice(-5))).toEqual(plain);
    expect(await sentRoles(chat.slice(-6))).toEqual(['assistant*', 'tool', 'tool', ...plain]);
    expect(await sentRoles(chat.slice(0, 2))).toEqual(['user', 'user']);
    expect(await sentRoles(chat.slice(0, 3))).toEqual(['user', 'user']);
  });

  it('may hold only what the user and the assistant said', async () => {
    expect(await sentRoles(chat.filter((m) => m.role !== 'tool'))).toEqual(['user', 'assistant', 'user', 'assistant', 'user']);
  });

  it('keeps what a provider added to a tool call', async () => {
    const a = gemini();
    a.setHistory(chat);
    expect(a.getHistory()).toEqual(chat);
    await a.chat('three');
    expect(server.requests[0].body.contents[1].parts[0].thoughtSignature).toBe('sig');
  });

  it('can go on with an OpenAI model after Gemini', async () => {
    const db = new MemoryDbAdapter();
    let id = 0;
    for (const { role, content, tool_calls, tool_call_id, name } of chat) {
      await db.saveMessage({ id: String(id++), sessionId: 's', role, content, name, toolCalls: tool_calls, toolCallId: tool_call_id, createdAt: id });
    }
    await agent({ db, sessionId: 's' }).chat('three');
    expect(server.requests[0].body.messages[2].tool_calls).toEqual([call('a'), call('b')]);
  });
});
