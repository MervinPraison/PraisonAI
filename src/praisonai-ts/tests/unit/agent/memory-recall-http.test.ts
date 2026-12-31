/**
 * An Agent finds what it was told, in its memory and in its files, for a
 * question asked in normal words. Checked on the request that a real local
 * model server receives.
 */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { startChroma } from '../../helpers/vector-servers';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { Agent } from '../../../src/agent/simple';
import { AgentTeam } from '../../../src/agent/team';
import { Task } from '../../../src/agent/types';
import { Memory } from '../../../src/memory/memory';

let server: ModelServer;
let dir: string;
beforeEach(async () => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'recall-'));
  server = await startModelServer(() => ({ text: 'Noted.' }));
});
afterEach(async () => {
  await server.close();
  fs.rmSync(dir, { recursive: true, force: true });
});

const agent = (options: object) =>
  new Agent({ instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, stream: false, verbose: false, ...options });
/** The system prompt of the last request. */
const system = (): string => {
  const { messages } = server.requests[server.requests.length - 1].body as { messages: Array<{ role: string; content: string }> };
  return messages.filter((m) => m.role === 'system').map((m) => m.content).join('\n');
};

describe('memory', () => {
  it('in a file: a new agent answers from what an earlier one was told', async () => {
    const memory = path.join(dir, 'memory.jsonl');
    await agent({ memory }).chat('My dog is called Rex');
    await agent({ memory }).chat('What is my dog called?');
    expect(system()).toContain('Relevant memories:\n- (user) My dog is called Rex');
  });

  it('memory: true finds it too, and leaves an unrelated question alone', async () => {
    const one = agent({ memory: true });
    await one.chat('My dog is called Rex');
    await one.chat('What is my dog called?');
    expect(system()).toContain('- (user) My dog is called Rex');
    await one.chat('How tall is Mount Everest?');
    expect(system()).not.toContain('Relevant memories');
  });

  it('a question asked many times does not push the answer out', async () => {
    const memory = path.join(dir, 'memory.jsonl');
    await agent({ memory }).chat('My dog is called Rex');
    for (let day = 0; day < 12; day++) await agent({ memory }).chat('What is my dog called?');
    expect(system()).toContain('- (user) My dog is called Rex');
    expect(system()).not.toContain('What is my dog called?');
  });

  it.each(['memory', 'chroma'])('embeds the prompt once for knowledge, for %s and to save it', async (kind) => {
    const asked: string[] = [];
    let fail = true;
    const embeddingProvider = {
      async embed(text: string) {
        if (fail) { fail = false; throw new Error('busy'); }
        asked.push(text);
        return [1, text.length];
      },
      async embedBatch(texts: string[]) { return texts.map((text) => [1, text.length]); },
    };
    const chroma = await startChroma();
    try {
      const memory = kind === 'memory' ? { embeddingProvider }
        : { backend: 'chroma', userId: 'u1', embeddingProvider, config: { path: chroma.url } };
      const one = agent({ memory, knowledge: { sources: ['Refunds take 5 days.'], embeddingProvider } });
      await one.chat('Hello.');
      asked.length = 0;
      await one.chat('Who are you?');
      expect(asked).toEqual(['Who are you?']); // the answer was "Noted." before
      expect(system()).toContain('Hello.');
    } finally {
      await chroma.close();
    }
  });

  it.each(['team', 'task'])('a %s does not send the long answers of earlier tasks again in full', async (owner) => {
    const store = new Memory();
    await store.add(`${'Nothing to see here. '.repeat(1000)}Taxes on electric cars are low. ${'More of the same. '.repeat(1000)}`, 'assistant');
    const task = new Task({ name: 't', description: 'Explain the taxes on electric cars', expected_output: 'text', ...(owner === 'task' ? { memory: store } : {}) });
    await new AgentTeam({ agents: [agent({ name: 'A' })], tasks: [task], verbose: false, ...(owner === 'team' ? { memory: store } : {}) }).start();
    const sent = JSON.stringify(server.requests[server.requests.length - 1].body);
    expect(sent).toContain('Taxes on electric cars are low.');
    expect(sent.length).toBeLessThan(5000);
  });

  it('a long memory gives its best passages', async () => {
    const memory = path.join(dir, 'memory.jsonl');
    await agent({ memory }).chat(`${'Nothing to see here. '.repeat(1000)}My dog is called Rex. ${'More of the same. '.repeat(1000)}`);
    await agent({ memory }).chat('What is my dog called?');
    expect(system()).toContain('My dog is called Rex.');
    expect(system().length).toBeLessThan(5000);
  });
});

describe('knowledge from a folder', () => {
  const answer = 'Customers may return items within 47 days.';
  const embedded: string[] = [];
  const embedder = (fails = false) => {
    const embed = async (text: string) => {
      embedded.push(text);
      if (fails && text.includes('bad')) throw new Error('refused');
      return /return|refund/i.test(text) ? [0.4, 1] : [1, 0]; // similarity to the question is 1 or 0.37
    };
    return { embed, embedBatch: (texts: string[]) => Promise.all(texts.map(embed)) };
  };
  beforeEach(() => {
    embedded.length = 0;
    fs.writeFileSync(path.join(dir, 'returns.md'), answer);
    fs.writeFileSync(path.join(dir, 'team.md'), 'Priya runs the support team.');
    fs.writeFileSync(path.join(dir, 'empty.md'), '\n');
  });

  it('is ranked by keywords without an embedder', async () => {
    await agent({ knowledge: dir }).chat('How long does a customer have to return an item?');
    expect(system()).toContain(`Relevant knowledge:\n[1] ${answer}`);
    expect(system()).not.toContain('Priya');
  });

  it('uses the embedder when there is one', async () => {
    const one = agent({ knowledge: { sources: [dir], embeddingProvider: embedder() } });
    await one.chat('Can I get a refund?');
    expect(system()).toContain(`[1] ${answer}`);
    expect(embedded).toEqual([answer, 'Priya runs the support team.', 'Can I get a refund?']);
  });

  it('embeds a long file in pieces, and goes on when one file is refused', async () => {
    const long = `${'Nothing to see here. '.repeat(1000)}A refund takes 5 days. ${'More of the same. '.repeat(1000)}`;
    fs.writeFileSync(path.join(dir, 'long.md'), long);
    fs.writeFileSync(path.join(dir, 'other.md'), 'bad file');
    await agent({ knowledge: { sources: [dir], topK: 2, embeddingProvider: embedder(true) } }).chat('Can I get a refund?');
    expect(Math.max(...embedded.map((text) => text.length))).toBeLessThanOrEqual(3200);
    expect(embedded.join('')).toContain(long);
    expect(system()).toContain('A refund takes 5 days.');
    expect(system()).toContain(answer);
    expect(system().length).toBeLessThan(5000);
  });
});
