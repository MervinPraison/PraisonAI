import { startModelServer } from '../../helpers/http-model-server';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { Agent } from '../../../src/agent/simple';

const LEARNED = 'Prefers metric units';

describe('learn over a real model connection', () => {
  let server: Awaited<ReturnType<typeof startModelServer>>;
  let home: string;
  const before = process.env.PRAISONAI_HOME;
  /** The system prompt of each turn that is not the extraction. */
  let prompts: string[];
  beforeAll(async () => {
    server = await startModelServer((request: any) => {
      const messages = request.body.messages as Array<{ role: string; content: string }>;
      const isTurn = messages[0].role === 'system' && messages[0].content.startsWith('Assist');
      if (isTurn) prompts.push(messages[0].content);
      return { text: isTurn ? 'Fine.' : JSON.stringify({ persona: [LEARNED], insights: [], patterns: [] }) };
    });
  });
  afterAll(() => server.close());
  beforeEach(() => {
    prompts = [];
    home = process.env.PRAISONAI_HOME = fs.mkdtempSync(path.join(os.tmpdir(), 'praisonai-learn-'));
  });
  afterEach(() => {
    if (before === undefined) delete process.env.PRAISONAI_HOME; else process.env.PRAISONAI_HOME = before;
    fs.rmSync(home, { recursive: true, force: true });
  });
  const agent = (learn: any) => new Agent({ name: 'Learner', instructions: 'Assist', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, stream: false, learn });

  it.each([
    ['true', () => true],
    ['a SQLite file', () => ({ mode: 'agentic', backend: 'sqlite', dbUrl: path.join(home, 'learn.db') })],
  ])('a later agent knows what was learned (%s)', async (_name, learn) => {
    await agent(learn()).chat('Remember I prefer metric units');
    await agent(learn()).chat('How tall is Everest?');
    expect(prompts).toHaveLength(2);
    expect(prompts[0]).not.toContain(LEARNED);
    expect(prompts[1]).toContain(LEARNED);
  });

  it('propose waits for approval', async () => {
    const learner = agent('propose');
    await learner.chat('Remember I prefer metric units');
    await learner.chat('How tall is Everest?');
    expect(prompts[1]).not.toContain(LEARNED);
    const manager = learner.getLearnManager()!;
    manager.approveLearning(manager.pendingLearnings[0].id);
    await learner.chat('And K2?');
    expect(prompts[2]).toContain(LEARNED);
  });
});
