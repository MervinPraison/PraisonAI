import { startModelServer } from '../../helpers/http-model-server';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { Agent } from '../../../src/agent/simple';
import { Logger } from '../../../src/utils/logger';
import { removeFolder } from '../../helpers/remove-folder';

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
    removeFolder(home);
  });
  const agent = (learn: any, more: object = {}) => new Agent({ name: 'Learner', instructions: 'Assist', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, stream: false, learn, ...more });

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

  it('a store that could not be opened is tried again by the next turn', async () => {
    const folder = path.join(home, 'notes');
    fs.writeFileSync(folder, 'a file where the folder has to be');
    const learner = agent({ mode: 'agentic', storePath: path.join(folder, 'learn.json') });
    const failed = await Promise.allSettled([learner.chat('one'), learner.chat('two')]);
    expect(failed.map(({ status }) => status)).toEqual(['rejected', 'rejected']);
    fs.rmSync(folder);
    await expect(learner.chat('three')).resolves.toBe('Fine.');
  });

  it('says once that an object without a mode learns nothing, and that proposeSkills does nothing', () => {
    const warn = jest.spyOn(Logger, 'warn').mockResolvedValue(undefined as never);
    try {
      for (let i = 0; i < 2; i++) agent({ nudgeInterval: 5, proposeSkills: true });
      agent({ mode: 'disabled' });
      const said = warn.mock.calls.map(([text]) => text);
      expect(said).toEqual([expect.stringMatching(/learn has no `mode`.*"agentic"/), expect.stringMatching(/proposeSkills does nothing.*selfImprove/)]);
    } finally {
      warn.mockRestore();
    }
  });

  it('without a name: finds what it learned by the userId of its memory, and else says once that it will not', async () => {
    const warn = jest.spyOn(Logger, 'warnAlways').mockResolvedValue(undefined as never);
    const nameless = (memory?: object) => agent(true, { name: undefined, memory });
    try {
      for (const question of ['Remember I prefer metric units', 'How tall is Everest?']) await nameless({ userId: 'ana' }).chat(question);
      expect(prompts[1]).toContain(LEARNED);
      expect(warn).not.toHaveBeenCalled();
      for (const question of ['Remember I prefer metric units', 'How tall is Everest?']) await nameless().chat(question);
      expect(prompts[3]).not.toContain(LEARNED);
      expect(warn.mock.calls).toEqual([[expect.stringMatching(/without a `name` learns under a random one/)]]);
    } finally {
      warn.mockRestore();
    }
  });

  it("memory: 'learn' keeps memories in a file and learns, as in Python", async () => {
    const cwd = process.cwd();
    process.chdir(home);
    try {
      const both = () => agent(undefined, { memory: { backend: 'learn', userId: 'ana' } });
      await both().chat('Remember I prefer metric units');
      await both().chat('Which units do I prefer?');
      expect(prompts[1]).toContain(`- ${LEARNED}`);
      expect(fs.readFileSync('.praisonai/memory/ana.jsonl', 'utf8')).toContain('metric units');
    } finally {
      process.chdir(cwd);
    }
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
