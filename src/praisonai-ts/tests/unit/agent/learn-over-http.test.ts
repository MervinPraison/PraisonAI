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
      const own = /^user: I am (\w+)$/m.exec(messages.map(({ content }) => content).join('\n'))?.[1];
      return { text: isTurn ? 'Fine.' : JSON.stringify({ persona: [own ? `Is called ${own}` : LEARNED], insights: [], patterns: [] }) };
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

  describe.each([
    ['the default folder', () => ({ mode: 'agentic' })],
    ['a storePath', () => ({ mode: 'agentic', storePath: path.join(home, 'notes') })],
    ['a SQLite file', () => ({ mode: 'agentic', backend: 'sqlite', dbUrl: path.join(home, 'learn.db') })],
  ])('whom it belongs to, in %s', (_place, learn) => {
    const place = (more: object = {}) => ({ ...learn(), ...more });
    const of = (userId?: string, name: string | undefined = 'Learner', more?: object) => agent(place(more), { name, memory: userId === undefined ? undefined : { userId } });
    /** What the prompt of a later agent has of `Ann`, who spoke to `first`. */
    const later = async (first: Agent, second: Agent) => {
      await first.chat('I am Ann');
      await second.chat('Who am I?');
      return prompts[1].includes('Is called Ann');
    };

    it.each(['ann', 'Ann', '../x', 'a/b', '', 'CON', 'x'.repeat(5000)])('a user finds it again under one name of an agent, and another user does not (%#)', async (id) => {
      expect(await later(of(id), of(id))).toBe(true);
      prompts = [];
      await of('bob').chat('Who am I?');
      await of().chat('Who am I?');
      expect(prompts.join()).not.toContain('Is called');
      for (const folder of ['learn', 'notes', '.']) expect(fs.existsSync(path.join(home, folder, 'x'))).toBe(false);
    });

    it('two agents with names of their own keep it apart, with a user and without', async () => {
      expect(await later(of('ann'), of('ann', 'Other'))).toBe(false);
      prompts = [];
      expect(await later(of(), of(undefined, 'Other'))).toBe(false);
      await of().chat('Who am I?');
      expect(prompts[2]).toContain('Is called Ann');
    });

    it.each(['shared', 'global'])('scope: %s shares it between users', async (scope) => {
      expect(await later(of('ann', 'Learner', { scope }), of('bob', 'Learner', { scope }))).toBe(true);
    });
  });

  it.each([
    ['a storePath', () => ({ storePath: path.join(home, 'notes') }), true],
    ['a SQLite file', () => ({ backend: 'sqlite', dbUrl: path.join(home, 'learn.db') }), true],
    ['a SQLite file that cannot be opened', () => ({ backend: 'sqlite', dbUrl: home }), false],
  ])('agents with neither a name nor a user find what is in %s', async (_place, learn, found) => {
    const nameless = () => agent({ mode: 'agentic', ...learn() }, { name: undefined });
    await nameless().chat('Remember I prefer metric units');
    await nameless().chat('How tall is Everest?');
    expect(prompts[1].includes(LEARNED)).toBe(found);
  });
});
