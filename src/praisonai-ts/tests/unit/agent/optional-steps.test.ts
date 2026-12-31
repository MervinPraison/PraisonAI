/** An optional part of a turn is loaded by the first turn that uses it, and by no other. */
import { startModelServer } from '../../helpers/http-model-server';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const STEPS = [
  'agent/features/agent-memory', 'agent/features/attached-tools', 'agent/features/knowledge-search', 'agent/features/learning',
  'agent/features/output-checks', 'agent/features/reflection', 'agent/features/self-improve', 'guardrails/llm-guardrail', 'planning/index',
];

describe('optional steps of a turn', () => {
  let server: Awaited<ReturnType<typeof startModelServer>>;
  let home: string;
  beforeAll(async () => {
    server = await startModelServer(() => ({ text: '{"steps":[{"description":"one"}],"satisfactory":"yes","score":10,"passed":true}' }));
    home = fs.mkdtempSync(path.join(os.tmpdir(), 'praisonai-steps-'));
  });
  afterAll(async () => {
    await server.close();
    fs.rmSync(home, { recursive: true, force: true });
  });
  afterEach(() => { for (const step of STEPS) jest.dontMock(`../../../src/${step}`); });

  it.each<[string, () => object, string[]]>([
    ['no option', () => ({}), []],
    ['options that are off', () => ({ memory: false, knowledge: false, learn: false, reflection: false, selfImprove: false, planning: false, rules: false, web: false }), []],
    ['memory', () => ({ memory: true }), ['agent/features/agent-memory']],
    ['knowledge', () => ({ knowledge: true }), ['agent/features/knowledge-search']],
    ['learn', () => ({ name: 'L', learn: { mode: 'disabled', storePath: home } }), ['agent/features/learning']],
    ['reflection', () => ({ reflection: true }), ['agent/features/reflection']],
    ['selfImprove', () => ({ selfImprove: true }), ['agent/features/self-improve']],
    ['planning', () => ({ planning: true }), ['planning/index']],
    ['a guardrail', () => ({ guardrails: () => ({ status: 'passed' }) }), ['agent/features/output-checks']],
    ['a guardrail in words', () => ({ guardrails: 'Be polite' }), ['agent/features/output-checks', 'guardrails/llm-guardrail']],
    ['toolsets', () => ({ toolsets: ['coding'] }), ['agent/features/attached-tools']],
  ])('%s', async (_name, options, expected) => {
    jest.resetModules();
    const loaded = new Set<string>();
    for (const step of STEPS) {
      jest.doMock(`../../../src/${step}`, () => {
        loaded.add(step);
        return jest.requireActual(`../../../src/${step}`);
      });
    }
    const { Agent } = await import('../../../src/agent/simple');
    const agent = new Agent({
      instructions: 'x', llm: 'gpt-4o-mini', apiKey: 'test', baseURL: server.url, stream: false, verbose: false, ...options(),
    });
    expect([...loaded]).toEqual([]);
    await agent.chat('hi');
    expect([...loaded].sort()).toEqual(expected);
  });
});
