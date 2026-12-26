import { Agent } from '../../../src/agent/simple';
import { sleep, until } from '../../helpers/wait';

/** Warnings come a little later: waits for as many as there have to be, and then for one too many. */
const settle = async (count = 0) => {
  await until(() => warned.length >= count);
  await sleep(20);
};
let warned: string[];
const silent = process.env.PRAISONAI_PARITY_SILENT;
beforeEach(() => {
  delete process.env.PRAISONAI_PARITY_SILENT;
  warned = [];
  jest.spyOn(console, 'warn').mockImplementation((text) => { warned.push(String(text)); });
});
afterEach(() => {
  jest.restoreAllMocks();
  if (silent !== undefined) process.env.PRAISONAI_PARITY_SILENT = silent;
});

/** Such options were accepted in silence. */
it.each([
  ['security', true, /"security".*approval, guardrails or sandbox/],
  ['middleware', [], /"middleware".*hooks/],
  ['max_iterations', 3, /"max_iterations".*Did you mean maxIterations\?/],
  ['guardrials', 'x', /"guardrials".*Did you mean guardrails\?/],
  ['max_tokens', 3, /"max_tokens".*llm: \{ model, maxTokens \}/],
  ['prompt_caching', true, /"prompt_caching".*llm: \{ model, promptCaching \}/],
  ['messages', [], /"messages".*setHistory/],
  ['zzzzzz', 1, /"zzzzzz".*Options: .*instructions/],
  ['rules', 'Be polite', /rules has no effect.*instructions/],
])('says once that %s does nothing', async (name, value, text) => {
  for (let i = 0; i < 2; i++) new Agent({ [name]: value } as any);
  await settle(1);
  expect(warned).toEqual([expect.stringMatching(text)]);
});

it('says nothing about valid options, names of the connection, unset ones, or those of a subclass', async () => {
  class Mine extends Agent {}
  new Agent({ instructions: 'x', rules: true, web: false, approval: true, retry: true, context: true, skills: [], api_key: 'k', base_url: 'http://127.0.0.1:1', security: undefined } as any);
  new Mine({ instructions: 'x', colour: 'red' } as any);
  await settle();
  expect(warned).toEqual([]);
});

it('refuses an unknown autonomy, which would let every tool run without asking', () => {
  expect(() => new Agent({ autonomy: 'sugest' })).toThrow(/Invalid autonomy "sugest".*suggest, auto_edit, full_auto/);
  expect(() => new Agent({ autonomy: 'full-auto' })).not.toThrow();
});
