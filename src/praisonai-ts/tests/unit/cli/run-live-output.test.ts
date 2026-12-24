import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import { execute } from '../../../src/cli/commands/run';

/** `praisonai-ts run`, with the model on a real local socket. */
describe('the run command', () => {
  let server: ModelServer;
  let printed: string;
  const saved = { ...process.env };

  beforeEach(() => {
    printed = '';
    const keep = (chunk: unknown) => { printed += String(chunk); return true; };
    jest.spyOn(process.stdout, 'write').mockImplementation(keep as never);
    jest.spyOn(console, 'log').mockImplementation((line = '') => { keep(`${line}\n`); });
  });
  afterEach(async () => {
    jest.restoreAllMocks();
    process.env = { ...saved };
    await server.close();
  });

  const serve = async (chunks: Iterable<string> | AsyncIterable<string>) => {
    server = await startModelServer(() => ({ chunks }));
    process.env.OPENAI_API_KEY = 'test';
    process.env.OPENAI_BASE_URL = server.url;
  };

  it('shows the answer while it arrives, and once', async () => {
    let finish!: () => void;
    const rest = new Promise<void>((resolve) => { finish = resolve; });
    await serve((async function* () { yield 'first '; await rest; yield 'last'; })());

    const run = execute(['say it'], { model: 'gpt-4o-mini' });
    for (let i = 0; i < 100 && !printed.includes('first'); i++) await new Promise((r) => setTimeout(r, 10));
    const early = printed;
    finish();
    await run;

    expect(early).toBe('first ');
    expect(printed).toBe('first last\n');
  });

  it.each([
    ['text', (out: string) => expect(out).toBe('one two\n')],
    ['json', (out: string) => expect(JSON.parse(out).data.result).toBe('one two')],
  ] as const)('prints only the %s output when asked for it', async (output, check) => {
    await serve(['one ', 'two']);
    await execute(['say it'], { model: 'gpt-4o-mini', output });
    check(printed);
  });
});
