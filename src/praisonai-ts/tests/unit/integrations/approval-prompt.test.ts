import { PassThrough } from 'stream';
import { createCLIApprovalPrompt } from '../../../src/integrations/computer-use';
import { createCLIApprovalPrompt as createToolPrompt } from '../../../src/ai/tool-approval';

/** The root export serves both computer use and ordinary tools. */
describe('the approval prompt exported from the package root', () => {
  const request = { requestId: 'r', toolInvocationId: 't', toolName: 'wipe', input: { disk: 1 }, timestamp: 0 };
  const stdin = Object.getOwnPropertyDescriptor(process, 'stdin')!;
  let input: PassThrough;
  let shown: string;
  beforeEach(() => {
    input = new PassThrough();
    shown = '';
    Object.defineProperty(process, 'stdin', { configurable: true, value: input });
    jest.spyOn(process.stdout, 'write').mockImplementation(((text: string) => { shown += text; return true; }) as never);
    jest.spyOn(console, 'log').mockImplementation(() => undefined);
    jest.spyOn(console, 'warn').mockImplementation(() => undefined);
  });
  afterEach(() => {
    jest.restoreAllMocks();
    Object.defineProperty(process, 'stdin', stdin);
  });

  it('names an ordinary tool and its input, exactly as the tool prompt does', async () => {
    (input as any).isTTY = true;
    const texts: string[] = [];
    for (const create of [createCLIApprovalPrompt, createToolPrompt]) {
      shown = '';
      const answer = create()(request);
      await new Promise((r) => setTimeout(r, 5));
      input.write('y\n');
      await expect(answer).resolves.toBe(true);
      texts.push(shown);
    }
    expect(texts[0]).toContain('wipe');
    expect(texts[0]).toContain('"disk": 1');
    expect(texts[0]).toBe(texts[1]);
  });

  it('refuses an ordinary tool at once without a terminal', async () => {
    await expect(createCLIApprovalPrompt()(request)).resolves.toBe(false);
    expect(shown).toBe('');
  });

  it('still asks about a computer action, and takes the answer from a pipe', async () => {
    const answer = createCLIApprovalPrompt()({ type: 'click', params: { x: 1, y: 2 } });
    await new Promise((r) => setTimeout(r, 5));
    input.write('yes\n');
    await expect(answer).resolves.toBe(true);
    expect(shown).toContain('Approve action: click: {"x":1,"y":2}?');
  });

  it('takes the end of the input as a no', async () => {
    const answer = createCLIApprovalPrompt()({ type: 'screenshot' });
    input.end();
    await expect(answer).resolves.toBe(false);
  });
});
