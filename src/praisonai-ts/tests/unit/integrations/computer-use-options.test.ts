/** Options wired on createComputerUse: timeout, screenshotDir, browser, desktop (JS-07). */
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { createComputerUse } from '../../../src/integrations/computer-use';

const PNG = 'iVBORw0KGgo=';

describe('createComputerUse options (JS-07)', () => {
  let tmpDir: string;
  beforeEach(() => {
    tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'computer-use-test-'));
  });
  afterEach(() => {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  });

  describe('timeout', () => {
    it('rejects slow actions with a timeout error', async () => {
      const slow = () => new Promise<never>(() => {});
      const computer = createComputerUse({
        requireApproval: false,
        timeout: 30,
        tools: {
          screenshot: slow,
          click: slow,
          type: slow,
          key: slow,
          scroll: slow,
          execute: slow,
        },
      });

      await expect(computer.screenshot()).rejects.toThrow(/timed out/i);
      await expect(computer.click(1, 2)).rejects.toThrow(/timed out/i);
      await expect(computer.type('hi')).rejects.toThrow(/timed out/i);
      await expect(computer.key('Enter')).rejects.toThrow(/timed out/i);
      await expect(computer.getTools().computer_scroll.execute({ direction: 'down' })).rejects.toThrow(/timed out/i);
      await expect(computer.execute('echo hi')).rejects.toThrow(/timed out/i);
    });

    it('clears timeout timers when actions finish quickly', async () => {
      const computer = createComputerUse({
        requireApproval: false,
        timeout: 5000,
        tools: {
          click: async () => undefined,
          execute: async (cmd) => `ran:${cmd}`,
        },
      });
      await expect(computer.click(10, 20)).resolves.toBeUndefined();
      await expect(computer.execute('ok')).resolves.toBe('ran:ok');
    });
  });

  describe('screenshotDir', () => {
    it('creates directory, writes decoded base64 image, and sets result.path', async () => {
      const nested = path.join(tmpDir, 'nested', 'shots');
      const computer = createComputerUse({
        requireApproval: false,
        screenshotDir: nested,
        tools: {
          screenshot: async () => ({ base64: PNG, width: 3, height: 2 }),
        },
      });

      const res = await computer.screenshot();
      expect(res.path).toBeDefined();
      expect(res.path!.startsWith(nested)).toBe(true);
      expect(fs.existsSync(res.path!)).toBe(true);
      expect(fs.readFileSync(res.path!).toString('base64')).toBe(PNG);
    });

    it('supports data URI base64 and preserves existing path when already set', async () => {
      const computer = createComputerUse({
        requireApproval: false,
        screenshotDir: tmpDir,
        tools: {
          screenshot: async () => ({ base64: `data:image/jpeg;base64,${PNG}`, width: 3, height: 2 }),
        },
      });
      const res = await computer.screenshot();
      expect(res.path).toMatch(/\.jpg$/);
      expect(fs.readFileSync(res.path!).toString('base64')).toBe(PNG);

      const preset = createComputerUse({
        requireApproval: false,
        screenshotDir: tmpDir,
        tools: {
          screenshot: async () => ({ base64: PNG, width: 3, height: 2, path: '/already/saved.png' }),
        },
      });
      expect((await preset.screenshot()).path).toBe('/already/saved.png');
    });

    it('normalizes svg+xml to .svg and does not set path if write fails', async () => {
      const svg = Buffer.from('<svg></svg>').toString('base64');
      const computer = createComputerUse({
        requireApproval: false,
        screenshotDir: tmpDir,
        tools: {
          screenshot: async () => ({ base64: `data:image/svg+xml;base64,${svg}`, width: 10, height: 10 }),
        },
      });
      const res = await computer.screenshot();
      expect(res.path).toMatch(/\.svg$/);
      expect(fs.existsSync(res.path!)).toBe(true);

      // Passing a regular file as screenshotDir forces mkdir/writeFile failure; result.path must stay unset
      const blockingFile = path.join(tmpDir, 'not-a-dir');
      fs.writeFileSync(blockingFile, 'x');
      const sharedResult: { base64: string; width: number; height: number; path?: string } = { base64: PNG, width: 3, height: 2 };
      const failing = createComputerUse({
        requireApproval: false,
        screenshotDir: blockingFile,
        tools: { screenshot: async () => sharedResult },
      });
      await expect(failing.screenshot()).rejects.toThrow();
      expect(sharedResult.path).toBeUndefined();
    });
  });

  describe('browser and desktop capability flags', () => {
    it('defaults to both browser and desktop enabled when omitted', () => {
      const computer = createComputerUse({ requireApproval: false });
      expect((computer as any).getCapabilities()).toEqual({ browser: true, desktop: true, mode: 'both' });
      expect(Object.keys(computer.getTools())).toContain('computer_execute');
    });

    it('enforces desktop: false by rejecting execute and omitting computer_execute tool', async () => {
      const computer = createComputerUse({
        requireApproval: false,
        desktop: false,
        tools: {
          screenshot: async () => ({ base64: '', width: 10, height: 10 }),
          execute: async () => 'should not run',
        },
      });
      expect((computer as any).getCapabilities()).toEqual({ browser: true, desktop: false, mode: 'browser' });
      await expect(computer.execute('ls')).rejects.toThrow(/desktop/i);
      expect(computer.getTools().computer_execute).toBeUndefined();
      await expect(computer.screenshot()).resolves.toMatchObject({ width: 10, height: 10 });
    });

    it('enforces browser: false cleanly and exposes desktop-only capability mode', async () => {
      const computer = createComputerUse({
        requireApproval: false,
        browser: false,
        tools: {
          execute: async (cmd) => `ok:${cmd}`,
        },
      });
      expect((computer as any).getCapabilities()).toEqual({ browser: false, desktop: true, mode: 'desktop' });
      expect(() => (computer as any).assertCapability('browser')).toThrow(/browser/i);
      await expect(computer.execute('uname')).resolves.toBe('ok:uname');
    });

    it('rejects all actions when both browser and desktop are false', async () => {
      const computer = createComputerUse({
        requireApproval: false,
        browser: false,
        desktop: false,
      });
      expect((computer as any).getCapabilities()).toEqual({ browser: false, desktop: false, mode: 'none' });
      expect(Object.keys(computer.getTools())).toEqual([]);
      await expect(computer.screenshot()).rejects.toThrow(/disabled/i);
      await expect(computer.click(1, 1)).rejects.toThrow(/disabled/i);
      await expect(computer.type('a')).rejects.toThrow(/disabled/i);
      await expect(computer.key('Enter')).rejects.toThrow(/disabled/i);
      await expect(computer.execute('ls')).rejects.toThrow(/disabled/i);
    });
  });
});
