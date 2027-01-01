/**
 * Computer Use Integration
 * 
 * Provides interfaces for computer use capabilities (browser/desktop control).
 * By default, tools are safe no-ops that require explicit implementation.
 */

import {
  createCLIApprovalPrompt as createToolApprovalPrompt,
  type ToolApprovalRequest,
} from '../ai/tool-approval';
import type { ToolContext } from '../tools/decorator';
import { nodeBuiltin } from '../utils/node-builtin';

export interface ComputerUseConfig {
  /** @deprecated Has no effect: what an agent can control is what your `tools` do. */
  browser?: boolean;
  /** @deprecated Has no effect: what an agent can control is what your `tools` do. */
  desktop?: boolean;
  /** Require human approval for actions (default: true) */
  requireApproval?: boolean;
  /** Save every screenshot in this folder. It is made when it is missing. */
  screenshotDir?: string;
  /**
   * How long one of your functions may take, in ms (default: 30000). `0` sets no
   * limit. `execute` has a limit only when you set this, `wait` never has one.
   * The time a person takes to approve does not count.
   */
  timeout?: number;
  /** Custom tool implementations */
  tools?: Partial<ComputerUseTools>;
}

export interface ComputerUseTools {
  /** Take a screenshot */
  screenshot: () => Promise<ScreenshotResult>;
  /** Click at coordinates */
  click: (x: number, y: number, button?: 'left' | 'right' | 'middle') => Promise<void>;
  /** Double click at coordinates */
  doubleClick: (x: number, y: number) => Promise<void>;
  /** Type text */
  type: (text: string) => Promise<void>;
  /** Press a key or key combination */
  key: (key: string) => Promise<void>;
  /** Move mouse to coordinates */
  moveMouse: (x: number, y: number) => Promise<void>;
  /** Scroll */
  scroll: (direction: 'up' | 'down' | 'left' | 'right', amount?: number) => Promise<void>;
  /** Get screen size */
  getScreenSize: () => Promise<{ width: number; height: number }>;
  /** Wait for a duration */
  wait: (ms: number) => Promise<void>;
  /** Execute a shell command (with approval) */
  execute: (command: string) => Promise<string>;
}

export interface ScreenshotResult {
  /** Base64-encoded image */
  base64: string;
  /** Image width */
  width: number;
  /** Image height */
  height: number;
  /** File path if saved */
  path?: string;
}

export interface ComputerAction {
  type: 'screenshot' | 'click' | 'doubleClick' | 'type' | 'key' | 'moveMouse' | 'scroll' | 'wait' | 'execute';
  params?: any;
  requiresApproval?: boolean;
}

/**
 * Create a Computer Use agent with safe defaults.
 * 
 * @example Basic usage (safe mode - no-op tools)
 * ```typescript
 * import { createComputerUse } from 'praisonai/integrations/computer-use';
 * 
 * const computer = createComputerUse({
 *   requireApproval: true
 * });
 * 
 * // Get tools for use with an agent
 * const tools = computer.getTools();
 * ```
 * 
 * @example With Playwright browser control
 * ```typescript
 * import { chromium } from 'playwright';
 * import { createComputerUse } from 'praisonai/integrations/computer-use';
 * 
 * const browser = await chromium.launch();
 * const page = await browser.newPage();
 * 
 * const computer = createComputerUse({
 *   tools: {
 *     screenshot: async () => {
 *       const buffer = await page.screenshot();
 *       return {
 *         base64: buffer.toString('base64'),
 *         width: 1920,
 *         height: 1080
 *       };
 *     },
 *     click: async (x, y) => {
 *       await page.mouse.click(x, y);
 *     },
 *     type: async (text) => {
 *       await page.keyboard.type(text);
 *     }
 *   }
 * });
 * ```
 */
export function createComputerUse(config: ComputerUseConfig = {}): ComputerUseClient {
  return new ComputerUseClient(config);
}

const DEFAULT_TIMEOUT = 30000, MAX_TIMEOUT = 2 ** 31 - 1, MAX_WAIT = 60000;

export class ComputerUseClient {
  private config: ComputerUseConfig;
  private tools: ComputerUseTools;
  private approvalCallback?: (action: ComputerAction) => Promise<boolean>;

  constructor(config: ComputerUseConfig = {}) {
    this.config = { requireApproval: true, ...config };
    const t: any = config.tools, w = (m: string, ...a: any[]) => console.warn(`Computer Use: ${m} called but no implementation provided`, ...a);
    const noop = (...a: any[]) => (w('action', a), Promise.resolve());
    const out: any = {
      screenshot: t?.screenshot || (async () => (w('screenshot()'), { base64: '', width: 0, height: 0 })),
      getScreenSize: t?.getScreenSize || (async () => ({ width: 1920, height: 1080 })),
      wait: t?.wait || ((ms: number) => new Promise(r => setTimeout(r, ms))),
      execute: t?.execute || (async (cmd: string) => (w('execute()'), `[No-op] Would execute: ${cmd}`)),
    };
    for (const k of 'click doubleClick type key moveMouse scroll'.split(' ')) out[k] = t?.[k] || noop;
    this.tools = out;
  }

  /**
   * Set the approval callback for actions.
   */
  onApproval(cb: (action: ComputerAction) => Promise<boolean>): this { this.approvalCallback = cb; return this; }

  /** Ask for approval, then run one of the user's functions, for no longer than `timeout`. */
  private async perform<T>(type: ComputerAction['type'], params?: Record<string, any>, ms = this.config.timeout ?? DEFAULT_TIMEOUT): Promise<T> {
    const a: ComputerAction = params ? { type, params, requiresApproval: true } : { type };
    if (this.config.requireApproval && !(this.approvalCallback ? await this.approvalCallback(a) : (console.warn('Computer Use: Action requires approval but no callback set', a), false)))
      throw new Error(`${type[0].toUpperCase()}${type.slice(1)} action denied`);
    return this.limited(type, () => (this.tools[type] as (...x: any[]) => Promise<T>)(...(params ? Object.values(params) : [])), ms);
  }

  private async limited<T>(name: string, run: () => Promise<T>, ms = this.config.timeout ?? DEFAULT_TIMEOUT): Promise<T> {
    if (!(ms > 0 && ms <= MAX_TIMEOUT)) return run();
    let t: ReturnType<typeof setTimeout> | undefined;
    try {
      return await Promise.race([run(), new Promise<never>((_, rej) => {
        t = setTimeout(() => rej(new Error(`Computer Use: ${name} did not finish within ${ms} ms (option "timeout"). It may still be running.`)), ms);
        (t as { unref?: () => void }).unref?.();
      })]);
    } finally { clearTimeout(t); }
  }

  /** Write a screenshot to `screenshotDir`; returns the path. */
  private async save(b64: string, dir: string): Promise<string> {
    const [{ promises: fs }, path, { randomUUID }] = await Promise.all([nodeBuiltin('fs'), nodeBuiltin('path'), nodeBuiltin('crypto')]);
    const b = Buffer.from(b64.replace(/^data:[^,]*,/, ''), 'base64');
    const f = path.join(dir, `screenshot-${new Date().toISOString().replace(/[:.]/g, '-')}-${randomUUID().slice(0, 8)}.${b[0] === 0xff ? 'jpg' : b.toString('latin1', 8, 12) === 'WEBP' ? 'webp' : 'png'}`);
    await fs.mkdir(dir, { recursive: true });
    // A screen can show private things: only the user may read the file.
    await fs.writeFile(f, b, { mode: 0o600 });
    return f;
  }

  /**
   * Take a screenshot. With `screenshotDir` it is saved there, and `path` says where.
   */
  async screenshot(): Promise<ScreenshotResult> {
    const r = await this.perform<ScreenshotResult>('screenshot');
    const d = this.config.screenshotDir;
    return !d || !r.base64 || r.path ? r : { ...r, path: await this.save(r.base64, d) };
  }

  /**
   * Click at coordinates.
   */
  click(x: number, y: number, button: 'left' | 'right' | 'middle' = 'left'): Promise<void> { return this.perform('click', { x, y, button }); }

  /**
   * Double click at coordinates.
   */
  doubleClick(x: number, y: number): Promise<void> { return this.perform('doubleClick', { x, y }); }

  /**
   * Move the mouse to coordinates.
   */
  moveMouse(x: number, y: number): Promise<void> { return this.perform('moveMouse', { x, y }); }

  /**
   * Scroll.
   */
  scroll(direction: 'up' | 'down' | 'left' | 'right', amount?: number): Promise<void> { return this.perform('scroll', { direction, amount }); }

  /**
   * Type text.
   */
  type(text: string): Promise<void> { return this.perform('type', { text }); }

  /**
   * Press a key.
   */
  key(key: string): Promise<void> { return this.perform('key', { key }); }

  /**
   * Execute a command.
   */
  execute(command: string): Promise<string> { return this.perform('execute', { command }, this.config.timeout ?? 0); }

  /**
   * Get tools for use with an agent.
   * An Agent takes them as a list: `tools: Object.values(computer.getTools())`.
   * `parallel: false`: there is one screen, so an Agent runs them one by one, in order.
   * Double click, mouse move, wait and screen size are there when you supplied the function.
   */
  getTools(): Record<string, any> {
    const t = this.config.tools ?? {};
    const s = (d?: string, e?: string[]) => ({ type: 'string', ...(d && { description: d }), ...(e && { enum: e }) });
    const n = (d: string) => ({ type: 'number', description: d });
    const xy = ['x', 'y'], pt = { x: n('X coordinate'), y: n('Y coordinate') };
    const ok = (fn: (a: any) => Promise<unknown>, v: string) => async (a: any) => (await fn(a), `${v} successfully`);
    const out: Record<string, any> = {};
    for (const [on, k, description, properties, required, execute] of [
      [1, 'screenshot', 'Take a screenshot of the current screen', {}, 0, async (_a?: unknown, c?: ToolContext) => {
        const r = await this.screenshot();
        if (r.base64) c?.addPicture?.({ type: 'image', image: r.base64 });
        return JSON.stringify({ width: r.width, height: r.height, hasImage: !!r.base64 });
      }],
      [1, 'click', 'Click at specific coordinates on the screen', { ...pt, button: s('Mouse button', ['left', 'right', 'middle']) }, xy, ok(a => this.click(a.x, a.y, a.button), 'Clicked')],
      [1, 'type', 'Type text using the keyboard', { text: s('Text to type') }, ['text'], ok(a => this.type(a.text), 'Typed')],
      [1, 'key', 'Press a key or key combination (e.g., "Enter", "Control+C")', { key: s('Key or key combination to press') }, ['key'], ok(a => this.key(a.key), 'Key pressed')],
      [1, 'scroll', 'Scroll the screen', { direction: s('', ['up', 'down', 'left', 'right']), amount: n('Scroll amount in pixels') }, ['direction'], ok(a => this.scroll(a.direction, a.amount), 'Scrolled')],
      [1, 'execute', 'Execute a shell command (requires approval)', { command: s('Shell command to execute') }, ['command'], (a: any) => this.execute(a.command)],
      [t.doubleClick, 'double_click', 'Double click at specific coordinates on the screen', pt, xy, ok(a => this.doubleClick(a.x, a.y), 'Double clicked')],
      [t.moveMouse, 'move_mouse', 'Move the mouse to specific coordinates without clicking', pt, xy, ok(a => this.moveMouse(a.x, a.y), 'Moved')],
      [t.wait, 'wait', `Wait, for example until a page has loaded (at most ${MAX_WAIT} ms)`, { ms: n('Milliseconds to wait') }, ['ms'], async ({ ms }: { ms: number }) => { const v = Math.min(Math.max(+ms || 0, 0), MAX_WAIT); await this.tools.wait(v); return `Waited ${v} ms`; }],
      [t.getScreenSize, 'screen_size', 'Get the width and height of the screen in pixels', {}, 0, async () => JSON.stringify(await this.limited('getScreenSize', () => this.tools.getScreenSize()))],
    ] as const) {
      if (on) out[`computer_${k}`] = { name: `computer_${k}`, parallel: false, description, parameters: { type: 'object', properties, ...(required && { required }) }, execute };
    }
    return out;
  }
}

/**
 * Create an approval prompt for CLI usage. It asks about computer actions and
 * about ordinary tool calls, so it also works with
 * `getApprovalManager().onApprovalRequest(createCLIApprovalPrompt())`.
 */
export function createCLIApprovalPrompt(
  options?: Parameters<typeof createToolApprovalPrompt>[0]
): (request: ComputerAction | ToolApprovalRequest, context?: { signal?: AbortSignal }) => Promise<boolean> {
  return (req, ctx) => ('toolName' in req
    ? createToolApprovalPrompt(options)(req, ctx)
    : createToolApprovalPrompt({
        promptMessage: () => `\n⚠️  Approve action: ${req.type}${req.params ? `: ${JSON.stringify(req.params)}` : ''}? (y/n) `,
        ...options, input: options?.input ?? process.stdin,
      })({ requestId: '', toolInvocationId: '', toolName: req.type, input: req.params, timestamp: Date.now() }, ctx));
}

/**
 * Create a Computer Use agent with human-in-the-loop approval.
 * 
 * @example
 * ```typescript
 * import { Agent } from 'praisonai';
 * import { createComputerUseAgent } from 'praisonai/integrations/computer-use';
 * 
 * const agent = await createComputerUseAgent({
 *   instructions: 'You can control the computer to help the user',
 *   approvalMode: 'cli' // or 'auto' for no approval
 * });
 * 
 * await agent.chat('Open a browser and search for AI news');
 * ```
 */
export async function createComputerUseAgent(options: {
  instructions?: string;
  model?: string;
  approvalMode?: 'cli' | 'auto' | 'custom';
  onApproval?: (action: ComputerAction) => Promise<boolean>;
  tools?: Partial<ComputerUseTools>;
  timeout?: number;
  screenshotDir?: string;
}): Promise<any> {
  const { Agent } = await import('../agent/simple');
  const { instructions, model, approvalMode: m, onApproval, tools, timeout, screenshotDir } = options;
  const c = createComputerUse({ requireApproval: m !== 'auto', tools, timeout, screenshotDir });
  const cb = m === 'cli' ? createCLIApprovalPrompt() : m === 'custom' && onApproval;
  if (cb) c.onApproval(cb);
  return new Agent({
    instructions: instructions || 'You are a computer use assistant. You can take screenshots, click, type, and execute commands to help the user.',
    llm: model || 'gpt-6-luna',
    tools: Object.values(c.getTools()),
  });
}
