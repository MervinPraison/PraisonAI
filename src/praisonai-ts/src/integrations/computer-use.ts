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
  /** Enable browser control */
  browser?: boolean;
  /** Enable desktop control */
  desktop?: boolean;
  /** Require human approval for actions (default: true) */
  requireApproval?: boolean;
  /** Screenshot directory */
  screenshotDir?: string;
  /** Action timeout in ms (default: 30000) */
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
 *   browser: true,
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

export interface ComputerUseCapabilities {
  browser: boolean;
  desktop: boolean;
  mode: 'both' | 'browser' | 'desktop' | 'none';
}

export class ComputerUseClient {
  private config: ComputerUseConfig;
  private tools: ComputerUseTools;
  private approvalCallback?: (action: ComputerAction) => Promise<boolean>;

  constructor(config: ComputerUseConfig = {}) {
    const browser = config.browser ?? config.desktop !== true;
    const desktop = config.desktop ?? config.browser !== true;
    this.config = { requireApproval: true, timeout: 30000, ...config, browser, desktop };
    const t = config.tools as Record<string, any> | undefined;
    const w = (m: string, ...a: any[]) => console.warn(`Computer Use: ${m} called but no implementation provided`, ...a);
    const noop = (...a: any[]) => (w('action', a), Promise.resolve());
    const out: Record<string, any> = {
      screenshot: t?.screenshot || (async () => (w('screenshot()'), { base64: '', width: 0, height: 0 })),
      getScreenSize: t?.getScreenSize || (async () => ({ width: 1920, height: 1080 })),
      wait: t?.wait || ((ms: number) => new Promise(r => setTimeout(r, ms))),
      execute: t?.execute || (async (cmd: string) => (w('execute()'), `[No-op] Would execute: ${cmd}`)),
    };
    for (const k of 'click doubleClick type key moveMouse scroll'.split(' ')) out[k] = t?.[k] || noop;
    this.tools = out as ComputerUseTools;
  }

  /**
   * Return the resolved browser/desktop capability flags and mode.
   */
  getCapabilities(): ComputerUseCapabilities {
    const browser = !!this.config.browser, desktop = !!this.config.desktop;
    return { browser, desktop, mode: browser && desktop ? 'both' : browser ? 'browser' : desktop ? 'desktop' : 'none' };
  }

  /**
   * Return a read-only snapshot of the resolved configuration.
   */
  getConfig(): Readonly<ComputerUseConfig> { return { ...this.config }; }

  /**
   * Ensure the required capability (`browser`, `desktop`, or either for shared screen actions) is enabled.
   */
  assertCapability(req: 'browser' | 'desktop' | 'any', action?: string): void {
    const { browser, desktop } = this.getCapabilities();
    const why = req === 'desktop' && !desktop ? 'desktop control is'
      : req === 'browser' && !browser ? 'browser control is'
      : req === 'any' && !browser && !desktop ? 'both browser and desktop control are' : '';
    if (why) throw new Error(`Computer Use: ${action || 'Action'} is disabled (${why} disabled)`);
  }

  /**
   * Run a computer action with capability check, approval gate, and configured timeout.
   */
  private async runAction<T>(
    type: ComputerAction['type'],
    fn: () => Promise<T>,
    params?: any,
    cap: 'browser' | 'desktop' | 'any' = 'any',
  ): Promise<T> {
    this.assertCapability(cap, type);
    const { requireApproval, timeout: ms } = this.config;
    const act: ComputerAction = params ? { type, params, requiresApproval: true } : { type };
    if (requireApproval && !(this.approvalCallback ? await this.approvalCallback(act) : (console.warn('Computer Use: Action requires approval but no callback set', act), false))) {
      throw new Error(`${type[0].toUpperCase()}${type.slice(1)} action denied`);
    }
    if (!ms || ms <= 0 || !Number.isFinite(ms)) return fn();
    let timer: ReturnType<typeof setTimeout> | undefined;
    try {
      return await Promise.race([fn(), new Promise<never>((_, rej) => {
        timer = setTimeout(() => rej(new Error(`Computer Use: ${type} timed out after ${ms}ms`)), ms);
        (timer as { unref?: () => void }).unref?.();
      })]);
    } finally { clearTimeout(timer); }
  }

  /**
   * Persist a base64 or data-URI screenshot into `screenshotDir` when configured and not already saved.
   */
  private async persistScreenshot(res: ScreenshotResult): Promise<ScreenshotResult> {
    const dir = this.config.screenshotDir;
    if (!dir || !res.base64 || res.path) return res;
    const [{ promises: fs }, path] = await Promise.all([nodeBuiltin('fs'), nodeBuiltin('path')]);
    await fs.mkdir(dir, { recursive: true });
    const m = /^data:image\/([a-zA-Z0-9+.-]+);base64,(.*)$/s.exec(res.base64);
    const ext = (m?.[1]?.toLowerCase() || 'png').split('+')[0].replace(/^jpeg$/, 'jpg').replace(/[^a-z0-9]/g, '') || 'png';
    const fp = path.join(dir, `screenshot-${Date.now()}-${Math.random().toString(36).slice(2, 8)}.${ext}`);
    await fs.writeFile(fp, Buffer.from(m ? m[2] : res.base64, 'base64'));
    return (res.path = fp, res);
  }

  /**
   * Set the approval callback for actions.
   */
  onApproval(cb: (action: ComputerAction) => Promise<boolean>): this { this.approvalCallback = cb; return this; }

  /**
   * Take a screenshot.
   */
  screenshot(): Promise<ScreenshotResult> { return this.runAction('screenshot', async () => this.persistScreenshot(await this.tools.screenshot())); }

  /**
   * Click at coordinates.
   */
  click(x: number, y: number, button: 'left' | 'right' | 'middle' = 'left'): Promise<void> { return this.runAction('click', () => this.tools.click(x, y, button), { x, y, button }); }

  /**
   * Type text.
   */
  type(text: string): Promise<void> { return this.runAction('type', () => this.tools.type(text), { text }); }

  /**
   * Press a key.
   */
  key(key: string): Promise<void> { return this.runAction('key', () => this.tools.key(key), { key }); }

  /**
   * Scroll the screen.
   */
  scroll(direction: 'up' | 'down' | 'left' | 'right', amount?: number): Promise<void> { return this.runAction('scroll', () => this.tools.scroll(direction, amount), { direction, amount }); }

  /**
   * Execute a command.
   */
  execute(command: string): Promise<string> { return this.runAction('execute', () => this.tools.execute(command), { command }, 'desktop'); }

  /**
   * Get tools for use with an agent.
   * An Agent takes them as a list: `tools: Object.values(computer.getTools())`.
   * `parallel: false`: there is one screen, so an Agent runs them one by one, in order.
   */
  getTools(): Record<string, any> {
    const { browser, desktop } = this.getCapabilities(), ui = browser || desktop;
    const p = (type: string, description?: string, en?: string[]) => ({ type, ...(description ? { description } : {}), ...(en ? { enum: en } : {}) });
    const ok = (fn: (a: any) => Promise<unknown>, v: string) => async (a: any) => (await fn(a), `${v} successfully`);
    const tools: Record<string, any> = {};
    for (const [on, s, description, properties, required, execute] of [
      [ui, 'screenshot', 'Take a screenshot of the current screen', {}, undefined, async (_a?: unknown, ctx?: ToolContext) => {
        const r = await this.screenshot();
        if (r.base64) ctx?.addPicture?.({ type: 'image', image: r.base64 });
        return JSON.stringify({ width: r.width, height: r.height, hasImage: !!r.base64, ...(r.path ? { path: r.path } : {}) });
      }],
      [ui, 'click', 'Click at specific coordinates on the screen', { x: p('number', 'X coordinate'), y: p('number', 'Y coordinate'), button: p('string', 'Mouse button', ['left', 'right', 'middle']) }, ['x', 'y'], ok((a) => this.click(a.x, a.y, a.button), 'Clicked')],
      [ui, 'type', 'Type text using the keyboard', { text: p('string', 'Text to type') }, ['text'], ok((a) => this.type(a.text), 'Typed')],
      [ui, 'key', 'Press a key or key combination (e.g., "Enter", "Control+C")', { key: p('string', 'Key or key combination to press') }, ['key'], ok((a) => this.key(a.key), 'Key pressed')],
      [ui, 'scroll', 'Scroll the screen', { direction: p('string', undefined, ['up', 'down', 'left', 'right']), amount: p('number', 'Scroll amount in pixels') }, ['direction'], ok((a) => this.scroll(a.direction, a.amount), 'Scrolled')],
      [desktop, 'execute', 'Execute a shell command (requires approval)', { command: p('string', 'Shell command to execute') }, ['command'], (a: any) => this.execute(a.command)],
    ] as const) {
      if (on) tools[`computer_${s}`] = { name: `computer_${s}`, parallel: false, description, parameters: { type: 'object', properties, ...(required ? { required } : {}) }, execute };
    }
    return tools;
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
}): Promise<any> {
  const { Agent } = await import('../agent/simple');
  const c = createComputerUse({ requireApproval: options.approvalMode !== 'auto', tools: options.tools });
  const cb = options.approvalMode === 'cli' ? createCLIApprovalPrompt() : options.approvalMode === 'custom' ? options.onApproval : undefined;
  if (cb) c.onApproval(cb);
  return new Agent({
    instructions: options.instructions || 'You are a computer use assistant. You can take screenshots, click, type, and execute commands to help the user.',
    llm: options.model || 'gpt-6-luna',
    tools: Object.values(c.getTools()),
  });
}
