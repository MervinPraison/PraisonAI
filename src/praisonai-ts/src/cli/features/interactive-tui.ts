/**
 * Interactive TUI - Terminal User Interface for CLI
 * Minimal but functional interactive mode with readline
 */

import { SlashCommandHandler, isSlashCommand, SlashCommandContext } from './slash-commands';
import { CostTracker, createCostTracker } from './cost-tracker';

export interface TUIConfig {
  prompt?: string;
  welcomeMessage?: string;
  historyFile?: string;
  maxHistorySize?: number;
  /** Answers a message. Return '' when the answer is already on the screen. Ctrl+C aborts the signal. */
  onMessage?: (message: string, signal: AbortSignal) => Promise<string>;
  onExit?: () => void;
}

export interface TUIState {
  running: boolean;
  history: string[];
  context: SlashCommandContext;
}

/**
 * Interactive TUI class
 */
export class InteractiveTUI {
  private config: TUIConfig;
  private state: TUIState;
  private slashHandler: SlashCommandHandler;
  private costTracker: CostTracker;
  private rl: any;
  /** Lines that arrived and are not handled yet: input can be faster than the answers. */
  private lines: string[] = [];
  private inputEnded = false;
  /** There is a history file that could not be read, so it is not to be replaced. */
  private historyUnread = false;
  private wake: () => void = () => undefined;
  private answering?: AbortController;

  constructor(config: TUIConfig = {}) {
    this.config = {
      prompt: '> ',
      welcomeMessage: 'PraisonAI Interactive Mode. Type /help for commands, /exit to quit.',
      maxHistorySize: 1000,
      ...config
    };

    this.costTracker = createCostTracker();
    this.state = {
      running: false,
      history: [],
      context: {
        history: [],
        settings: {},
        costTracker: this.costTracker,
        onOutput: (msg) => this.output(msg)
      }
    };

    this.slashHandler = new SlashCommandHandler(this.state.context);
  }

  /**
   * Start the interactive session
   */
  async start(): Promise<void> {
    if (this.state.running) return;

    this.state.running = true;

    // Load history if available
    await this.loadHistory();

    // Lazy load readline
    const readline = await import('readline');
    this.rl = readline.createInterface({
      input: process.stdin,
      output: process.stdout,
      terminal: Boolean(process.stdin.isTTY && process.stdout.isTTY),
      history: [...this.state.history].reverse(),
      prompt: this.config.prompt
    });
    this.lines = [];
    this.inputEnded = false;
    this.rl.on('line', (line: string) => { this.lines.push(line); this.wake(); });
    this.rl.on('close', () => { this.inputEnded = true; this.wake(); });
    this.rl.on('SIGINT', () => {
      if (this.answering) this.answering.abort();
      else this.rl.close();
    });

    // Show welcome message
    if (this.config.welcomeMessage) {
      this.output(this.config.welcomeMessage);
    }

    // Start the input loop
    await this.inputLoop();
  }

  /**
   * Stop the interactive session
   */
  stop(): void {
    this.state.running = false;
    if (this.rl) {
      this.rl.close();
    }
    void this.saveHistory();
    this.config.onExit?.();
  }

  /**
   * Main input loop
   */
  private async inputLoop(): Promise<void> {
    while (this.state.running) {
      const input = await this.prompt();
      
      if (input === null) {
        // EOF or Ctrl+C
        this.stop();
        break;
      }

      const trimmed = input.trim();
      if (!trimmed) continue;

      // Add to history
      this.addToHistory(trimmed);

      // Handle slash commands
      if (isSlashCommand(trimmed)) {
        const result = await this.slashHandler.handle(trimmed)
          .catch((error: Error) => ({ success: false, message: `Error: ${error.message}`, shouldExit: false }));
        if (!result.success && result.message) this.output(result.message);
        if (result.shouldExit) {
          this.stop();
          break;
        }
        continue;
      }

      // Handle regular message
      if (this.config.onMessage) {
        this.answering = new AbortController();
        const { signal } = this.answering;
        try {
          const response = await this.config.onMessage(trimmed, signal);
          if (response) this.output(response);
        } catch (error: any) {
          this.output(signal.aborted ? '\n(stopped)' : `Error: ${error.message}`);
        } finally {
          this.answering = undefined;
        }
      } else {
        this.output('No message handler configured. Use /help for available commands.');
      }
    }
  }

  /**
   * Prompt for input
   */
  private async prompt(): Promise<string | null> {
    if (this.lines.length === 0 && !this.inputEnded) {
      const arrived = new Promise<void>((resolve) => { this.wake = resolve; });
      if (this.rl.terminal) this.rl.prompt();
      await arrived;
    }
    return this.lines.shift() ?? null;
  }

  /**
   * Output a message
   */
  private output(message: string): void {
    console.log(message);
  }

  /**
   * Add input to history
   */
  private addToHistory(input: string): void {
    this.state.history.push(input);
    if (this.state.history.length > (this.config.maxHistorySize || 1000)) {
      this.state.history.shift();
    }
  }

  /**
   * Load history from file
   */
  private async loadHistory(): Promise<void> {
    if (!this.config.historyFile) return;

    try {
      const fs = await import('fs/promises');
      const content = await fs.readFile(this.config.historyFile, 'utf-8');
      this.state.history = content.trim().split('\n').filter(Boolean);
      this.historyUnread = false;
    } catch (error) {
      this.historyUnread = (error as NodeJS.ErrnoException).code !== 'ENOENT';
    }
  }

  /**
   * Save history to file
   */
  private async saveHistory(): Promise<void> {
    if (!this.config.historyFile || this.historyUnread) return;

    try {
      const fs = await import('fs/promises');
      await fs.writeFile(this.config.historyFile, this.state.history.join('\n'), { mode: 0o600 });
    } catch {
      // Ignore save errors
    }
  }

  /**
   * Get current state
   */
  getState(): TUIState {
    return { ...this.state };
  }

  /**
   * Get cost tracker
   */
  getCostTracker(): CostTracker {
    return this.costTracker;
  }

  /** What the slash commands see and change. */
  getContext(): SlashCommandContext {
    return this.slashHandler.getContext();
  }

  /**
   * Update context
   */
  updateContext(updates: Partial<SlashCommandContext>): void {
    this.slashHandler.updateContext(updates);
  }
}

/**
 * Create an interactive TUI instance
 */
export function createInteractiveTUI(config?: TUIConfig): InteractiveTUI {
  return new InteractiveTUI(config);
}

/**
 * Simple status display helper
 */
export class StatusDisplay {
  private lines: string[] = [];

  add(label: string, value: string | number): this {
    this.lines.push(`${label}: ${value}`);
    return this;
  }

  addSeparator(): this {
    this.lines.push('─'.repeat(40));
    return this;
  }

  addHeader(text: string): this {
    this.lines.push(`\n=== ${text} ===`);
    return this;
  }

  toString(): string {
    return this.lines.join('\n');
  }

  print(): void {
    console.log(this.toString());
  }

  clear(): void {
    this.lines = [];
  }
}

/**
 * Create a status display
 */
export function createStatusDisplay(): StatusDisplay {
  return new StatusDisplay();
}

/**
 * History manager for persistent command history
 */
export class HistoryManager {
  private history: string[] = [];
  private maxSize: number;
  private filePath?: string;
  /** The file may hold entries that are not here. */
  private unread = true;

  constructor(maxSize: number = 1000, filePath?: string) {
    this.maxSize = maxSize;
    this.filePath = filePath;
  }

  add(entry: string): void {
    // Don't add duplicates of the last entry
    if (this.history[this.history.length - 1] === entry) return;
    
    this.history.push(entry);
    if (this.history.length > this.maxSize) {
      this.history.shift();
    }
  }

  getAll(): string[] {
    return [...this.history];
  }

  search(query: string): string[] {
    const lower = query.toLowerCase();
    return this.history.filter(h => h.toLowerCase().includes(lower));
  }

  async load(): Promise<void> {
    const saved = await this.read();
    if (saved) this.history = saved;
  }

  /** The entries in the file; `undefined` when there is none or it cannot be read. */
  private async read(): Promise<string[] | undefined> {
    if (!this.filePath) return undefined;
    try {
      const fs = await import('fs/promises');
      const content = await fs.readFile(this.filePath, 'utf-8');
      this.unread = false;
      return content.trim().split('\n').filter(Boolean);
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === 'ENOENT') this.unread = false;
      return undefined;
    }
  }

  /** Without `load()`, the entries are added to those of the file. A file that cannot be read is left alone. */
  async save(): Promise<void> {
    if (!this.filePath) return;
    if (this.unread) {
      const saved = await this.read();
      if (this.unread) return;
      if (saved) this.history = [...saved, ...this.history];
      this.history.splice(0, this.history.length - this.maxSize);
    }

    try {
      const fs = await import('fs/promises');
      await fs.writeFile(this.filePath, this.history.join('\n'), { mode: 0o600 });
    } catch {
      // Ignore save errors
    }
  }

  clear(): void {
    this.history = [];
    this.unread = false;
  }
}

/**
 * Create a history manager
 */
export function createHistoryManager(maxSize?: number, filePath?: string): HistoryManager {
  return new HistoryManager(maxSize, filePath);
}
