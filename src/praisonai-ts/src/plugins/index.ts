/**
 * Plugin Module for PraisonAI TypeScript SDK
 * 
 * Python parity with praisonaiagents/plugins module
 * 
 * Provides:
 * - Plugin protocols and interfaces
 * - Plugin manager for discovery and loading
 * - Plugin hooks and lifecycle
 * - Single-file plugin support
 */

import * as fs from 'fs';
import * as os from 'os';
import * as nodePath from 'path';
import { PYTHON_HOOK_EVENTS } from '../agent/features/agent-hooks';
import { HooksManager, shareHooks, type HookEvent } from '../hooks/manager';
import { pluginTools } from '../tools/agent-tools';
import { nodeRequire } from '../utils/node-require';

// ============================================================================
// Plugin Hooks Enum
// ============================================================================

/**
 * Plugin hook points. An enabled plugin is called at each one it lists, in every
 * agent, with one context object; see {@link HookEvent} for what it holds.
 *
 * | Hook | Moment | Main fields of the context |
 * | --- | --- | --- |
 * | `BEFORE_AGENT` | `agent_start` | `agentName`, `prompt` |
 * | `AFTER_AGENT` | `agent_complete` | `agentName`, `prompt`, `response` |
 * | `BEFORE_TOOL` | `pre_tool_call` | `toolName`, `args` |
 * | `AFTER_TOOL` | `post_tool_call` | `toolName`, `args`, `result` or `error` |
 * | `BEFORE_LLM` | `pre_llm_call` | `model`, `prompt`, `messages` |
 * | `AFTER_LLM` | `post_llm_call` | `model`, `response`, `usage` |
 * | `ON_ERROR` | a run failed | `agentName`, `prompt`, `error` |
 * | `ON_START`, `ON_STOP` | the plugin is enabled, disabled | `plugin` |
 *
 * Python parity: praisonaiagents/plugins/plugin.py
 */
export enum PluginHook {
  BEFORE_AGENT = 'before_agent',
  AFTER_AGENT = 'after_agent',
  BEFORE_TOOL = 'before_tool',
  AFTER_TOOL = 'after_tool',
  BEFORE_LLM = 'before_llm',
  AFTER_LLM = 'after_llm',
  ON_ERROR = 'on_error',
  ON_START = 'on_start',
  ON_STOP = 'on_stop',
}

/**
 * Plugin types.
 * Python parity: praisonaiagents/plugins/plugin.py
 */
export enum PluginType {
  TOOL = 'tool',
  HOOK = 'hook',
  AGENT = 'agent',
  LLM = 'llm',
  MEMORY = 'memory',
  FUNCTION = 'function',
}

// ============================================================================
// Plugin Interfaces
// ============================================================================

/**
 * Plugin metadata.
 * Python parity: praisonaiagents/plugins/parser.py
 */
export interface PluginMetadata {
  name: string;
  version: string;
  description?: string;
  author?: string;
  hooks?: PluginHook[];
  type?: PluginType;
  dependencies?: string[];
  config?: Record<string, any>;
  /** The file it was read from, when it was. */
  path?: string;
}

/**
 * Plugin info for listing.
 * Python parity: praisonaiagents/plugins/plugin.py
 */
export interface PluginInfo {
  name: string;
  version: string;
  description?: string;
  enabled: boolean;
  type: PluginType | string;
  hooks?: PluginHook[];
}

/**
 * Plugin protocol interface.
 * Python parity: praisonaiagents/plugins/protocols.py
 */
export interface PluginProtocol {
  name: string;
  version: string;
  description?: string;
  hooks?: PluginHook[];
  
  initialize?(): void | Promise<void>;
  shutdown?(): void | Promise<void>;
  onHook?(hook: PluginHook, ...args: any[]): any | Promise<any>;
  /** Tools for the agents made while the plugin is enabled; each keeps those it was made with. */
  getTools?(): any[];
}

/**
 * Tool plugin protocol.
 * Python parity: praisonaiagents/plugins/protocols.py
 */
export interface ToolPluginProtocol extends PluginProtocol {
  type: 'tool';
  execute(input: any): any | Promise<any>;
  getSchema(): Record<string, any>;
}

/**
 * Hook plugin protocol.
 * Python parity: praisonaiagents/plugins/protocols.py
 */
export interface HookPluginProtocol extends PluginProtocol {
  type: 'hook';
  hooks: PluginHook[];
  handle(hook: PluginHook, context: any): any | Promise<any>;
}

/**
 * Agent plugin protocol.
 * Python parity: praisonaiagents/plugins/protocols.py
 */
export interface AgentPluginProtocol extends PluginProtocol {
  type: 'agent';
  beforeAgent?(agentName: string, input: string): string | Promise<string>;
  afterAgent?(agentName: string, output: string): string | Promise<string>;
}

/**
 * LLM plugin protocol.
 * Python parity: praisonaiagents/plugins/protocols.py
 */
export interface LLMPluginProtocol extends PluginProtocol {
  type: 'llm';
  beforeLLM?(messages: any[], options: any): any | Promise<any>;
  afterLLM?(response: any): any | Promise<any>;
}

// ============================================================================
// Plugin Class
// ============================================================================

/**
 * Base Plugin class.
 * Python parity: praisonaiagents/plugins/plugin.py
 */
export class Plugin implements PluginProtocol {
  name: string;
  version: string;
  description?: string;
  hooks: PluginHook[];
  type: PluginType;
  private _enabled: boolean = false;

  constructor(config: {
    name: string;
    version?: string;
    description?: string;
    hooks?: PluginHook[];
    type?: PluginType;
  }) {
    this.name = config.name;
    this.version = config.version ?? '1.0.0';
    this.description = config.description;
    this.hooks = config.hooks ?? [];
    this.type = config.type ?? PluginType.FUNCTION;
  }

  get enabled(): boolean {
    return this._enabled;
  }

  enable(): void {
    this._enabled = true;
  }

  disable(): void {
    this._enabled = false;
  }

  initialize(): void | Promise<void> {
    // Override in subclass
  }

  shutdown(): void | Promise<void> {
    // Override in subclass
  }

  /**
   * Called with the hook and its context. Return the context, changed or not,
   * or nothing to leave it as it is; `null` from a `BEFORE_` hook blocks.
   */
  onHook(hook: PluginHook, ...args: any[]): any | Promise<any> {
    // Override in subclass
    return args[0];
  }

  /** Tools for the agents made while the plugin is enabled. */
  getTools(): any[] {
    return [];
  }

  getInfo(): PluginInfo {
    return {
      name: this.name,
      version: this.version,
      description: this.description,
      enabled: this._enabled,
      type: this.type,
      hooks: this.hooks,
    };
  }
}

/**
 * Function-based plugin: `handler` is called with the hook and its context,
 * `fn` with the context alone. `execute()` calls the function directly.
 * Python parity: praisonaiagents/plugins/plugin.py
 *
 * @example
 * ```typescript
 * const greeter = new FunctionPlugin({ name: 'greeter', fn: (name: string) => `Hello, ${name}!` });
 * greeter.execute('World'); // "Hello, World!"
 * ```
 */
export class FunctionPlugin extends Plugin {
  private _handler: (hook: PluginHook, ...args: any[]) => any;
  private _fn: (...args: any[]) => any;

  constructor(config: {
    name: string;
    version?: string;
    description?: string;
    hooks?: PluginHook[];
    handler?: (hook: PluginHook, ...args: any[]) => any;
    fn?: (...args: any[]) => any;
  }) {
    super({
      name: config.name,
      version: config.version,
      description: config.description,
      hooks: config.hooks,
      type: PluginType.FUNCTION,
    });
    const { handler, fn } = config;
    if (!handler && !fn) throw new TypeError(`FunctionPlugin "${config.name}" needs a \`fn\` or a \`handler\`.`);
    this._handler = handler ?? ((_hook, ...args) => fn!(...args));
    this._fn = fn ?? (handler as (...args: any[]) => any);
  }

  onHook(hook: PluginHook, ...args: any[]): any {
    if (this.hooks.includes(hook)) {
      return this._handler(hook, ...args);
    }
    return args[0];
  }

  /** Call the function of this plugin with `args`. */
  execute(...args: any[]): any {
    return this._fn(...args);
  }
}

/** The four protocols have methods of their own; this calls them at the matching hooks. */
class ProtocolPlugin extends Plugin {
  private readonly source: Record<string, any>;

  constructor(source: Record<string, any>) {
    const own = (['beforeAgent', 'afterAgent', 'beforeLLM', 'afterLLM'] as const)
      .filter((method) => typeof source[method] === 'function')
      .map((method) => PROTOCOL_METHODS[method].hook);
    super({
      name: source.name, version: source.version, description: source.description, type: source.type,
      hooks: [...new Set([...(source.hooks ?? []), ...own])],
    });
    this.source = source;
  }

  initialize(): void | Promise<void> {
    return this.source.initialize?.();
  }

  shutdown(): void | Promise<void> {
    return this.source.shutdown?.();
  }

  async onHook(hook: PluginHook, context: any): Promise<any> {
    for (const [method, { hook: at, call }] of Object.entries(PROTOCOL_METHODS)) {
      if (at === hook && typeof this.source[method] === 'function') context = await call(this.source, context) ?? context;
    }
    const handle = this.source.handle ?? this.source.onHook;
    return typeof handle === 'function' && this.source.hooks?.includes(hook) ? handle.call(this.source, hook, context) : context;
  }

  getTools(): any[] {
    return this.source.getTools?.() ?? [];
  }

  /** The object that was registered. */
  get tool(): Record<string, any> {
    return this.source;
  }
}

const PROTOCOL_METHODS: Record<string, { hook: PluginHook; call: (plugin: any, context: any) => Promise<any> }> = {
  beforeAgent: {
    hook: PluginHook.BEFORE_AGENT,
    call: async (plugin, context) => ({ ...context, prompt: await plugin.beforeAgent(context.agentName, context.prompt) ?? context.prompt }),
  },
  afterAgent: {
    hook: PluginHook.AFTER_AGENT,
    call: async (plugin, context) => ({ ...context, response: await plugin.afterAgent(context.agentName, context.response) ?? context.response }),
  },
  beforeLLM: {
    hook: PluginHook.BEFORE_LLM,
    async call(plugin, context) {
      const { model, temperature, tools } = context;
      const changed = await plugin.beforeLLM(context.messages, { model, temperature, tools });
      return changed && {
        ...context, messages: changed.messages ?? context.messages, temperature: changed.options?.temperature ?? temperature,
      };
    },
  },
  afterLLM: {
    hook: PluginHook.AFTER_LLM,
    async call(plugin, context) {
      if ('error' in context) return context;
      const { response: content, toolCalls, finishReason, model, usage } = context;
      const changed = await plugin.afterLLM({
        content, toolCalls, finishReason, model,
        // Under the name of every provider's server, and as the provider reported it.
        usage: usage && { total_tokens: usage.totalTokens, ...usage },
      });
      const text = typeof changed === 'string' ? changed : changed?.content;
      return typeof text === 'string' ? { ...context, response: text } : context;
    },
  },
};

// ============================================================================
// Plugin Parse Error
// ============================================================================

/**
 * Plugin parse error.
 * Python parity: praisonaiagents/plugins/parser.py
 */
export class PluginParseError extends Error {
  constructor(
    message: string,
    public readonly filePath?: string,
    public readonly line?: number
  ) {
    super(message);
    this.name = 'PluginParseError';
  }
}

// ============================================================================
// Plugin Manager
// ============================================================================

/** What a hook answers at one point, or `undefined` for "as it was". */
const EVENT_OF: Record<string, HookEvent> = { ...PYTHON_HOOK_EVENTS, [PluginHook.ON_ERROR]: 'run_completed' };

/** By shape, not `instanceof`: a plugin file may load its own copy of the package. */
const isPlugin = (value: any): value is Plugin =>
  typeof value?.name === 'string' && typeof value.enable === 'function' && typeof value.getInfo === 'function';

const PROTOCOL_KEYS = ['handle', 'onHook', 'execute', 'beforeAgent', 'afterAgent', 'beforeLLM', 'afterLLM', 'initialize', 'getTools'];
const isPluginProtocol = (value: any): value is PluginProtocol =>
  typeof value?.name === 'string' && PROTOCOL_KEYS.some((key) => typeof value[key] === 'function');

/**
 * Plugin manager for discovery and lifecycle.
 *
 * An enabled plugin works in every agent of the process: its hooks run after the
 * agent's own, and a tool plugin's tool is offered to agents made from then on.
 * Python parity: praisonaiagents/plugins/manager.py
 *
 * @example
 * ```typescript
 * const manager = getPluginManager();
 * manager.register(myPlugin);
 * manager.enable('my-plugin');
 * ```
 */
export class PluginManager {
  private _plugins: Map<string, Plugin> = new Map();
  private _hooks = new HooksManager();
  /** What enabling a plugin set up, to be undone when it is disabled. */
  private _active: Map<string, { started: Promise<void>; release: () => void }> = new Map();
  private _loadedFiles: Set<string> = new Set();

  /**
   * Register a plugin: a {@link Plugin}, or an object that follows one of the
   * plugin protocols. One of the same name is replaced.
   */
  register(plugin: Plugin | PluginProtocol): void {
    if (!isPlugin(plugin)) {
      if (!isPluginProtocol(plugin)) throw new TypeError('A plugin needs a name and at least one method of a plugin protocol.');
      plugin = new ProtocolPlugin(plugin);
    }
    this.unregister(plugin.name);
    this._plugins.set(plugin.name, plugin as Plugin);
    if ((plugin as Plugin).enabled) this.enable(plugin.name);
  }

  /**
   * Unregister a plugin.
   */
  unregister(name: string): boolean {
    if (!this.disable(name)) return false;
    return this._plugins.delete(name);
  }

  /**
   * Get a plugin by name.
   */
  get(name: string): Plugin | undefined {
    return this._plugins.get(name);
  }

  /**
   * Enable a plugin: `initialize()` and `ON_START` run, then its hooks fire.
   */
  enable(name: string): boolean {
    const plugin = this._plugins.get(name);
    if (!plugin) return false;
    plugin.enable();
    if (this._active.has(name)) return true;

    const started = this.start(plugin);
    const ids: string[] = [];
    for (const [hook, event] of Object.entries(EVENT_OF)) {
      if (!plugin.hooks.includes(hook as PluginHook)) continue;
      ids.push(this._hooks.register(event, async (context) => {
        await started.catch(() => undefined);
        if (!plugin.enabled) return context;
        if (hook !== PluginHook.ON_ERROR) return plugin.onHook(hook as PluginHook, context);
        if (context.status === 'error') await plugin.onHook(hook, context);
        return context;
      }));
    }
    const tools = toolsOf(plugin);
    pluginTools.push(...tools);
    this._active.set(name, {
      started,
      release: () => {
        ids.forEach((id) => this._hooks.unregister(id));
        tools.forEach((tool) => pluginTools.splice(pluginTools.indexOf(tool), 1));
      },
    });
    shareHooks(this._hooks);
    // Reported here for a caller that does not wait; initializeAll() rejects with it.
    started.catch((error) => {
      console.warn(`[praisonai] Plugin ${name} could not start and was disabled: ${error instanceof Error ? error.message : String(error)}`);
      if (this._plugins.get(name) === plugin) this.deactivate(name, plugin);
    });
    return true;
  }

  /**
   * Disable a plugin: its hooks stop, then `ON_STOP` and `shutdown()` run.
   */
  disable(name: string): boolean {
    const plugin = this._plugins.get(name);
    if (!plugin) return false;
    this.stop(name, plugin).catch((error) => {
      console.warn(`[praisonai] Plugin ${name} failed to stop: ${error instanceof Error ? error.message : String(error)}`);
    });
    return true;
  }

  private async start(plugin: Plugin): Promise<void> {
    await plugin.initialize?.();
    if (plugin.hooks.includes(PluginHook.ON_START)) await plugin.onHook(PluginHook.ON_START, { plugin: plugin.name });
  }

  private deactivate(name: string, plugin: Plugin): Promise<void> | undefined {
    plugin.disable();
    const active = this._active.get(name);
    if (!active) return undefined;
    active.release();
    this._active.delete(name);
    if (this._active.size === 0) shareHooks(this._hooks)();
    return active.started;
  }

  private async stop(name: string, plugin: Plugin): Promise<void> {
    const started = this.deactivate(name, plugin);
    if (!started || !(await started.then(() => true, () => false))) return;
    if (plugin.hooks.includes(PluginHook.ON_STOP)) await plugin.onHook(PluginHook.ON_STOP, { plugin: name });
    await plugin.shutdown?.();
  }

  /**
   * Check if a plugin is enabled.
   */
  isEnabled(name: string): boolean {
    const plugin = this._plugins.get(name);
    return plugin?.enabled ?? false;
  }

  /**
   * List all plugins.
   */
  listPlugins(): PluginInfo[] {
    return [...this._plugins.values()].map((plugin) => plugin.getInfo());
  }

  private listening(hook: PluginHook): Plugin[] {
    return [...this._plugins.values()].filter((plugin) => plugin.enabled && plugin.hooks.includes(hook));
  }

  /**
   * Call every enabled plugin that lists `hook`. Each gets what the one before
   * returned as its first argument; the last result is returned. `null` stops.
   * Agents do this by themselves; it is for a host that has events of its own.
   */
  async fireHook(hook: PluginHook, ...args: any[]): Promise<any> {
    for (const plugin of this.listening(hook)) {
      const result = await plugin.onHook(hook, ...args);
      if (result === null) return null;
      if (result !== undefined) args[0] = result;
    }
    return args[0];
  }

  /**
   * Fire a hook synchronously. A plugin that answers with a promise throws: use {@link fireHook}.
   */
  fireHookSync(hook: PluginHook, ...args: any[]): any {
    for (const plugin of this.listening(hook)) {
      const result = plugin.onHook(hook, ...args);
      if (typeof result?.then === 'function') throw new TypeError(`Plugin ${plugin.name} answers later: use fireHook().`);
      if (result === null) return null;
      if (result !== undefined) args[0] = result;
    }
    return args[0];
  }

  /**
   * Wait until every enabled plugin has started. Rejects when one could not.
   */
  async initializeAll(): Promise<void> {
    await Promise.all([...this._active.values()].map(({ started }) => started));
  }

  /**
   * Disable every plugin and wait until each has shut down.
   */
  async shutdownAll(): Promise<void> {
    await Promise.all([...this._plugins].map(([name, plugin]) => this.stop(name, plugin)));
  }

  /**
   * Auto-discover and load plugins from the default directories.
   *
   * Scans the directories of {@link getDefaultPluginDirs} (project level, then
   * user level), as Python's `PluginManager.auto_discover_plugins()` does.
   * Files that were loaded before are skipped.
   *
   * Like Python, loading arbitrary files from disk is opt-in: it does nothing
   * unless `PRAISONAI_ALLOW_PLUGIN_DISCOVERY` is `true`/`1`/`yes`. Unlike the
   * previous version, "does nothing" is now reported by the return value
   * instead of being indistinguishable from a successful scan.
   *
   * @returns Number of plugins loaded.
   */
  autoDiscoverPlugins(): number {
    if (!isNodeRuntime()) {
      return 0;
    }
    const allow = (process.env.PRAISONAI_ALLOW_PLUGIN_DISCOVERY ?? '').trim().toLowerCase();
    if (!['true', '1', 'yes'].includes(allow)) {
      return 0;
    }

    let loaded = 0;
    for (const file of getDefaultPluginDirs().flatMap(pluginFiles)) {
      // Asked again: a plugin that runs already is left alone.
      if (!this._loadedFiles.has(file) && this.loadFile(file)) loaded += 1;
    }
    return loaded;
  }

  /**
   * Load plugins from a directory.
   *
   * Each candidate file that is not prefixed with `_` is loaded with
   * synchronous `require()` and inspected for a `createPlugin` factory, a
   * `plugin` export, or a default export -- the JavaScript analogue of Python's
   * `create_plugin` convention. A file that only exports tools is a plugin too. Python parity: `PluginManager.load_from_directory()`.
   *
   * Only formats `require()` can actually load are considered: `.js`, `.cjs`,
   * and (under a TypeScript-aware runtime such as ts-node/ts-jest) `.ts`. ESM
   * `.mjs` files are intentionally skipped rather than advertised and then
   * failing to load: a synchronous CommonJS loader cannot import them, so
   * counting them here would report a "load" that never happened. Ship ESM
   * plugins transpiled to `.cjs`/`.js`.
   *
   * @returns Number of plugins loaded.
   */
  loadFromDirectory(path: string): number {
    return pluginFiles(path).filter((file) => this.loadFile(file)).length;
  }

  /**
   * Load one plugin file and register the plugin, without enabling it.
   * `null`, with a warning, when the file is broken or holds no plugin.
   */
  loadFile(path: string): Plugin | null {
    const filePath = nodePath.resolve(path);
    try {
      const plugin = instantiatePluginModule(nodeRequire()(filePath), filePath);
      if (!plugin) throw new PluginParseError('it exports no plugin', filePath);
      this.register(plugin);
      this._loadedFiles.add(filePath);
      return this.get(plugin.name) ?? null;
    } catch (error) {
      // A broken plugin file must not abort discovery, but it must be visible.
      console.warn(
        `[praisonai] Failed to load plugin from ${filePath}: ` +
          `${error instanceof Error ? error.message : String(error)}`
      );
      return null;
    }
  }
}

/** True when running under Node (where plugin files can be read from disk). */
function isNodeRuntime(): boolean {
  return typeof process !== 'undefined' && !!process.versions?.node;
}

/** The plugin files of a directory, as absolute paths. None when there is no such directory. */
function pluginFiles(directory: string): string[] {
  if (!isNodeRuntime() || !fs.existsSync(directory) || !fs.statSync(directory).isDirectory()) return [];
  return fs.readdirSync(directory).sort()
    // `.mjs` is omitted on purpose: require() cannot load ESM, so accepting it
    // would warn-and-skip every such file while still claiming to support it.
    .filter((entry) => !entry.startsWith('_') && !entry.endsWith('.d.ts') && /\.(js|cjs|ts)$/.test(entry))
    .map((entry) => nodePath.resolve(directory, entry));
}

/** The plugin of a required module, or `null` if it does not follow any supported convention. */
function instantiatePluginModule(mod: any, filePath: string): Plugin | PluginProtocol | null {
  const candidate = mod?.createPlugin ?? mod?.plugin ?? mod?.default ?? mod;
  const produced = typeof candidate !== 'function' ? candidate
    // A `Plugin` subclass, else a `createPlugin()` factory.
    : typeof candidate.prototype?.onHook === 'function' ? new candidate() : candidate();
  const tools = [produced, ...Object.values(mod ?? {})].filter((value, at, all) => isToolObject(value) && all.indexOf(value) === at);
  if (tools.length > 0) {
    // A file with tools and no plugin, as a Python plugin file with `@tool` functions.
    const { name, version = '1.0.0', description } = parsePluginHeaderFromFile(filePath) ?? {};
    return { name: name || nodePath.parse(filePath).name, version, description, getTools: () => tools };
  }
  return isPlugin(produced) || isPluginProtocol(produced) ? produced : null;
}

/** What `tool()` makes, not a tool plugin, which has `getSchema()`. */
const isToolObject = (value: any): boolean =>
  typeof value?.name === 'string' && typeof value.execute === 'function' && typeof value.parameters === 'object' && typeof value.onHook !== 'function';

/** The tools of a plugin: `getTools()`, and that of a tool plugin (`getSchema()` and `execute()`). */
function toolsOf(plugin: Plugin): PluginTool[] {
  return [...(plugin.getTools?.() ?? []), ...[pluginTool(plugin) ?? []].flat()];
}

function pluginTool(plugin: Plugin): PluginTool | undefined {
  const source = (plugin instanceof ProtocolPlugin ? plugin.tool : plugin) as Partial<ToolPluginProtocol>;
  if (typeof source.getSchema !== 'function' || typeof source.execute !== 'function') return undefined;
  const schema = source.getSchema();
  const { name = plugin.name, description = plugin.description, parameters } = schema.function ?? schema;
  return {
    name, description, parameters,
    async execute(args: any) {
      if (!plugin.enabled) throw new Error(`The plugin ${plugin.name} is disabled`);
      return source.execute!(args);
    },
  };
}

type PluginTool = (typeof pluginTools)[number];

// ============================================================================
// Global Plugin Manager
// ============================================================================

let _globalPluginManager: PluginManager | null = null;

/**
 * Get the global plugin manager.
 * Python parity: praisonaiagents/plugins/manager.py
 */
export function getPluginManager(): PluginManager {
  if (!_globalPluginManager) {
    _globalPluginManager = new PluginManager();
  }
  return _globalPluginManager;
}

// ============================================================================
// Plugin Discovery Functions
// ============================================================================

/**
 * Get default plugin directories: those of the project, then those of the user.
 * Python parity: praisonaiagents/plugins/discovery.py
 */
export function getDefaultPluginDirs(): string[] {
  const dirs = [...PROJECT_PLUGIN_DIRS];
  if (isNodeRuntime()) dirs.push(...['.praison', '.praisonai'].map((dir) => nodePath.join(os.homedir(), dir, 'plugins')));
  return dirs;
}

const PROJECT_PLUGIN_DIRS = ['./.praison/plugins', './.praisonai/plugins'];

const isOn = (variable: string) => ['true', '1', 'yes', 'on'].includes((process.env[variable] ?? '').trim().toLowerCase());

/**
 * Whether a file may be run. One in the project's own plugin directory comes with
 * the project, perhaps a cloned one, so it needs `PRAISONAI_ALLOW_PROJECT_PLUGINS=true`
 * (as in Python) or `PRAISONAI_ALLOW_PLUGIN_DISCOVERY=true`. Judged by where the
 * file lies, not by where a link leads.
 */
function mayRun(filePath: string): boolean {
  const real = (path: string) => (fs.existsSync(path) ? fs.realpathSync(path) : nodePath.resolve(path));
  const folder = real(nodePath.dirname(filePath)) + nodePath.sep;
  if (!PROJECT_PLUGIN_DIRS.some((dir) => folder.startsWith(real(dir) + nodePath.sep))) return true;
  if (isOn('PRAISONAI_ALLOW_PROJECT_PLUGINS') || isOn('PRAISONAI_ALLOW_PLUGIN_DISCOVERY')) return true;
  console.warn(`[praisonai] Project plugin not loaded: ${filePath}. Set PRAISONAI_ALLOW_PROJECT_PLUGINS=true to run plugins that come with a project.`);
  return false;
}

/**
 * Create a plugin directory (default: `~/.praisonai/plugins`) if it is missing.
 * Python parity: praisonaiagents/plugins/discovery.py
 *
 * @returns Whether the directory is there now.
 */
export function ensurePluginDir(path: string = nodePath.join(os.homedir(), '.praisonai', 'plugins')): boolean {
  if (!isNodeRuntime()) return false;
  fs.mkdirSync(path, { recursive: true });
  return true;
}

/**
 * What the plugin files of a directory (default: {@link getDefaultPluginDirs})
 * say about themselves. The files are read, not run, so one without a header
 * (see {@link parsePluginHeader}) is not in the list, though it can be loaded.
 * Python parity: praisonaiagents/plugins/discovery.py
 */
export function discoverPlugins(directory?: string): PluginMetadata[] {
  return (directory === undefined ? getDefaultPluginDirs() : [directory])
    .flatMap(pluginFiles)
    .flatMap((file) => parsePluginHeaderFromFile(file) ?? []);
}

/**
 * Load a plugin file, and enable the plugin in the global manager.
 * `null`, with a warning, when that fails. A file in the project's own plugin
 * directory needs `PRAISONAI_ALLOW_PROJECT_PLUGINS=true`.
 * Python parity: praisonaiagents/plugins/discovery.py
 */
export function loadPlugin(path: string): Plugin | null {
  if (!isNodeRuntime() || !mayRun(path)) return null;
  const manager = getPluginManager();
  const plugin = manager.loadFile(path);
  if (plugin) manager.enable(plugin.name);
  return plugin;
}

/**
 * Load and enable every plugin file of the given directories (default:
 * {@link getDefaultPluginDirs}), as {@link loadPlugin} does.
 * Python parity: praisonaiagents/plugins/discovery.py
 */
export function discoverAndLoadPlugins(directories?: string[]): Plugin[] {
  return (directories ?? getDefaultPluginDirs()).flatMap(pluginFiles).flatMap((file) => loadPlugin(file) ?? []);
}

/**
 * The text of a new plugin file, to be saved as `.js` or `.cjs` in a plugin directory.
 * Python parity: praisonaiagents/plugins/discovery.py
 */
export function getPluginTemplate(name: string): string {
  const words = name.match(/[A-Za-z0-9]+/g) ?? ['My'];
  const className = words.map((word) => word[0].toUpperCase() + word.slice(1)).join('').replace(/^(?=\d)/, 'Plugin');
  return `/**
 * ${name} Plugin
 *
 * Plugin Name: ${name.toLowerCase()}
 * Description: A custom plugin
 * Version: 1.0.0
 * Hooks: before_agent
 */

const { Plugin, PluginHook, PluginType } = require('praisonai');

class ${className}Plugin extends Plugin {
  constructor() {
    super({
      name: ${JSON.stringify(name.toLowerCase())},
      version: '1.0.0',
      description: 'A custom plugin',
      hooks: [PluginHook.BEFORE_AGENT],
      type: PluginType.HOOK,
    });
  }

  onHook(hook, context) {
    if (hook === PluginHook.BEFORE_AGENT) {
      console.log(\`Before \${context.agentName}:\`, context.prompt);
    }
    return context;
  }
}

module.exports.plugin = new ${className}Plugin();
`;
}

// ============================================================================
// Plugin Parser Functions
// ============================================================================

const HEADER_FIELDS: Record<string, keyof PluginMetadata> = {
  'plugin name': 'name', name: 'name', version: 'version', description: 'description',
  author: 'author', hooks: 'hooks', dependencies: 'dependencies',
};

/** `Key: value` lines, each perhaps after a `*` or `@`, as plugin metadata. */
function readHeaderFields(text: string): Partial<PluginMetadata> {
  const found: Record<string, unknown> = {};
  for (const line of text.split(/\r?\n/)) {
    const [, key = '', value = ''] = line.match(/^[\s*]*([A-Za-z ]+?)\s*:\s*(.+?)\s*$/) ?? [];
    const field = HEADER_FIELDS[key.toLowerCase()];
    if (!field || field in found) continue;
    found[field] = field === 'hooks' || field === 'dependencies'
      ? value.replace(/^\[|\]$/g, '').split(',').map((item) => item.trim()).filter(Boolean)
      : value.replace(/^(['"])(.*)\1$/, '$2');
  }
  return found;
}

/**
 * Parse the header of a plugin file: Python's `Plugin Name: ...` lines in the
 * comment at the top, YAML front matter, or an `@plugin name` tag. `null`
 * without one.
 * Python parity: praisonaiagents/plugins/parser.py
 *
 * @example
 * ```typescript
 * parsePluginHeader(`/**
 *  * Plugin Name: Weather
 *  * Version: 1.2.0
 *  * Hooks: before_tool, after_tool
 *  *\/`);
 * ```
 */
export function parsePluginHeader(content: string): PluginMetadata | null {
  const yaml = content.match(/^---\r?\n([\s\S]*?)\r?\n---/);
  if (yaml) return { name: '', version: '1.0.0', ...readHeaderFields(yaml[1]) };

  const comment = content.match(/^\s*(?:#!.*\n\s*)?(?:['"]use strict['"];?\s*)?\/\*([\s\S]*?)\*\//)?.[1] ?? '';
  if (/^[\s*]*Plugin Name\s*:/im.test(comment)) return { name: '', version: '1.0.0', ...readHeaderFields(comment) };

  const tag = content.match(/@plugin\s+([\w-]+)/);
  return tag ? { name: tag[1], version: '1.0.0' } : null;
}

/**
 * Parse the header of a plugin file, which is read and not run. `null` when the
 * file cannot be read or has none.
 * Python parity: praisonaiagents/plugins/parser.py
 */
export function parsePluginHeaderFromFile(filePath: string): PluginMetadata | null {
  if (!isNodeRuntime() || !fs.existsSync(filePath)) return null;
  const metadata = parsePluginHeader(fs.readFileSync(filePath, 'utf8'));
  return metadata && { ...metadata, path: nodePath.resolve(filePath) };
}

// ============================================================================
// Easy Enable API
// ============================================================================

let _pluginsEnabled = false;

/**
 * Enable the plugin system: discover plugin files (when
 * `PRAISONAI_ALLOW_PLUGIN_DISCOVERY` allows it), then enable all plugins of the
 * global manager. With a list only those are enabled, and the others disabled.
 * Python parity: praisonaiagents/plugins/__init__.py
 */
export function enable(plugins?: string[]): void {
  _pluginsEnabled = true;
  const manager = getPluginManager();
  manager.autoDiscoverPlugins();
  for (const { name } of manager.listPlugins()) {
    if (!plugins || plugins.includes(name)) manager.enable(name);
    else manager.disable(name);
  }
  for (const name of plugins ?? []) {
    if (!manager.get(name)) console.warn(`[praisonai] No plugin is called "${name}", so it was not enabled.`);
  }
}

/**
 * Disable plugins.
 * Python parity: praisonaiagents/plugins/__init__.py
 */
export function disable(plugins?: string[]): void {
  const manager = getPluginManager();
  
  if (plugins) {
    for (const name of plugins) {
      manager.disable(name);
    }
  } else {
    _pluginsEnabled = false;
    for (const info of manager.listPlugins()) {
      manager.disable(info.name);
    }
  }
}

/**
 * List all plugins.
 * Python parity: praisonaiagents/plugins/__init__.py
 */
export function listPlugins(): PluginInfo[] {
  return getPluginManager().listPlugins();
}

/**
 * Check if plugins are enabled.
 * Python parity: praisonaiagents/plugins/__init__.py
 */
export function isEnabled(name?: string): boolean {
  if (name === undefined) {
    return _pluginsEnabled;
  }
  return getPluginManager().isEnabled(name);
}
