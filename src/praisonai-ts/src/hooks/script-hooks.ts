/** Hooks that run a script, from `hooks.json` (Python parity: `memory/hooks.py`). */
import { Logger } from '../utils/logger';
import { nodeBuiltin } from '../utils/node-builtin';
import { splitCommand } from '../utils/split-command';
import { timerDelay } from '../utils/timers';
import { HOOK_EVENTS, type HookEvent, type HookHandler } from './manager';

interface ScriptHook {
  event: HookEvent;
  handler: HookHandler;
  enabled: boolean;
  timeout: number;
  blockOnFailure: boolean;
}

export interface HooksFile {
  path: string;
  enabled?: boolean;
  timeout?: number;
  hooks: ScriptHook[];
}

async function loadNode() {
  const [fs, path, { runProcess }] = await Promise.all([nodeBuiltin('fs'), nodeBuiltin('path'), import('../tools/local/run-process')]);
  return { fs, path, runProcess };
}
type Node = Awaited<ReturnType<typeof loadNode>>;

/** What a plain `MODIFIED:` text replaces, first match in the context wins. */
const MAIN_FIELDS = ['response', 'result', 'command', 'content', 'prompt'];

export async function readHooksConfig(workspace: string, configPath?: string): Promise<HooksFile | undefined> {
  const node = await loadNode();
  const { fs, path } = node;
  const candidates = configPath ? [configPath] : ['.praisonai', '.praison'].map((dir) => path.join(workspace, dir, 'hooks.json'));
  for (const file of candidates) {
    let text: string;
    try {
      text = await fs.promises.readFile(file, 'utf-8');
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === 'ENOENT') continue;
      void Logger.warnAlways(`Hooks were not loaded from ${file}: ${(error as Error).message}`);
      return undefined;
    }
    try {
      return parseHooksFile(node, file, JSON.parse(text), workspace);
    } catch (error) {
      void Logger.warnAlways(`Hooks were not loaded from ${file}: ${(error as Error).message}`);
      return undefined;
    }
  }
  return undefined;
}

function parseHooksFile(node: Node, file: string, config: any, workspace: string): HooksFile {
  const { path } = node;
  const unit = path.basename(path.dirname(file)) === '.praison' ? 1 : 1000;
  const timeout = typeof config.timeout === 'number' ? config.timeout * unit : undefined;
  const hooks: ScriptHook[] = [];
  for (const [event, value] of Object.entries(config.hooks ?? {})) {
    if (!HOOK_EVENTS.includes(event as HookEvent)) {
      void Logger.warnAlways(`${file}: no hook event is called "${event}".`);
      continue;
    }
    for (const entry of Array.isArray(value) ? value : [value]) {
      const hook = typeof entry === 'string' ? { command: entry } : entry as any;
      const args = splitCommand(String(hook?.command ?? ''));
      if (args.length === 0) {
        void Logger.warnAlways(`${file}: the ${event} hook has no command.`);
        continue;
      }
      const limit = typeof hook.timeout === 'number' ? hook.timeout * unit : timeout ?? 30_000;
      hooks.push({
        event: event as HookEvent,
        enabled: hook.enabled ?? true,
        // The script is stopped at `limit`; the manager's own limit only backs that up.
        timeout: limit + 1000,
        blockOnFailure: hook.block_on_failure ?? hook.blockOnFailure ?? false,
        handler: scriptHandler(node, args, workspace, limit, hook.pass_input ?? hook.passInput ?? true),
      });
    }
  }
  return { path: file, enabled: config.enabled, timeout, hooks };
}

function scriptHandler({ fs, path, runProcess }: Node, [command, ...args]: string[], workspace: string, timeout: number, passInput: boolean): HookHandler {
  // A file in the workspace, as in Python; else a program on the PATH.
  const local = path.resolve(workspace, command);
  const program = /[\\/]/.test(command) || fs.existsSync(local) ? local : command;
  return async (context) => {
    let result: Awaited<ReturnType<typeof runProcess>>;
    try {
      result = await runProcess(program, args, {
        cwd: workspace,
        fullEnv: { ...process.env, ...(passInput ? contextEnv(context) : {}) },
        timeoutMs: timeout,
        maxOutput: 10 * 1024 * 1024,
      });
    } catch (error) {
      throw new Error(`${command} failed: ${(error as Error).message}`);
    }
    const { stdout, stderr, exitCode, stopped, truncated } = result;
    if (stopped) throw new Error(`${command} was stopped after ${timeout} ms`);
    if (exitCode !== 0) throw new Error(`${command} failed: ${stderr.trim() || (exitCode === null ? 'it was ended by a signal' : `exit code ${exitCode}`)}`);
    if (truncated) throw new Error(`${command} failed: it wrote more than 10 MB`);
    return stdout.startsWith('MODIFIED:') ? modified(context, stdout.slice('MODIFIED:'.length).trim()) : undefined;
  };
}

function contextEnv(context: Record<string, unknown>): Record<string, string> {
  const env: Record<string, string> = { PRAISON_HOOK_CONTEXT: JSON.stringify(context) };
  for (const [key, value] of Object.entries(context)) {
    if (!['string', 'number', 'boolean'].includes(typeof value)) continue;
    // toolName -> PRAISON_HOOK_TOOL_NAME, the name a script for Python reads.
    env[`PRAISON_HOOK_${key.replace(/([a-z])([A-Z])/g, '$1_$2').toUpperCase()}`] = String(value);
  }
  return env;
}

function modified(context: Record<string, unknown>, text: string): Record<string, unknown> {
  try {
    const fields = JSON.parse(text);
    if (fields && typeof fields === 'object' && !Array.isArray(fields)) return { ...context, ...fields };
  } catch {
    // Plain text.
  }
  const field = MAIN_FIELDS.find((name) => typeof context[name] === 'string');
  return field ? { ...context, [field]: text } : context;
}
