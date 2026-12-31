/**
 * Run an agent's tools on a compute provider.
 *
 * `toolsRunOn` was already wired end to end -- resolvePlacement picks a place,
 * `invokeTool` (agent/loop/tool-calls.ts) routes through it -- but the registry `registerToolPlace`
 * fills was EMPTY. The mechanism existed and nothing populated it, which is why
 * the option sat in the behaviour ledger as unhonoured.
 *
 * This registers the compute providers as tool places:
 *
 *     new Agent({ instructions: '...', toolsRunOn: 'docker', tools: [...] })
 *
 * A tool that runs elsewhere must be something the other side can execute. A
 * JavaScript closure cannot cross that boundary, so a tool is dispatched
 * remotely only when it declares a `command` -- otherwise it runs locally and
 * says so, rather than pretending isolation it does not have. The SDK's own
 * tools for commands, files and code bring their `runOnPlace` and always run there.
 */
import {
  registerToolPlace,
  type ToolPlaceLike,
} from '../agent/features/placement';
import type { ToolContext } from '../tools/decorator';
import { BUILTIN_COMPUTE } from './builtin';
import { ComputeError, type ComputeConfig, type ComputeInstance, type ComputeProvider, type ExecResult } from './types';

/** A tool that can run on a compute provider declares how to invoke itself. */
export interface RemotableTool {
  /** Shell command template. `{{arg}}` placeholders are filled from args. */
  command?: string;
}

/** Runs a tool of the SDK with commands on the place, which starts with the first one. */
export type RunOnPlace = (
  args: Record<string, any>, execute: (command: string, timeoutSeconds: number) => Promise<ExecResult>, placeName: string, context?: ToolContext,
) => Promise<unknown>;

function fillCommand(template: string, args: Record<string, unknown>): string {
  return template.replace(/\{\{\s*([\w.]+)\s*\}\}/g, (_match, key: string) => {
    const value = args?.[key];
    if (value === undefined || value === null) return '';
    // Single-quote every substitution: an argument containing a space or a
    // semicolon must not become extra shell words.
    return `'${String(value).replace(/'/g, `'\\''`)}'`;
  });
}

export class ComputeToolPlace implements ToolPlaceLike {
  readonly placeName: string;
  private provider: ComputeProvider;
  private instance: ComputeInstance | null = null;
  private starting?: Promise<ComputeInstance>;
  private commands: Record<string, string>;
  private warnedHostFallback = new Set<string>();

  /** `config` is what the instance is started with: image, env, packages and so on. */
  constructor(provider: ComputeProvider, commands: Record<string, string> = {}, private readonly config: ComputeConfig = {}) {
    this.provider = provider;
    this.placeName = provider.name;
    this.commands = commands;
  }

  /** Declare how a named tool is invoked on the far side. */
  setCommand(toolName: string, command: string): void {
    this.commands[toolName] = command;
  }

  /** Tools that are called together share the instance that the first of them starts. */
  private ensureInstance(): Promise<ComputeInstance> {
    if (this.instance && this.instance.status === 'running') return Promise.resolve(this.instance);
    return (this.starting ??= this.start().finally(() => { this.starting = undefined; }));
  }

  /** One function for the place, so that tools can tell which of them share one. */
  private readonly execute: Parameters<RunOnPlace>[1] = async (command, timeoutSeconds) =>
    this.provider.execute((await this.ensureInstance()).id, command, { timeoutSeconds });

  private async start(): Promise<ComputeInstance> {
    if (!(await this.provider.isAvailable())) {
      throw new ComputeError(
        `toolsRunOn='${this.placeName}' but that provider is not available here` +
          `${this.provider.needs ? ` (it needs ${this.provider.needs})` : ''}. ` +
          `Tools would silently run on the host instead, which is the opposite of ` +
          `what asking for a sandbox means.`,
        this.placeName
      );
    }
    this.instance = await this.provider.provision(this.config);
    return this.instance;
  }

  async runTool(
    toolName: string,
    args: Record<string, unknown>,
    localImplementation: () => Promise<unknown>,
    tool?: object,
    context?: ToolContext
  ): Promise<unknown> {
    const template = this.commands[toolName];
    const { runOnPlace } = (tool ?? {}) as { runOnPlace?: RunOnPlace };
    if (!template && runOnPlace && this.placeName !== 'local') {
      return runOnPlace(args, this.execute, this.placeName, context);
    }
    if (!template) {
      // No command declared: a JS closure cannot cross the boundary. Run it
      // locally and SAY so, rather than implying isolation that is not there.
      // A silent fallback is the exact "asked for a sandbox, ran on the host"
      // trap this file warns about elsewhere -- so a non-local place makes the
      // gap visible (once per tool, so a hot loop does not spam).
      if (this.placeName !== 'local' && !this.warnedHostFallback.has(toolName)) {
        this.warnedHostFallback.add(toolName);
        console.warn(
          `[praisonai] tool '${toolName}' has no command mapping for place ` +
            `'${this.placeName}', so it runs on the HOST, not in the sandbox. ` +
            `Give it a shell command (place.setCommand('${toolName}', '...')) to ` +
            `run it there.`
        );
      }
      return localImplementation();
    }
    const instance = await this.ensureInstance();
    const result = await this.provider.execute(instance.id, fillCommand(template, args));
    if (result.timedOut) {
      throw new ComputeError(
        `Tool '${toolName}' timed out on ${this.placeName}. No output was produced, ` +
          `so nothing is returned rather than an empty string that would read as success.`,
        this.placeName
      );
    }
    if (result.exitCode !== 0) {
      throw new ComputeError(
        `Tool '${toolName}' failed on ${this.placeName} (exit ${result.exitCode}): ` +
          `${result.stderr.trim() || result.stdout.trim() || 'no output'}`,
        this.placeName
      );
    }
    return result.stdout;
  }

  async shutdown(): Promise<void> {
    await this.starting?.catch(() => undefined);
    if (this.instance) {
      await this.provider.shutdown(this.instance.id);
      this.instance = null;
    }
  }
}

let registered = false;

/**
 * Make the compute providers selectable as `toolsRunOn` values.
 *
 * Idempotent, and called on import of `praisonai/compute`, so the registry is
 * populated by the act of having providers rather than by a caller remembering
 * a setup step.
 */
export function registerComputeToolPlaces(): void {
  if (registered) return;
  registered = true;
  for (const name of Object.keys(BUILTIN_COMPUTE)) registerToolPlace(name, () => builtinComputePlace(name));
}

/** A new place for one of the providers that ship with the SDK. */
export function builtinComputePlace(name: string, commands?: Record<string, string>): ComputeToolPlace {
  return new ComputeToolPlace(BUILTIN_COMPUTE[name](), commands);
}
