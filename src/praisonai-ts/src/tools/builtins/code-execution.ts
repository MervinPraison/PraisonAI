/**
 * Code Execution Tool (Vercel Sandbox)
 * 
 * Execute Python code in a sandboxed Vercel environment.
 * Package: @vercel/sandbox (or ai-sdk-tool-code-execution, where that is installed)
 */

import { isMissingPackage } from '../../utils/optional-import';

import type { ToolMetadata, PraisonTool, ToolExecutionContext } from '../registry/types';
import { MissingDependencyError, MissingEnvVarError, missingEnv } from '../registry/types';

export const CODE_EXECUTION_METADATA: ToolMetadata = {
  id: 'code-execution',
  displayName: 'Code Execution (Vercel Sandbox)',
  description: 'Execute Python code in a secure Vercel Sandbox environment',
  tags: ['sandbox', 'code', 'python', 'execution'],
  requiredEnv: [], // VERCEL_OIDC_TOKEN is auto-provided in Vercel, or use alternative auth
  optionalEnv: ['VERCEL_OIDC_TOKEN', 'VERCEL_TOKEN', 'VERCEL_TEAM_ID', 'VERCEL_PROJECT_ID'],
  loginEnv: [['VERCEL_OIDC_TOKEN'], ['VERCEL_TOKEN', 'VERCEL_TEAM_ID', 'VERCEL_PROJECT_ID']],
  install: {
    npm: 'npm install @vercel/sandbox',
    pnpm: 'pnpm add @vercel/sandbox',
    yarn: 'yarn add @vercel/sandbox',
    bun: 'bun add @vercel/sandbox',
  },
  docsSlug: 'tools/code-execution',
  capabilities: {
    sandbox: true,
    code: true,
  },
  packageName: '@vercel/sandbox',
};

export interface CodeExecutionConfig {
  /** Enable debug logging */
  debug?: boolean;
  /** Execution timeout in ms (default 30000) */
  timeoutMs?: number;
  /** Same as `timeoutMs`: the name in the documentation. */
  timeout?: number;
}

export interface CodeExecutionInput {
  /** Python code to execute */
  code: string;
}

export interface CodeExecutionOutput {
  /** Execution result/output */
  result: string;
  /** Standard output */
  stdout?: string;
  /** Standard error */
  stderr?: string;
  /** Execution success */
  success: boolean;
}

/** Whether Vercel's credentials are set: its own token, or a token with team and project. */
export function hasSandboxCredentials(env: NodeJS.ProcessEnv = process.env): boolean {
  return missingEnv(CODE_EXECUTION_METADATA, env).length === 0;
}

const cut = (text: string) => (text.length > 100_000 ? `${text.slice(0, 100_000)}\n... [cut, ${text.length} characters]` : text);

/** The part of `@vercel/sandbox` that is used here. */
interface VercelSandbox {
  runCommand(command: { cmd: string; args: string[]; signal: AbortSignal }): Promise<{
    exitCode: number;
    stdout(options: { signal: AbortSignal }): Promise<string>;
    stderr(options: { signal: AbortSignal }): Promise<string>;
  }>;
  stop(): Promise<unknown>;
}

/** Run Python code in a new Vercel Sandbox, which is stopped again afterwards. */
export async function runInSandbox(
  code: string,
  options: { timeoutMs?: number; signal?: AbortSignal } = {},
): Promise<CodeExecutionOutput> {
  const { timeoutMs = 30_000, signal: cancel } = options;
  let vercel: { Sandbox: { create(options: object): Promise<VercelSandbox> } } | undefined;
  try {
    // @ts-ignore - Optional dependency
    vercel = await import('@vercel/sandbox');
  } catch (error) {
    if (!isMissingPackage(error, '@vercel/sandbox')) throw error;
  }
  if (!vercel) return runWithToolPackage(code);

  if (!hasSandboxCredentials()) {
    throw new MissingEnvVarError(
      CODE_EXECUTION_METADATA.id,
      'VERCEL_OIDC_TOKEN (or VERCEL_TOKEN, VERCEL_TEAM_ID and VERCEL_PROJECT_ID)',
      CODE_EXECUTION_METADATA.docsSlug,
    );
  }
  const { VERCEL_OIDC_TOKEN, VERCEL_TOKEN: token, VERCEL_TEAM_ID: teamId, VERCEL_PROJECT_ID: projectId } = process.env;
  const sandbox = await vercel.Sandbox.create({
    runtime: 'python3.13',
    // It ends by itself soon after the code should have, even if this process is gone by then.
    timeout: timeoutMs + 30_000,
    persistent: false,
    signal: cancel,
    ...(!VERCEL_OIDC_TOKEN && token && teamId && projectId && { token, teamId, projectId }),
  });
  const limit = new AbortController();
  const timer = setTimeout(() => limit.abort(), timeoutMs);
  const follow = () => limit.abort();
  cancel?.addEventListener('abort', follow, { once: true });
  try {
    cancel?.throwIfAborted();
    const { signal } = limit;
    const command = await sandbox.runCommand({ cmd: 'python3', args: ['-c', code], signal });
    const [stdout, stderr] = await Promise.all([command.stdout({ signal }), command.stderr({ signal })]);
    return { result: cut(stdout), stdout: cut(stdout), stderr: cut(stderr), success: command.exitCode === 0 };
  } catch (error) {
    cancel?.throwIfAborted();
    if (!limit.signal.aborted) throw error;
    return { result: '', stdout: '', stderr: `Stopped after ${timeoutMs / 1000} seconds`, success: false };
  } finally {
    clearTimeout(timer);
    cancel?.removeEventListener('abort', follow);
    await sandbox.stop().catch(() => {}); // It also ends by its own time limit.
  }
}

/** The older package, for those who installed it. It takes no time limit. */
async function runWithToolPackage(code: string): Promise<CodeExecutionOutput> {
  let pkg: { executeCode: (options?: { debug?: boolean }) => { execute?: Function } };
  try {
    // @ts-ignore - Optional dependency
    pkg = await import('ai-sdk-tool-code-execution');
  } catch {
    throw new MissingDependencyError(
      CODE_EXECUTION_METADATA.id,
      CODE_EXECUTION_METADATA.packageName,
      CODE_EXECUTION_METADATA.install,
      CODE_EXECUTION_METADATA.requiredEnv,
      CODE_EXECUTION_METADATA.docsSlug,
    );
  }
  const answer = await pkg.executeCode().execute!({ code }, { toolCallId: 'execute-code', messages: [] });
  if (typeof answer !== 'object' || answer === null) return { result: String(answer ?? ''), success: true };
  const { output = '', stderr, exitCode } = answer as { output?: string; stderr?: string; exitCode?: number };
  return { result: output, stdout: output, ...(stderr && { stderr }), success: (exitCode ?? 0) === 0 };
}

/**
 * Create a Code Execution tool instance
 */
export function codeExecution(config?: CodeExecutionConfig): PraisonTool<CodeExecutionInput, CodeExecutionOutput> {
  return {
    name: 'executeCode',
    description: 'Execute Python code in a secure sandbox environment. Use this for calculations, data processing, and computational tasks. Use print() to see a value.',
    parameters: {
      type: 'object',
      properties: {
        code: {
          type: 'string',
          description: 'Python code to execute',
        },
      },
      required: ['code'],
    },
    execute: async (input: CodeExecutionInput, context?: ToolExecutionContext): Promise<CodeExecutionOutput> => {
      const started = Date.now();
      const signal = context?.signal;
      const result = await runInSandbox(input.code, { timeoutMs: config?.timeoutMs ?? config?.timeout, signal }).catch((error) => {
        // What the user has to set up, or a cancelled run, is not an answer for the model.
        if (error instanceof MissingDependencyError || error instanceof MissingEnvVarError || signal?.aborted) throw error;
        return { result: '', stderr: error instanceof Error ? error.message : String(error), success: false };
      });
      if (config?.debug) console.debug(`[executeCode] ${result.success ? 'ok' : 'failed'} in ${Date.now() - started} ms`);
      return result;
    },
  };
}

/**
 * Factory function for registry
 */
export function createCodeExecutionTool(config?: CodeExecutionConfig): PraisonTool<unknown, unknown> {
  return codeExecution(config) as PraisonTool<unknown, unknown>;
}
