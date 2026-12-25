/**
 * CodeAgent - Code generation, execution, review, and refactoring
 * 
 * Python parity with praisonaiagents/agent/code_agent.py
 */

import { Agent, SimpleAgentConfig } from './simple';
import { buildChildEnv } from '../utils/child-env';
import { FALLBACK_DEFAULT_MODEL } from '../llm/default-model';
import { connectionOf } from '../llm/openaiClientOptions';
import type { ConnectionOptions } from '../llm/provider-for';
import { setHidden } from '../utils/hidden';
import { nodeBuiltin } from '../utils/node-builtin';
import { timerDelay } from '../utils/timers';

// ============================================================================
// Configuration Types
// ============================================================================

/**
 * Configuration for CodeAgent.
 * Python parity with CodeConfig dataclass.
 */
export interface CodeConfig {
  /**
   * Advisory isolation hint passed through to `executor` (default: true).
   *
   * This flag does NOT by itself enable, disable, or sandbox any execution.
   * It used to: `sandbox: false` was the only setting under which `execute()`
   * ran anything, and what it ran was in-process `eval()` of model-generated
   * code. The option that reads as the safety toggle was the dangerous one, so
   * that path is gone. Code now runs only when an `executor` is supplied
   * explicitly, and the executor decides what `sandbox` means for it.
   */
  sandbox?: boolean;
  /**
   * Explicit code runner. Without one, `execute()` runs nothing and says so.
   *
   * Executing model-generated code is opt-in by naming a runner, never by
   * flipping a boolean. `createSubprocessExecutor()` in this module is a
   * ready-made out-of-process runner; pass your own to target a container,
   * a VM, or a remote sandbox service.
   */
  executor?: CodeExecutor;
  /** Execution timeout in seconds */
  timeout?: number;
  /** List of allowed programming languages */
  allowedLanguages?: string[];
  /** Maximum output length in characters */
  maxOutputLength?: number;
  /** Working directory for code execution */
  workingDirectory?: string;
  /** Environment variables for execution */
  environment?: Record<string, string>;
}

/**
 * Context handed to a {@link CodeExecutor}.
 */
export interface CodeExecutorContext {
  /** Advisory isolation hint from `CodeConfig.sandbox`. */
  sandbox: boolean;
  /** Execution timeout in seconds. */
  timeout: number;
  /** Working directory for execution. */
  workingDirectory: string;
  /** Extra environment variables for execution. */
  environment: Record<string, string>;
  /** Maximum output length in characters. */
  maxOutputLength: number;
}

/**
 * A pluggable code runner. Supplying one is the only way to make
 * `CodeAgent.execute()` run code.
 */
export type CodeExecutor = (
  code: string,
  language: string,
  context: CodeExecutorContext,
) => Promise<CodeExecutionResult>;

/**
 * Result of code execution.
 */
export interface CodeExecutionResult {
  /** Whether execution was successful */
  success: boolean;
  /** Standard output from execution */
  output: string;
  /** Error message if execution failed */
  error?: string;
  /** Exit code from execution */
  exitCode: number;
  /** Execution time in seconds */
  executionTime: number;
}

/**
 * Configuration for creating a CodeAgent.
 */
export interface CodeAgentConfig extends ConnectionOptions {
  /** Agent name */
  name?: string;
  /** LLM model (default: gpt-6-luna) */
  llm?: string;
  /** The same as `llm`, under Python's name */
  model?: string;
  /** Code configuration (bool, object, or CodeConfig) */
  code?: boolean | CodeConfig;
  /** System instructions */
  instructions?: string;
  /** Enable verbose output */
  verbose?: boolean;
}

// ============================================================================
// Default Configuration
// ============================================================================

type ResolvedCodeConfig = Required<Omit<CodeConfig, 'executor'>> & {
  executor?: CodeExecutor;
};

const DEFAULT_CODE_CONFIG: ResolvedCodeConfig = {
  sandbox: true,
  timeout: 30,
  allowedLanguages: ['python'],
  maxOutputLength: 10000,
  // Read when an agent is made: a web page that only imports this file has no `process`.
  get workingDirectory() { return process.cwd(); },
  environment: {},
};

// ============================================================================
// CodeAgent Class
// ============================================================================

/**
 * Agent for code generation, execution, review, and refactoring.
 * 
 * This agent provides capabilities for:
 * - Generating code from natural language descriptions
 * - Executing code with the `executor` you name
 * - Reviewing code for issues and improvements
 * - Refactoring and fixing code
 * - Explaining code functionality
 * 
 * @example
 * ```typescript
 * import { CodeAgent, createSubprocessExecutor } from 'praisonai';
 * 
 * const agent = new CodeAgent({ name: 'Coder', code: { executor: createSubprocessExecutor() } });
 * 
 * // Generate code
 * const code = await agent.generate('Write a function to calculate fibonacci');
 * 
 * // Execute code
 * const result = await agent.execute("print('Hello, World!')");
 * 
 * // Review code
 * const review = await agent.review(code);
 * ```
 */
export class CodeAgent {
  readonly name: string;
  private readonly llm: string;
  private readonly connection!: ConnectionOptions;
  private readonly instructions?: string;
  private readonly verbose: boolean;
  private readonly codeConfig: ResolvedCodeConfig;

  constructor(config: CodeAgentConfig = {}) {
    this.name = config.name || 'CodeAgent';
    this.llm = config.llm || config.model || process.env.OPENAI_MODEL_NAME || FALLBACK_DEFAULT_MODEL;
    setHidden(this, { connection: connectionOf(config) });
    this.instructions = config.instructions;
    this.verbose = config.verbose ?? true;

    // Resolve code configuration
    if (config.code === undefined || config.code === true) {
      this.codeConfig = { ...DEFAULT_CODE_CONFIG };
    } else if (typeof config.code === 'object') {
      this.codeConfig = { ...DEFAULT_CODE_CONFIG, ...config.code };
    } else {
      this.codeConfig = { ...DEFAULT_CODE_CONFIG };
    }
  }

  /** Ask the model one thing. Nothing is remembered, so a review is not swayed by the task before it. */
  private ask(system: string, user: string): Promise<string> {
    const instructions = this.instructions ? `${system}\n\nAdditional instructions: ${this.instructions}` : system;
    return new Agent({ name: this.name, instructions, llm: this.llm, ...this.connection, verbose: this.verbose }).chat(user);
  }

  /** The same for an answer that is only code: without the Markdown fence that models like to put around it. */
  private async askForCode(system: string, user: string): Promise<string> {
    const answer = await this.ask(system, user);
    const fenced = /^\s*(`{3,})[^\n`]*\n([\s\S]*?)\n?\1\s*$/.exec(answer);
    // More than one block: which of them is wanted is not for us to say.
    return fenced && !fenced[2].split('\n').some((line) => line.startsWith(fenced[1])) ? fenced[2] : answer;
  }

  // =========================================================================
  // Code Generation Methods
  // =========================================================================

  /**
   * Generate code from natural language description.
   * 
   * @param prompt - Natural language description of desired code
   * @param language - Target programming language (default: python)
   * @returns Generated code as string, ready for `execute()`
   */
  async generate(prompt: string, language: string = 'python'): Promise<string> {
    return this.askForCode(`You are an expert ${language} programmer.
Generate clean, well-documented, production-ready code.
Only output the code, no explanations unless asked.
Follow best practices and coding standards.`, `Generate ${language} code for: ${prompt}`);
  }

  /**
   * Alias for generate() method.
   */
  async generateCode(prompt: string, language: string = 'python'): Promise<string> {
    return this.generate(prompt, language);
  }

  // =========================================================================
  // Code Execution Methods
  // =========================================================================

  /**
   * Execute code with the configured `executor`. Without one, nothing runs.
   * 
   * @param code - Code to execute
   * @param language - Programming language (default: python)
   * @returns Execution result
   */
  async execute(code: string, language: string = 'python'): Promise<CodeExecutionResult> {
    // Check if language is allowed
    if (!this.codeConfig.allowedLanguages.includes(language)) {
      return {
        success: false,
        output: '',
        error: `Language '${language}' is not allowed. Allowed: ${this.codeConfig.allowedLanguages.join(', ')}`,
        exitCode: 1,
        executionTime: 0,
      };
    }

    const startTime = Date.now();

    // No executor, no execution. There is deliberately no built-in fallback:
    // the previous one was in-process `eval()` reachable by setting
    // `sandbox: false`, i.e. the option that reads as a safety toggle was the
    // only one that ran code, and it ran it unsandboxed in this process.
    const executor = this.codeConfig.executor;
    if (!executor) {
      return {
        success: false,
        output: '',
        error:
          `No code executor is configured, so '${language}' code was not run. ` +
          'Pass one explicitly, e.g. ' +
          "`new CodeAgent({ code: { executor: createSubprocessExecutor() } })`, " +
          'or supply your own container/VM runner.',
        exitCode: 1,
        executionTime: (Date.now() - startTime) / 1000,
      };
    }

    try {
      return await executor(code, language, {
        sandbox: this.codeConfig.sandbox,
        timeout: this.codeConfig.timeout,
        workingDirectory: this.codeConfig.workingDirectory,
        environment: this.codeConfig.environment,
        maxOutputLength: this.codeConfig.maxOutputLength,
      });
    } catch (error) {
      return {
        success: false,
        output: '',
        error: error instanceof Error ? error.message : String(error),
        exitCode: 1,
        executionTime: (Date.now() - startTime) / 1000,
      };
    }
  }

  /**
   * Alias for execute() method.
   */
  async executeCode(code: string, language: string = 'python'): Promise<CodeExecutionResult> {
    return this.execute(code, language);
  }

  // =========================================================================
  // Code Review Methods
  // =========================================================================

  /**
   * Review code for issues and improvements.
   * 
   * @param code - Code to review
   * @param language - Programming language
   * @returns Review feedback
   */
  async review(code: string, language?: string): Promise<string> {
    return this.ask(`You are an expert ${language ? `${language} ` : ''}code reviewer.
Analyze the code for:
1. Bugs and potential issues
2. Security vulnerabilities
3. Performance problems
4. Code style and best practices
5. Suggestions for improvement

Provide clear, actionable feedback.`, `Review this code:\n\n${block(code, language)}`);
  }

  /**
   * Alias for review() method.
   */
  async reviewCode(code: string, language?: string): Promise<string> {
    return this.review(code, language);
  }

  // =========================================================================
  // Code Refactoring Methods
  // =========================================================================

  /**
   * Refactor code for better quality.
   * 
   * @param code - Code to refactor
   * @param instructions - Specific refactoring instructions
   * @returns Refactored code
   */
  async refactor(code: string, instructions?: string, language?: string): Promise<string> {
    return this.askForCode(`You are an expert ${language ? `${language} ` : ''}programmer.
Refactor the code to improve:
1. Readability and maintainability
2. Performance where possible
3. Code organization
4. Following best practices

Only output the refactored code.`, `Refactor this code:\n\n${block(code, language)}${instructions ? `\n\nSpecific instructions: ${instructions}` : ''}`);
  }

  /**
   * Fix bugs in code.
   * 
   * @param code - Code with bugs
   * @param errorMessage - Optional error message to help identify the bug
   * @returns Fixed code
   */
  async fix(code: string, errorMessage?: string, language?: string): Promise<string> {
    return this.askForCode(`You are an expert ${language ? `${language} ` : ''}debugger.
Fix the bugs in the code. Only output the fixed code.
Ensure the fix:
1. Addresses the root cause
2. Doesn't introduce new bugs
3. Maintains existing functionality`, `Fix this code:\n\n${block(code, language)}${errorMessage ? `\n\nError/Bug description: ${errorMessage}` : ''}`);
  }

  /**
   * Explain code functionality.
   * 
   * @param code - Code to explain
   * @returns Explanation of the code
   */
  async explain(code: string, language?: string): Promise<string> {
    return this.ask(`You are an expert ${language ? `${language} ` : ''}programmer and teacher.
Explain the code in clear, simple terms that anyone can understand.
Include:
1. What the code does overall
2. Key components and their purpose
3. How data flows through the code
4. Any important patterns or techniques used`, `Explain this code:\n\n${block(code, language)}`);
  }
}

function block(code: string, language = ''): string {
  return `\`\`\`${language}\n${code}\n\`\`\``;
}

// ============================================================================
// Factory Function
// ============================================================================

/**
 * Create a CodeAgent instance.
 * 
 * @param config - CodeAgent configuration
 * @returns CodeAgent instance
 */
export function createCodeAgent(config: CodeAgentConfig = {}): CodeAgent {
  return new CodeAgent(config);
}

// ============================================================================
// Executors
// ============================================================================

/** Interpreter command used for each language by `createSubprocessExecutor`. */
const subprocessInterpreters = (): Record<string, { command: string; args: string[] }> => ({
  python: { command: process.env.PRAISONAI_PYTHON ?? 'python3', args: ['-c'] },
  python3: { command: process.env.PRAISONAI_PYTHON ?? 'python3', args: ['-c'] },
  javascript: { command: process.execPath, args: ['-e'] },
  node: { command: process.execPath, args: ['-e'] },
  bash: { command: 'bash', args: ['-c'] },
  sh: { command: 'sh', args: ['-c'] },
});

/**
 * Build an out-of-process code executor for {@link CodeConfig.executor}.
 *
 * Importing and passing this function is an explicit, visible decision to run
 * model-generated code. That is the point: execution is granted by naming a
 * runner, never by flipping a boolean that reads as a safety toggle.
 *
 * The code runs in a child process with its own cwd, environment and timeout,
 * so it cannot reach into the host process the way the removed in-process
 * `eval()` path could. A child process is *not* a security sandbox -- it shares
 * the host filesystem, network and user. For untrusted code use a container,
 * microVM or remote sandbox service and pass that as the executor instead.
 *
 * @example
 * ```typescript
 * import { CodeAgent, createSubprocessExecutor } from 'praisonai';
 *
 * const agent = new CodeAgent({
 *   code: { executor: createSubprocessExecutor(), allowedLanguages: ['python'] },
 * });
 * const result = await agent.execute('print(2 + 2)', 'python');
 * ```
 */
export function createSubprocessExecutor(
  interpreters: Record<string, { command: string; args: string[] }> = subprocessInterpreters(),
): CodeExecutor {
  return async (code, language, context) => {
    const startTime = Date.now();
    const interpreter = interpreters[language];
    if (!interpreter) {
      return {
        success: false,
        output: '',
        error:
          `No interpreter is registered for '${language}'. Known: ` +
          `${Object.keys(interpreters).join(', ')}.`,
        exitCode: 1,
        executionTime: 0,
      };
    }

    const { spawn } = await nodeBuiltin('child_process');
    const limit = context.maxOutputLength;

    return await new Promise<CodeExecutionResult>((resolve) => {
      // `detached` puts the child in its own process group so a timeout can
      // signal the whole tree (negative pid), not just the interpreter. Runners
      // like `bash -c` and `sh -c` spawn descendants that would otherwise
      // outlive the timeout and keep consuming host resources.
      const child = spawn(interpreter.command, [...interpreter.args, code], {
        cwd: context.workingDirectory,
        env: buildChildEnv(context.environment),
        detached: process.platform !== 'win32',
      });

      // Output is capped as it arrives, not after the process closes: a program
      // that prints without pause could otherwise buffer unbounded data and
      // exhaust host memory before the timeout or the final truncation ran.
      // One extra character past the limit is retained only as a "was
      // truncated" marker, then sliced back on settle.
      let stdout = '';
      let stderr = '';
      let timedOut = false;
      const capped = (buf: string, chunk: string) =>
        buf.length > limit ? buf : buf + chunk;

      const killTree = (signal: NodeJS.Signals) => {
        if (child.pid !== undefined && process.platform !== 'win32') {
          try {
            process.kill(-child.pid, signal);
            return;
          } catch {
            // Group already gone or never created; fall back to the child.
          }
        }
        child.kill(signal);
      };

      const timer = setTimeout(() => {
        timedOut = true;
        killTree('SIGKILL');
      }, timerDelay(context.timeout * 1000));

      child.stdout?.on('data', (chunk) => {
        stdout = capped(stdout, String(chunk));
      });
      child.stderr?.on('data', (chunk) => {
        stderr = capped(stderr, String(chunk));
      });

      const truncate = (text: string) =>
        text.length > limit ? text.slice(0, limit) : text;

      const settle = (exitCode: number, error?: string) => {
        clearTimeout(timer);
        resolve({
          success: exitCode === 0 && !error,
          output: truncate(stdout),
          error: error ?? (stderr ? truncate(stderr) : undefined),
          exitCode,
          executionTime: (Date.now() - startTime) / 1000,
        });
      };

      child.on('error', (err) => settle(1, err.message));
      child.on('close', (exitCode) => {
        if (timedOut) {
          settle(124, `Execution timed out after ${context.timeout}s.`);
          return;
        }
        settle(exitCode ?? 1);
      });
    });
  };
}
