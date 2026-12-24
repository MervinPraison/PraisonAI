/**
 * CodeAgent - Code generation, execution, review, and refactoring
 * 
 * Python parity with praisonaiagents/agent/code_agent.py
 */

import { Agent, SimpleAgentConfig } from './simple';
import { buildChildEnv } from '../utils/child-env';
import { FALLBACK_DEFAULT_MODEL } from '../llm/default-model';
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
export interface CodeAgentConfig {
  /** Agent name */
  name?: string;
  /** LLM model (default: gpt-6-luna) */
  llm?: string;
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
  workingDirectory: process.cwd(),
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
 * - Executing code in a sandboxed environment
 * - Reviewing code for issues and improvements
 * - Refactoring and fixing code
 * - Explaining code functionality
 * 
 * @example
 * ```typescript
 * import { CodeAgent } from 'praisonai';
 * 
 * const agent = new CodeAgent({ name: 'Coder' });
 * 
 * // Generate code
 * const code = await agent.generate('Write a function to calculate fibonacci');
 * 
 * // Execute code
 * const result = await agent.execute("console.log('Hello, World!')");
 * 
 * // Review code
 * const review = await agent.review(code);
 * ```
 */
export class CodeAgent {
  readonly name: string;
  private readonly llm: string;
  private readonly instructions?: string;
  private readonly verbose: boolean;
  private readonly codeConfig: ResolvedCodeConfig;
  private readonly agent: Agent;

  constructor(config: CodeAgentConfig) {
    this.name = config.name || 'CodeAgent';
    this.llm = config.llm || process.env.OPENAI_MODEL_NAME || FALLBACK_DEFAULT_MODEL;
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

    // Create underlying agent for LLM calls
    this.agent = new Agent({
      name: this.name,
      instructions: this.buildSystemPrompt(),
      llm: this.llm,
      verbose: this.verbose,
    });
  }

  private buildSystemPrompt(): string {
    let prompt = `You are an expert programmer and code assistant.
You can generate, review, refactor, fix, and explain code.
Follow best practices and coding standards.
Write clean, well-documented, production-ready code.`;

    if (this.instructions) {
      prompt += `\n\nAdditional instructions: ${this.instructions}`;
    }

    return prompt;
  }

  // =========================================================================
  // Code Generation Methods
  // =========================================================================

  /**
   * Generate code from natural language description.
   * 
   * @param prompt - Natural language description of desired code
   * @param language - Target programming language (default: python)
   * @returns Generated code as string
   */
  async generate(prompt: string, language: string = 'python'): Promise<string> {
    const systemPrompt = `You are an expert ${language} programmer.
Generate clean, well-documented, production-ready code.
Only output the code, no explanations unless asked.
Follow best practices and coding standards.`;

    const response = await this.agent.chat(
      `Generate ${language} code for: ${prompt}`,
    );
    
    return response;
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
   * Execute code in a sandboxed environment.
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
    const langHint = language ? ` (${language})` : '';
    const response = await this.agent.chat(
      `Review the following code${langHint} for issues, bugs, and improvements:\n\n\`\`\`\n${code}\n\`\`\``,
    );
    return response;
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
  async refactor(code: string, instructions?: string): Promise<string> {
    const prompt = instructions
      ? `Refactor the following code according to these instructions: ${instructions}\n\n\`\`\`\n${code}\n\`\`\``
      : `Refactor the following code for better readability, performance, and maintainability:\n\n\`\`\`\n${code}\n\`\`\``;
    
    const response = await this.agent.chat(prompt);
    return response;
  }

  /**
   * Fix bugs in code.
   * 
   * @param code - Code with bugs
   * @param errorMessage - Optional error message to help identify the bug
   * @returns Fixed code
   */
  async fix(code: string, errorMessage?: string): Promise<string> {
    const prompt = errorMessage
      ? `Fix the bug in the following code. Error: ${errorMessage}\n\n\`\`\`\n${code}\n\`\`\``
      : `Fix any bugs in the following code:\n\n\`\`\`\n${code}\n\`\`\``;
    
    const response = await this.agent.chat(prompt);
    return response;
  }

  /**
   * Explain code functionality.
   * 
   * @param code - Code to explain
   * @returns Explanation of the code
   */
  async explain(code: string): Promise<string> {
    const response = await this.agent.chat(
      `Explain what the following code does in detail:\n\n\`\`\`\n${code}\n\`\`\``,
    );
    return response;
  }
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
export function createCodeAgent(config: CodeAgentConfig): CodeAgent {
  return new CodeAgent(config);
}

// ============================================================================
// Executors
// ============================================================================

/** Interpreter command used for each language by `createSubprocessExecutor`. */
const SUBPROCESS_INTERPRETERS: Record<string, { command: string; args: string[] }> = {
  python: { command: process.env.PRAISONAI_PYTHON ?? 'python3', args: ['-c'] },
  python3: { command: process.env.PRAISONAI_PYTHON ?? 'python3', args: ['-c'] },
  javascript: { command: process.execPath, args: ['-e'] },
  node: { command: process.execPath, args: ['-e'] },
  bash: { command: 'bash', args: ['-c'] },
  sh: { command: 'sh', args: ['-c'] },
};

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
  interpreters: Record<string, { command: string; args: string[] }> = SUBPROCESS_INTERPRETERS,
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

    const { spawn } = await import('child_process');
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
