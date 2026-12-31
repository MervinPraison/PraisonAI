/**
 * Guardrails - Input/output validation and safety checks
 * 
 * Python parity with praisonaiagents/guardrails module
 */

import { setHidden } from '../utils/hidden';
import { matchesRegex } from '../utils/matches-regex';

export type GuardrailStatus = 'passed' | 'failed' | 'warning';

export interface GuardrailResult {
  status: GuardrailStatus;
  message?: string;
  details?: Record<string, any>;
  modifiedContent?: string;
}

// ============================================================================
// GuardrailValidationResult (Python parity)
// ============================================================================

/**
 * Result of a guardrail validation.
 * 
 * Python parity: praisonaiagents/guardrails/guardrail_result.py:13-43
 * 
 * This is the Pydantic-style result that matches the Python SDK.
 */
export interface GuardrailValidationResult {
  /** Whether the guardrail check passed */
  success: boolean;
  /** The result if modified, or null if unchanged */
  result: string | null;
  /** Error message if validation failed */
  error: string;
}

/**
 * Create a GuardrailValidationResult with defaults.
 */
export function createGuardrailValidationResult(
  config: Partial<GuardrailValidationResult> = {}
): GuardrailValidationResult {
  return {
    success: config.success ?? false,
    result: config.result ?? null,
    error: config.error ?? '',
  };
}

/**
 * Create a GuardrailValidationResult from a tuple.
 * 
 * Python parity: praisonaiagents/guardrails/guardrail_result.py:20-43
 */
export function guardrailResultFromTuple(
  tuple: [boolean, string | null]
): GuardrailValidationResult {
  const [success, data] = tuple;
  
  if (success) {
    return {
      success: true,
      result: data,
      error: '',
    };
  } else {
    return {
      success: false,
      result: null,
      error: data ?? 'Guardrail validation failed',
    };
  }
}

export type GuardrailFunction = (
  content: string,
  context?: GuardrailContext
) => Promise<GuardrailResult> | GuardrailResult;

export interface GuardrailContext {
  role: 'input' | 'output';
  agentName?: string;
  sessionId?: string;
  metadata?: Record<string, any>;
  /** Aborts when the run ends before the check does: pass it to the requests that the check makes. */
  signal?: AbortSignal;
}

export interface GuardrailConfig {
  name: string;
  description?: string;
  check: GuardrailFunction;
  onFail?: 'block' | 'warn' | 'modify';
}

/**
 * Guardrails with their retry settings, as in Python's `GuardrailConfig`:
 * `{ validator: check, maxRetries: 5 }` or `{ llmValidator: 'Be polite' }`.
 */
export interface GuardrailSettings<Check = GuardrailFunction> {
  /** A check function. */
  validator?: Check;
  /** Several check functions; all must accept the answer. */
  validators?: Check[];
  /** A rule in words, judged by the agent's model. */
  llmValidator?: string;
  /** How often a rejected answer goes back to the model (default 3). */
  maxRetries?: number;
  /**
   * After a rejection: `'retry'` (default) asks again, then throws; `'raise'`
   * throws at once; `'skip'` and `'warn'` log a warning and keep the answer.
   */
  onFail?: 'retry' | 'raise' | 'skip' | 'warn' | (string & {});
}

/** Retries of a rejected answer when nothing else is set (Python `max_guardrail_retries`). */
export const DEFAULT_GUARDRAIL_RETRIES = 3;

/** `guardrails: ['strict', { validator }]`: a preset sets the retries only, as in Python. */
const PRESET_RETRIES = new Map([['strict', 5], ['permissive', 1], ['safety', 3]]);

const isSettings = (entry: unknown): entry is GuardrailSettings<any> =>
  typeof entry === 'object' && entry !== null && !(entry instanceof Guardrail)
  && typeof (entry as { check?: unknown }).check !== 'function';

/**
 * One entry per guardrail out of what `guardrails` accepts, with the retries it
 * asks for. An object that holds nothing to check is an error: it would
 * otherwise look like protection and do nothing.
 */
export function expandGuardrails<Entry>(
  input: Entry | Entry[]
): { entries: Array<{ entry: Entry; onFail: 'block' | 'warn' }>; maxRetries: number } {
  let list = Array.isArray(input) ? input : [input];
  let preset: number | undefined;
  if (typeof list[0] === 'string' && PRESET_RETRIES.has(list[0]) && isSettings(list[1])) {
    preset = PRESET_RETRIES.get(list[0]);
    list = list.slice(1);
  }
  const retries: number[] = [];
  const entries = list.flatMap((entry) => {
    if (!isSettings(entry)) {
      retries.push(preset ?? DEFAULT_GUARDRAIL_RETRIES);
      return [{ entry, onFail: 'block' as const }];
    }
    const { validator, validators, llmValidator, maxRetries, onFail = 'retry' } = entry as GuardrailSettings<any>;
    const checks = [validator, ...(validators ?? []), llmValidator].filter((check) => check !== undefined && check !== null);
    if (checks.length === 0) {
      throw new TypeError('A guardrail needs something to check: pass `check` (with a `name`), `validator`, `validators` or `llmValidator`.');
    }
    if (!['retry', 'raise', 'skip', 'warn', 'block'].includes(onFail)) {
      throw new TypeError(`Guardrail onFail "${onFail}" is unknown: use 'retry', 'raise', 'skip' or 'warn'.`);
    }
    if (maxRetries !== undefined && !(maxRetries >= 0)) {
      throw new RangeError(`Guardrail maxRetries must be 0 or more, not ${maxRetries}.`);
    }
    const keep = onFail === 'skip' || onFail === 'warn';
    if (!keep) retries.push(onFail === 'raise' ? 0 : maxRetries ?? preset ?? DEFAULT_GUARDRAIL_RETRIES);
    return checks.map((check) => ({ entry: check as Entry, onFail: keep ? 'warn' as const : 'block' as const }));
  });
  return { entries, maxRetries: Math.max(0, ...retries) };
}

/**
 * What a check answered, in any form that a guardrail may use: true or false, `[ok, text]`, Python's
 * `{ success, result, error }`, or a `GuardrailResult`. Anything else has failed: it cannot be told from a refusal.
 */
function readResult(answer: unknown, name: string): GuardrailResult {
  if (typeof answer === 'boolean') return { status: answer ? 'passed' : 'failed' };
  const result = answer as (GuardrailResult & GuardrailValidationResult) | null | undefined;
  const python = typeof result?.success === 'boolean' && result.status === undefined;
  if (Array.isArray(answer) || python) {
    const [ok, value] = python ? [result.success, result.success ? result.result : result.error] : answer as unknown[];
    const text = typeof value === 'string' ? value : undefined;
    return ok ? { status: 'passed', modifiedContent: text } : { status: 'failed', message: text };
  }
  if (result && ['passed', 'failed', 'warning'].includes(result.status)) return result;
  return { status: 'failed', message: `The check of guardrail "${name}" gave no readable result. Return true, false, [ok, text] or { status: 'passed' | 'failed' }.` };
}

/**
 * Guardrail class
 */
export class Guardrail {
  readonly name: string;
  readonly description: string;
  readonly check: GuardrailFunction;
  readonly onFail: 'block' | 'warn' | 'modify';

  constructor(config: GuardrailConfig) {
    this.name = config.name;
    this.description = config.description || `Guardrail: ${config.name}`;
    // Called on its own object: the check of an LLMGuardrail or another class needs `this`.
    this.check = (content, context) => config.check(content, context);
    this.onFail = config.onFail || 'block';
    // What tells it from another one (`workflows/step-cache.ts`).
    setHidden(this, { given: [config.check, (config as { criteria?: unknown }).criteria] });
  }

  async run(content: string, context?: GuardrailContext): Promise<GuardrailResult> {
    try {
      return readResult(await this.check(content, context), this.name);
    } catch (error: any) {
      // No verdict: a spent budget ends the run, not only this answer.
      if (error?.name === 'BudgetExceededError' && this.onFail === 'block') throw error;
      return {
        status: 'failed',
        message: `Guardrail error: ${error.message}`,
        details: { error: error.message },
      };
    }
  }
}

/**
 * Create a guardrail
 */
export function guardrail(config: GuardrailConfig): Guardrail {
  return new Guardrail(config);
}

/**
 * Guardrail Manager - Run multiple guardrails
 */
export class GuardrailManager {
  private guardrails: Guardrail[] = [];

  add(g: Guardrail): this {
    this.guardrails.push(g);
    return this;
  }

  async runAll(
    content: string,
    context?: GuardrailContext
  ): Promise<{ passed: boolean; results: Array<{ name: string; result: GuardrailResult }> }> {
    const results: Array<{ name: string; result: GuardrailResult }> = [];
    let passed = true;

    for (const g of this.guardrails) {
      const result = await g.run(content, context);
      results.push({ name: g.name, result });

      if (result.status === 'failed') {
        passed = false;
        if (g.onFail === 'block') {
          break;
        }
      }
    }

    return { passed, results };
  }

  get count(): number {
    return this.guardrails.length;
  }
}

/**
 * Built-in guardrails
 */
export const builtinGuardrails = {
  /**
   * Check for maximum length
   */
  maxLength: (maxChars: number): Guardrail => {
    return guardrail({
      name: 'max_length',
      description: `Ensure content is under ${maxChars} characters`,
      check: (content) => {
        if (content.length > maxChars) {
          return {
            status: 'failed',
            message: `Content exceeds maximum length of ${maxChars} characters`,
            details: { length: content.length, max: maxChars },
          };
        }
        return { status: 'passed' };
      },
    });
  },

  /**
   * Check for minimum length
   */
  minLength: (minChars: number): Guardrail => {
    return guardrail({
      name: 'min_length',
      description: `Ensure content is at least ${minChars} characters`,
      check: (content) => {
        if (content.length < minChars) {
          return {
            status: 'failed',
            message: `Content is below minimum length of ${minChars} characters`,
            details: { length: content.length, min: minChars },
          };
        }
        return { status: 'passed' };
      },
    });
  },

  /**
   * Check for blocked words
   */
  blockedWords: (words: string[]): Guardrail => {
    return guardrail({
      name: 'blocked_words',
      description: 'Check for blocked words',
      check: (content) => {
        const lowerContent = content.toLowerCase();
        const found = words.filter(w => lowerContent.includes(w.toLowerCase()));
        if (found.length > 0) {
          return {
            status: 'failed',
            message: `Content contains blocked words`,
            details: { blockedWords: found },
          };
        }
        return { status: 'passed' };
      },
    });
  },

  /**
   * Check for required words
   */
  requiredWords: (words: string[]): Guardrail => {
    return guardrail({
      name: 'required_words',
      description: 'Check for required words',
      check: (content) => {
        const lowerContent = content.toLowerCase();
        const missing = words.filter(w => !lowerContent.includes(w.toLowerCase()));
        if (missing.length > 0) {
          return {
            status: 'failed',
            message: `Content missing required words`,
            details: { missingWords: missing },
          };
        }
        return { status: 'passed' };
      },
    });
  },

  /**
   * Regex pattern check
   */
  pattern: (regex: RegExp, mustMatch: boolean = true): Guardrail => {
    return guardrail({
      name: 'pattern',
      description: `Check content against pattern: ${regex}`,
      check: (content) => {
        const matches = matchesRegex(regex, content);
        if (mustMatch && !matches) {
          return {
            status: 'failed',
            message: `Content does not match required pattern`,
            details: { pattern: regex.toString() },
          };
        }
        if (!mustMatch && matches) {
          return {
            status: 'failed',
            message: `Content matches forbidden pattern`,
            details: { pattern: regex.toString() },
          };
        }
        return { status: 'passed' };
      },
    });
  },

  /**
   * JSON validity check
   */
  validJson: (): Guardrail => {
    return guardrail({
      name: 'valid_json',
      description: 'Ensure content is valid JSON',
      check: (content) => {
        try {
          JSON.parse(content);
          return { status: 'passed' };
        } catch (e: any) {
          return {
            status: 'failed',
            message: 'Content is not valid JSON',
            details: { error: e.message },
          };
        }
      },
    });
  },
};

export { GuardrailRetry } from './retry';

// ============================================================================
// Per-tool guardrails (Python parity: guardrails/tool_guardrails.py)
// ============================================================================

export {
  INPUT,
  OUTPUT,
  ATTR_FOR,
  METHOD_FOR,
  ToolInputGuardrail,
  ToolOutputGuardrail,
  ToolGuardrailChain,
  buildToolGuardrails,
  getToolGuardrailChain,
  interpretGuardrailOutcome,
  isToolGuardrailDenial,
  toolGuardrailDenial,
  type GuardrailDirection,
  type GuardrailVerdict,
  type ToolGuardrailSpec,
  type ToolGuardrailLike,
  type ToolGuardrailDenial,
} from './tool-guardrails';
