/**
 * LLMGuardrail - LLM-based content validation
 */

import type { LLMProvider } from '../llm/providers';
import { FALLBACK_DEFAULT_MODEL } from '../llm/default-model';
import { Logger } from '../utils/logger';

export interface LLMGuardrailConfig {
  name: string;
  criteria: string;
  /** Model name, or a model object to ask directly. */
  llm?: string | LLMProvider;
  threshold?: number;
  verbose?: boolean;
  /** API key for the judge model (default: the provider's environment variable). */
  apiKey?: string;
  /** Base URL for the judge model. */
  baseURL?: string;
  /**
   * Sends the prompt to the judge and returns its answer, in place of `llm`,
   * `apiKey` and `baseURL`. An Agent passes its own model client here.
   */
  complete?: (prompt: string, options?: { signal?: AbortSignal }) => Promise<string>;
  /**
   * What to report when the judge gives no usable verdict (it cannot be reached,
   * or its answer is unclear). `'fail'` (default, as in Python) fails the check;
   * `'warn'` reports `status: 'warning'`, which does not block an answer.
   */
  onError?: 'fail' | 'warn';
}

export interface LLMGuardrailResult {
  status: 'passed' | 'failed' | 'warning';
  score: number;
  message?: string;
  reasoning?: string;
}

/**
 * LLMGuardrail - Use LLM to validate content against criteria
 */
export class LLMGuardrail {
  readonly name: string;
  readonly criteria: string;
  private provider: LLMProvider | null = null;
  private providerPromise: Promise<LLMProvider> | null = null;
  private llmModel: string;
  private threshold: number;
  private verbose: boolean;
  private readonly config: LLMGuardrailConfig;

  constructor(config: LLMGuardrailConfig) {
    if (typeof config.criteria !== 'string') {
      throw new TypeError(`LLMGuardrail "${config.name}" needs \`criteria\`: the rule the content must meet, as text.`);
    }
    this.name = config.name;
    this.criteria = config.criteria;
    if (typeof config.llm === 'object') this.provider = config.llm;
    this.llmModel = (typeof config.llm === 'string' && config.llm) || `openai/${FALLBACK_DEFAULT_MODEL}`;
    this.threshold = config.threshold ?? 0.7;
    this.verbose = config.verbose ?? false;
    this.config = config;
    if (/^[a-z][\w-]*:[\w-]+$/i.test(config.criteria.trim())) {
      void Logger.warn(
        `Guardrail "${config.name}": "${config.criteria}" is not a built-in policy. It is given to a model as a ` +
        'written rule and never changes the text; pass a check function to redact or match content yourself.',
      );
    }
  }

  /**
   * Get the LLM provider (lazy initialization with AI SDK backend)
   */
  private async getProvider(): Promise<LLMProvider> {
    if (this.provider) {
      return this.provider;
    }

    if (!this.providerPromise) {
      this.providerPromise = (async () => {
        const { apiKey, baseURL } = this.config;
        // As for an Agent: a plain model name on a custom endpoint is served by that endpoint.
        const model = baseURL && !this.llmModel.includes('/') ? `openai/${this.llmModel}` : this.llmModel;
        const { resolveBackend } = await import('../llm/backend-resolver');
        const result = await resolveBackend(model, {
          ...(apiKey || baseURL ? { config: { apiKey, baseUrl: baseURL } } : {}),
        });
        this.provider = result.provider;
        return result.provider;
      })();
    }

    return this.providerPromise;
  }

  private async askJudge(prompt: string, signal?: AbortSignal): Promise<string> {
    if (this.config.complete) return signal ? this.config.complete(prompt, { signal }) : this.config.complete(prompt);
    const [provider, { AgentBudget }] = await Promise.all([this.getProvider(), import('../agent/features/budget')]);
    // It has no limit of its own, but the run that it judges for may have one.
    const counted = new AgentBudget(this.name, Infinity).meter(provider, provider.modelId ?? this.llmModel);
    const result = await counted.generateText({ messages: [{ role: 'user', content: prompt }], ...(signal && { signal }) });
    return result.text;
  }

  /** The judge gave no usable verdict. */
  private undecided(message: string, reasoning?: string): LLMGuardrailResult {
    return this.config.onError === 'warn'
      ? { status: 'warning', score: 0.5, message, reasoning }
      : { status: 'failed', score: 0, message, reasoning };
  }

  /**
   * Check content against criteria. `signal` ends the request to the judge.
   */
  async check(content: string, { signal }: { signal?: AbortSignal } = {}): Promise<LLMGuardrailResult> {
    const prompt = `Evaluate the following content against this criteria:

Criteria: ${this.criteria}

Content: ${content}

Respond with a JSON object containing:
- score: number from 0 to 1 (1 = fully meets criteria)
- passed: boolean
- reasoning: brief explanation

JSON response:`;

    try {
      const parsed = this.parseResponse(await this.askJudge(prompt, signal));

      if (this.verbose) {
        console.log(`[LLMGuardrail:${this.name}] Score: ${parsed.score}, Passed: ${parsed.status}`);
      }

      return parsed;
    } catch (error: any) {
      // No verdict, and there will be none: a spent budget ends the run, not only this answer.
      if (error?.name === 'BudgetExceededError' && this.config.onError !== 'warn') throw error;
      return this.undecided(`Guardrail check could not be completed: ${error?.message ?? error}`);
    }
  }

  /**
   * Run guardrail (alias for check)
   */
  async run(content: string, options?: { signal?: AbortSignal }): Promise<LLMGuardrailResult> {
    return this.check(content, options);
  }

  private parseResponse(response: string): LLMGuardrailResult {
    // A reasoning model may think aloud first, and may mark its answer up.
    const answer = String(response ?? '').replace(/^\s*<think>[\s\S]*?<\/think>/i, '');
    const text = answer.replace(/[*`#]/g, '').trim();
    const verdict = jsonVerdict(answer) ?? labelledVerdict(text);
    if (verdict) {
      // An explicit `passed: false` always fails, whatever the score says.
      const ok = verdict.passed !== false && (verdict.score ?? 1) >= this.threshold;
      return {
        status: ok ? 'passed' : 'failed',
        score: verdict.score ?? (ok ? 1 : 0),
        ...(ok ? {} : { message: verdict.reasoning }),
        reasoning: verdict.reasoning,
      };
    }

    // A judge that ignored the JSON request may still answer PASS or FAIL.
    const reasoning = text.substring(0, 200);
    if (/^\W*pass(ed)?(\W*$|[.:,;\n]| +[-\u2013\u2014] )/i.test(text)) {
      return { status: 'passed', score: 1, reasoning };
    }
    if (/^\W*fail(ed)?\b/i.test(text)) return { status: 'failed', score: 0, message: reasoning, reasoning };
    return this.undecided('Guardrail check gave no clear verdict', reasoning);
  }
}

interface Verdict { passed?: boolean; score?: number; reasoning?: string }

const asScore = (value: unknown): number | undefined => {
  const score = typeof value === 'string' && value.trim() ? Number(value) : value;
  return typeof score === 'number' && score >= 0 && score <= 1 ? score : undefined;
};

/** The JSON verdict in `text`, or undefined when it names neither a usable `passed` nor `score`. */
function jsonVerdict(text: string): Verdict | undefined {
  let data: any;
  try {
    data = JSON.parse(text.match(/\{[\s\S]*\}/)?.[0] ?? '');
  } catch {
    return undefined;
  }
  data = Object.fromEntries(Object.entries(data).map(([key, value]) => [key.toLowerCase(), value]));
  const flag = String(data.passed ?? '').toLowerCase();
  const passed = /^(true|yes|1)$/.test(flag) ? true : /^(false|no|0)$/.test(flag) ? false : undefined;
  const score = asScore(data.score);
  // A `passed` that is neither yes nor no is unclear, whatever the score says.
  if (passed === undefined && (score === undefined || flag !== '')) return undefined;
  return { passed, score, reasoning: typeof data.reasoning === 'string' ? data.reasoning : undefined };
}

/**
 * The verdict in an answer that names `passed` but is not valid JSON: plain
 * lines (`passed: false`), or JSON that was cut short or badly quoted.
 */
function labelledVerdict(text: string): Verdict | undefined {
  // The reasoning may quote the content that is being judged.
  const head = text.split(/\breason/i)[0];
  if (!/^\W*(pass(ed)?|score)\b/i.test(head)) return undefined;
  const reasoning = text.substring(0, 200);
  if (/\bpass(ed)?(\W+(false|fail(ed)?)\b|\W*[:=]\W*((not|none|never)\b|(no|0)(?=\s*([^\w\s]|\n|$))))/i.test(head)) {
    return { passed: false, reasoning };
  }
  if (!/\bpassed\W*[:=]\W*(true|yes)["'\s,}]/i.test(`${head}${text.includes('{') ? '' : '\n'}`)) return undefined;
  return { passed: true, score: asScore(head.match(/\bscore\W*[:=]\W*([\d.]+)/i)?.[1]), reasoning };
}

/**
 * Create an LLMGuardrail
 */
export function createLLMGuardrail(config: LLMGuardrailConfig): LLMGuardrail {
  return new LLMGuardrail(config);
}
