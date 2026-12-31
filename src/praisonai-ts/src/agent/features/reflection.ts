/**
 * Self-reflection (Python parity: `Agent(reflection=...)`, `ReflectionConfig`,
 * and the reflection loop in `agent/chat_mixin.py`).
 *
 * After the model answers, it is asked to critique its own response and to
 * say whether the answer is satisfactory. An unsatisfactory answer is
 * regenerated using the critique, up to `maxIterations` times; a
 * satisfactory verdict only counts once `minIterations` reflections have run.
 *
 * The loop is written against a `complete(messages, schema?)` callback so it
 * can be tested without a provider and so the Agent decides which transport
 * (OpenAI-compatible service or AI SDK backend) performs the calls.
 */
import { jsonIn } from '../../schema/json-in-text';
import { BudgetExceededError } from '../../tools/registry/types';
import type { ReflectionConfig } from './reflection-option';

export { REFLECTION_PRESETS, resolveReflection, type ReflectionConfig } from './reflection-option'; // for 1.13.0's deep imports

/** Python's default critique instruction. */
export const DEFAULT_REFLECTION_INSTRUCTION = 'Identify any flaws, improvements, or actions.';

/** Python: "Now regenerate your response using the reflection you made". */
export const REGENERATE_PROMPT = 'Now regenerate your response using the reflection you made';

/** Structured-output schema for the critique (Python `ReflectionOutput`). */
export const REFLECTION_OUTPUT_SCHEMA: Record<string, unknown> = {
  type: 'object',
  properties: {
    reflection: { type: 'string' },
    satisfactory: { type: 'string', enum: ['yes', 'no'] },
  },
  required: ['reflection', 'satisfactory'],
  additionalProperties: false,
};

/** Python's reflection prompt, verbatim in structure. */
export function buildReflectionPrompt(response: string, instruction?: string): string {
  return [
    '',
    `Reflect on your previous response: '${response}'.`,
    instruction || DEFAULT_REFLECTION_INSTRUCTION,
    `Provide a "satisfactory" status ('yes' or 'no').`,
    `Output MUST be JSON with 'reflection' and 'satisfactory'.`,
    '',
  ].join('\n');
}

export interface ReflectionOutput {
  reflection: string;
  satisfactory: 'yes' | 'no';
}

/**
 * Parse the critique. Accepts a bare JSON object or one wrapped in a code
 * fence (Python `clean_json_output`). Throws when no verdict can be read.
 */
export function parseReflectionOutput(text: string): ReflectionOutput {
  const parsed = jsonIn(text)?.value;
  const verdict = String(parsed?.satisfactory ?? '').trim().toLowerCase();
  if (verdict !== 'yes' && verdict !== 'no') {
    throw new Error(`Reflection output has no yes/no "satisfactory" field: ${text}`);
  }
  return { reflection: String(parsed.reflection ?? ''), satisfactory: verdict };
}

/** A conversation message as the loop manipulates it. */
export interface ReflectionMessage {
  role: string;
  content: string | null;
  [key: string]: unknown;
}

export interface ReflectionRound {
  reflection: string;
  satisfactory: 'yes' | 'no';
  /** The response the critique was about. */
  response: string;
}

export interface RunReflectionLoopOptions {
  /** The model's first answer. */
  response: string;
  /** The conversation so far (system + history + prompt). Mutated: the critique exchange is appended. */
  messages: ReflectionMessage[];
  config: ReflectionConfig;
  /**
   * Ask the model for a completion of `messages`. A critique comes with a `schema`,
   * and so does a new answer when there is an `answerSchema`; the Agent may honour
   * it with response_format or ignore it and rely on the prompt.
   */
  complete: (messages: ReflectionMessage[], schema?: Record<string, unknown>) => Promise<string>;
  /** What a new answer has to fit, as JSON Schema. */
  answerSchema?: Record<string, unknown>;
  /** Ends the loop when it aborts. */
  signal?: AbortSignal;
  /** Observer for each critique (Python's `display_self_reflection`). */
  onReflection?: (round: ReflectionRound) => void;
}

/**
 * Run Python's reflection loop and return the accepted response together
 * with every critique that was made.
 */
export async function runReflectionLoop(opts: RunReflectionLoopOptions): Promise<{ response: string; rounds: ReflectionRound[]; rewritten: boolean }> {
  const { config, messages, complete } = opts;
  const rounds: ReflectionRound[] = [];
  let response = opts.response;
  let rewritten = false;
  let count = 0;

  for (;;) {
    messages.push({ role: 'user', content: buildReflectionPrompt(response, config.prompt) });
    let output: ReflectionOutput;
    try {
      const raw = await complete(messages, REFLECTION_OUTPUT_SCHEMA);
      output = parseReflectionOutput(raw);
    } catch (err) {
      // A spent budget or a cancelled run must stop here, not count as a failed critique.
      if (err instanceof BudgetExceededError || opts.signal?.aborted) throw err;
      // Python: a failed critique is recorded, counted, and the loop moves on.
      messages.push({ role: 'assistant', content: 'Self Reflection failed.' });
      count++;
      // Asked this way round, a limit that is no number ends the loop too.
      if (!(count < config.maxIterations)) return { response, rounds, rewritten };
      continue;
    }
    rounds.push({ ...output, response });
    opts.onReflection?.({ ...output, response });
    messages.push({ role: 'assistant', content: `Self Reflection: ${output.reflection} Satisfactory?: ${output.satisfactory}` });

    // Only consider satisfactory after the minimum number of reflections.
    if (output.satisfactory === 'yes' && count >= config.minIterations - 1) return { response, rounds, rewritten };
    if (!(count < config.maxIterations - 1)) return { response, rounds, rewritten };

    messages.push({ role: 'user', content: REGENERATE_PROMPT });
    rewritten = true;
    response = await complete(messages, opts.answerSchema).catch((error) => {
      // Cut or refused: text that does not fit, which costs the run no more than its improvement.
      if (opts.answerSchema && !opts.signal?.aborted && /^(TOKEN_LIMIT|REFUSED)$/.test(error?.code)) return String(error.partialText ?? '');
      throw error;
    });
    messages.push({ role: 'assistant', content: response });
    count++;
  }
}
