/** What the `reflection` option of an Agent means. The loop itself (`./reflection`) is loaded by the first answer it improves. */
import { warnUnknownFields } from '../../utils/parity-notice';

/** Resolved reflection settings (Python `ReflectionConfig`). */
export interface ReflectionConfig {
  /** Reflections that must run before a "yes" is accepted (Python `min_iterations`, default 1). */
  minIterations: number;
  /** Upper bound on reflection rounds (Python `max_iterations`, default 3). */
  maxIterations: number;
  /** Model used for the critique, when different from the agent's (Python `llm`). */
  llm?: string;
  /** Custom critique instruction (Python `prompt`). */
  prompt?: string;
}

/** Python `REFLECTION_PRESETS`. */
export const REFLECTION_PRESETS: Readonly<Record<string, Pick<ReflectionConfig, 'minIterations' | 'maxIterations'>>> = Object.freeze({
  minimal: { minIterations: 1, maxIterations: 1 },
  standard: { minIterations: 1, maxIterations: 3 },
  thorough: { minIterations: 2, maxIterations: 5 },
});

/**
 * Turn the constructor option into a config. `true` uses Python's defaults,
 * a string names a preset, an object supplies fields (snake_case accepted).
 * Unknown presets throw, as Python's resolver does.
 */
export function resolveReflection(
  input: boolean | string | Record<string, unknown> | undefined | null
): ReflectionConfig | undefined {
  if (input === undefined || input === null || input === false) return undefined;
  if (input === true) return { minIterations: 1, maxIterations: 3 };
  if (typeof input === 'string') {
    const preset = REFLECTION_PRESETS[input.trim().toLowerCase()];
    if (!preset) {
      throw new Error(
        `Invalid reflection preset "${input}". Valid presets: ${Object.keys(REFLECTION_PRESETS).join(', ')}`
      );
    }
    return { ...preset };
  }
  warnUnknownFields('reflection', input, ['minIterations', 'maxIterations', 'llm', 'prompt']);
  const min = numberField(input, 'minIterations', 'min_iterations') ?? 1;
  const max = numberField(input, 'maxIterations', 'max_iterations') ?? 3;
  const llm = stringField(input, 'llm');
  const prompt = stringField(input, 'prompt');
  return { minIterations: Math.max(1, min), maxIterations: Math.max(1, max), llm, prompt };
}

function numberField(obj: Record<string, unknown>, ...keys: string[]): number | undefined {
  for (const k of keys) {
    const v = obj[k];
    if (typeof v === 'number' && Number.isFinite(v)) return v;
  }
  return undefined;
}

function stringField(obj: Record<string, unknown>, ...keys: string[]): string | undefined {
  for (const k of keys) {
    const v = obj[k];
    if (typeof v === 'string' && v.length > 0) return v;
  }
  return undefined;
}
