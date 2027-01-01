/**
 * System One / Jev typed decision models (Ollama POST /v1/systemone, TypeSafe API).
 * @see https://ollama.com/blog/ollama-now-supports-jev-style-decision-models
 */

import { timerDelay } from '../utils/timers';

export const KNOWN_DECISION_MODELS = new Set(['nimble', 'tev1', 'tev1:0.8b']);

export type QuestionSpec =
  | { type: 'choice'; instructions: string; criteria: Record<string, string> }
  | { type: 'noul'; instructions: string }
  | { type: 'score'; instructions: string; criteria: string[] };

export interface SystemOneAnswer {
  type: string;
  choice?: string;
  noul?: number;
  score?: number;
  confidence?: number;
  probabilities?: Record<string, number>;
  legend?: Record<string, string>;
}

export interface SystemOneResult {
  model: string;
  answers: Record<string, SystemOneAnswer>;
  usage?: { input_tokens?: number; output_tokens?: number };
  raw: Record<string, unknown>;
}

export interface SystemOneOptions {
  model?: string;
  apiBase?: string;
  apiKey?: string;
  timeoutMs?: number;
  fetchImpl?: typeof fetch;
}

export function isDecisionModel(model: string): boolean {
  const name = model.split('/').pop()?.trim() ?? '';
  return KNOWN_DECISION_MODELS.has(name) || name.startsWith('tev1');
}

export function choiceQuestion(
  instructions: string,
  criteria: Record<string, string>,
): QuestionSpec {
  return { type: 'choice', instructions, criteria };
}

export function noulQuestion(instructions: string): QuestionSpec {
  return { type: 'noul', instructions };
}

export function scoreQuestion(instructions: string, criteria: string[]): QuestionSpec {
  return { type: 'score', instructions, criteria: [...criteria] };
}

const env = () => (typeof process !== 'undefined' ? process.env : undefined);

export function resolveSystemOneBaseUrl(apiBase?: string): string {
  if (apiBase) return apiBase.replace(/\/+$/, '');
  const e = env();
  const fromEnv = e?.TYPESAFE_BASE_URL || e?.OLLAMA_HOST || 'http://127.0.0.1:11434';
  // OLLAMA_HOST is often a bare host:port (e.g. 127.0.0.1:11434) without a
  // scheme; fetch() rejects such URLs. Mirror the Python client by prepending
  // http:// when no scheme is present.
  return (/^https?:\/\//i.test(fromEnv) ? fromEnv : `http://${fromEnv}`).replace(/\/+$/, '');
}

function defaultApiKey(apiKey?: string): string | undefined {
  if (apiKey !== undefined) return apiKey;
  const e = env();
  return e?.TYPESAFE_API_KEY || e?.OLLAMA_API_KEY || 'ollama';
}

export async function systemOne(
  state: Record<string, unknown>,
  questions: Record<string, QuestionSpec>,
  options: SystemOneOptions = {},
): Promise<SystemOneResult> {
  const fetchFn = options.fetchImpl ?? fetch;
  const e = env();
  const model = options.model || e?.TYPESAFE_DEFAULT_MODEL || e?.OLLAMA_DECISION_MODEL || 'nimble';
  const headers: Record<string, string> = { 'Content-Type': 'application/json', Accept: 'application/json' };
  const key = defaultApiKey(options.apiKey);
  if (key) headers.Authorization = `Bearer ${key}`;

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timerDelay(options.timeoutMs ?? 120_000));

  try {
    const res = await fetchFn(`${resolveSystemOneBaseUrl(options.apiBase)}/v1/systemone`, {
      method: 'POST',
      headers,
      body: JSON.stringify({ model, state, questions }),
      signal: controller.signal,
    });
    const text = await res.text();
    if (!res.ok) throw new Error(`system_one HTTP ${res.status}: ${text.slice(0, 2000)}`);
    const data = JSON.parse(text) as { model?: string; answers?: Record<string, SystemOneAnswer>; usage?: SystemOneResult['usage'] };
    return { model: data.model ?? model, answers: data.answers ?? {}, usage: data.usage, raw: data as Record<string, unknown> };
  } finally {
    clearTimeout(timer);
  }
}

export const asystemOne = systemOne;
export const asystem_one = systemOne;

const field = <K extends 'choice' | 'noul' | 'score'>(r: SystemOneResult, n: string, k: K): SystemOneAnswer[K] =>
  r.answers[n]?.type === k ? r.answers[n][k] : undefined;
export const getChoice = (result: SystemOneResult, name: string): string | undefined => field(result, name, 'choice');
export const getNoul = (result: SystemOneResult, name: string): number | undefined => field(result, name, 'noul');
export const getScore = (result: SystemOneResult, name: string): number | undefined => field(result, name, 'score');
