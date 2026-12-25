/**
 * Run an agent, score its answer, hand the criticism back, and repeat until the
 * score is reached.
 *
 * Python parity: praisonaiagents/eval/loop.py (`EvaluationLoop`) and
 * eval/results.py (`EvaluationLoopResult`). Loaded by `agent.runUntil()` only.
 */
import { turnLimit, type RunHost } from '../agent/autonomous-run';
import { throwIfCancelled, untilAborted } from '../agent/cancelled';
import { linkAbortSignal } from '../utils/abort-link';
import { Logger } from '../utils/logger';
import { Judge, type JudgeRunOptions } from './judge';

export interface IterationResult {
  /** From 1. */
  iteration: number;
  output: string;
  /** 1 to 10 from the judge, or what `metric` returned. */
  score: number;
  reasoning: string;
  /** What the judge would improve. */
  findings: string[];
  timestamp: string;
}

/** Something that scores an answer: a `Judge`, or anything with the same `run()`. */
export interface LoopJudge {
  run(options: JudgeRunOptions): Promise<{ score: number; reasoning?: string; suggestions?: string[] }>;
}

export interface RunUntilOptions {
  /** What a good answer looks like. */
  criteria?: string;
  /** Score that ends the run (default 8, of 10). */
  threshold?: number;
  /** Most answers that are made (default 5). */
  maxIterations?: number;
  /** `optimize` stops at the threshold; `review` always makes all iterations (default `optimize`). */
  mode?: 'optimize' | 'review';
  /** Called after each iteration. */
  onIteration?: (result: IterationResult) => void | Promise<void>;
  /** Log every iteration. */
  verbose?: boolean;
  /** Model of the judge. Default: the model of the agent. */
  judgeModel?: string;
  /** Scores the answers instead of the built-in judge. */
  judge?: LoopJudge;
  /** Scores the answers with a function instead of a model. */
  metric?: (output: string) => number | Promise<number>;
  /** Cancels the run; the promise rejects. */
  signal?: AbortSignal;
}

/** Every answer of a run with its score (Python `EvaluationLoopResult`). */
export class EvaluationLoopResult {
  constructor(
    readonly iterations: readonly IterationResult[],
    readonly threshold: number,
    readonly mode: 'optimize' | 'review',
    readonly totalDurationSeconds: number,
  ) {}

  /** The answer with the highest score, which need not be the last one. */
  get bestIteration(): IterationResult | undefined {
    return this.iterations.reduce<IterationResult | undefined>((best, it) => (best && best.score >= it.score ? best : it), undefined);
  }
  get success(): boolean { return this.iterations.length > 0 && this.bestScore >= this.threshold; }
  get bestScore(): number { return this.bestIteration?.score ?? 0; }
  get bestOutput(): string { return this.bestIteration?.output ?? ''; }
  get finalScore(): number { return this.iterations[this.iterations.length - 1]?.score ?? 0; }
  get finalOutput(): string { return this.iterations[this.iterations.length - 1]?.output ?? ''; }
  get scoreHistory(): number[] { return this.iterations.map((it) => it.score); }
  get accumulatedFindings(): string[] { return this.iterations.flatMap((it) => it.findings); }
  get numIterations(): number { return this.iterations.length; }

  toJSON(): Record<string, unknown> {
    const { success, finalScore, bestScore, bestOutput, scoreHistory, finalOutput, accumulatedFindings, numIterations, totalDurationSeconds, threshold, mode, iterations } = this;
    return { success, finalScore, bestScore, bestOutput, scoreHistory, finalOutput, accumulatedFindings, numIterations, totalDurationSeconds, threshold, mode, iterations };
  }
}

/** The judge of the eval module, asking through the agent: same key, same server, counted in its costs. */
class AgentJudge extends Judge {
  private failure: unknown;

  constructor(private readonly host: RunHost, criteria: string | undefined, private readonly askModel: string | undefined, private readonly signal: AbortSignal) {
    super({ criteria: criteria || undefined, model: askModel });
  }

  protected async getProvider(): Promise<any> {
    return {
      generateText: async ({ messages, temperature }: { messages: Array<{ content: string }>; temperature?: number }) => {
        try {
          return { text: await this.host.ask(messages[0].content, { model: this.askModel, temperature, signal: this.signal }) };
        } catch (error) {
          this.failure = error;
          throw error;
        }
      },
    };
  }

  /** `Judge` turns a failed request into score 0. Here it would only repeat the run for nothing. */
  async run(options: JudgeRunOptions) {
    const result = await super.run(options);
    if (this.failure) throw this.failure;
    return result;
  }
}

export async function runEvaluationLoop(host: RunHost, prompt: string, options: RunUntilOptions = {}): Promise<EvaluationLoopResult> {
  const { criteria, threshold = 8, mode = 'optimize', metric, onIteration } = options;
  const maxIterations = turnLimit(options.maxIterations ?? 5, 'maxIterations');
  if (mode !== 'optimize' && mode !== 'review') throw new Error(`mode must be 'optimize' or 'review', got '${String(mode)}'`);
  if (!Number.isFinite(threshold)) throw new RangeError(`Invalid threshold: ${threshold}. It must be a number.`);

  const began = Date.now();
  const link = linkAbortSignal(options.signal ?? host.signal);
  const { signal } = link;
  const iterations: IterationResult[] = [];
  let feedback = '';
  try {
    const judge = metric ? undefined : options.judge ?? new AgentJudge(host, criteria, options.judgeModel, signal);
    for (let iteration = 1; iteration <= maxIterations; iteration++) {
      throwIfCancelled(signal);
      const asked = feedback ? `${prompt}\n\nPrevious feedback to address:\n${feedback}` : prompt;
      const output = await untilAborted(host.turn(asked, { planned: iteration > 1, toolRounds: [] }, signal), signal);
      const scored = metric
        ? { score: await untilAborted(Promise.resolve(metric(output)), signal), reasoning: 'numeric metric' }
        : await untilAborted(judge!.run({ output, criteria, input: prompt }), signal);
      throwIfCancelled(signal);

      // A score that is no number never reaches the threshold (Python `_sanitize_score`).
      const score = Number.isFinite(Number(scored.score)) ? Number(scored.score) : 0;
      const findings = 'suggestions' in scored ? scored.suggestions ?? [] : [];
      const reasoning = scored.reasoning ?? '';
      const result: IterationResult = { iteration, output, score, reasoning, findings, timestamp: new Date().toISOString() };
      iterations.push(result);
      if (options.verbose) await Logger.info(`Agent ${host.name}: iteration ${iteration}/${maxIterations}, score ${score} (wanted: ${threshold})`);
      try {
        await onIteration?.(result);
      } catch (error) {
        await Logger.warn(`onIteration failed: ${error instanceof Error ? error.message : String(error)}`);
      }
      if (mode === 'optimize' && score >= threshold) break;
      // "numeric metric" says nothing to the model; the score does.
      feedback = metric ? `The answer scored ${score}; at least ${threshold} is needed.` : reasoning;
      if (findings.length) feedback += `\nSuggestions:\n${findings.map((finding) => `- ${finding}`).join('\n')}`;
    }
    return new EvaluationLoopResult(iterations, threshold, mode, (Date.now() - began) / 1000);
  } finally {
    link.unlink();
  }
}
