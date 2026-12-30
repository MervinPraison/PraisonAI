/**
 * The `pause()` steps of a run: what was answered, what is asked, and the one answer that a run
 * may bring. Loaded by the first run of a flow that has a cache and may pause.
 */

import { throwIfCancelled } from '../agent/cancelled';
import { checkValue } from '../schema/check-answer';
import type { StepResult, WorkflowContext } from './index';
import type { FlowPause, Pause } from './patterns';
import { digest, plain, stable, type CachedRun, type StepCacheEntry, type StepCacheProtocol } from './step-cache';
import { fillTask, textOf } from './step-prompt';

/** What `flow.answer()` brings. */
export interface PauseAnswer {
  data?: unknown;
  /** `paused.id` of the pause it is for. Default: the one at which the flow waits. */
  pauseId?: string;
}

const toError = (error: unknown): Error => (error instanceof Error ? error : new Error(String(error)));

/** The output of `step` for `data`: what its schema makes of it. Throws when it does not fit. */
async function outputOf(step: Pause, data: unknown): Promise<unknown> {
  if (step.output === undefined) return data;
  const checked = await checkValue(step.output, data, '', false);
  if ('problem' in checked) throw new TypeError(`The answer does not fit the pause "${step.name}": ${checked.problem}`);
  return checked.value;
}

/** Of a run of the outermost flow. The flows it includes use the same. */
export class Pauses {
  /** The pause that the answer is for. */
  private asked?: FlowPause;
  private taken = false;
  /** Why the answer was not taken. */
  private refused?: Error;

  /** @param place - the key under which the cache has the pause at which the flow waits, or why there is none. */
  private constructor(
    private readonly flow: string, private readonly store: StepCacheProtocol, private readonly place: string | Error, private readonly answer?: PauseAnswer,
  ) {}

  /** Throws, before any step runs, when nothing waits for `answer`. */
  static async open(flow: string, store: StepCacheProtocol, { input, metadata }: WorkflowContext, answer?: PauseAnswer): Promise<Pauses> {
    // Now, as steps may change what the variables hold. What cannot be read matters only when the flow comes to a pause.
    const place = await (async () => digest(stable(['praisonai pause 1', flow, input, metadata])))().catch(toError);
    const pauses = new Pauses(flow, store, place, answer);
    if (answer) pauses.asked = await pauses.waitsFor(answer);
    return pauses;
  }

  /**
   * Give the steps copies of the lists and objects in the variables. A step may change one in place, and the next
   * run in this program has to start with the same, or the flow would wait for its answer in vain.
   */
  keepVariables({ metadata }: WorkflowContext): void {
    for (const [name, value] of Object.entries(metadata)) {
      try {
        metadata[name] = plain(value, name);
      } catch {
        // No plain data, such as a client: used as it is.
      }
    }
  }

  private async waitsFor({ pauseId }: PauseAnswer): Promise<FlowPause> {
    const waiting = await this.waiting();
    if (!waiting) {
      throw new Error(`Flow ${this.flow} does not wait for an answer with this input, these variables and this cache: give answer() the same as run() had.`);
    }
    if (await this.store.get(pauseId ?? waiting.id)) {
      throw this.late(pauseId === undefined || pauseId === waiting.id ? waiting.step : pauseId);
    }
    if (pauseId !== undefined && pauseId !== waiting.id) {
      throw new Error(`The answer is for another pause: flow ${this.flow} waits at "${waiting.step}".`);
    }
    return waiting;
  }

  private late(pause: string): Error {
    return new Error(`The pause "${pause}" was answered already. If the flow stopped after it, call run() to go on.`);
  }

  private get key(): string {
    if (typeof this.place === 'string') return this.place;
    throw this.place;
  }

  private async waiting(): Promise<FlowPause | undefined> {
    const pause = (await this.store.get(this.key))?.output as FlowPause | undefined;
    return typeof pause?.id === 'string' ? pause : undefined;
  }

  /** The run comes to `step`: its result when it was answered, else the pause at which the flow waits. */
  async reach(step: Pause, input: unknown, context: WorkflowContext, run: CachedRun): Promise<StepResult | FlowPause> {
    const startedAt = Date.now();
    const result = (more: Partial<StepResult>): StepResult => {
      const completedAt = Date.now();
      return { stepId: step.name, stepName: step.name, status: 'completed', duration: completedAt - startedAt, startedAt, completedAt, ...more };
    };
    try {
      const id = await run.pauseKey(step, input, context);
      if (this.answer && id === this.asked?.id) {
        try {
          return result({ output: await this.take(step, id, this.answer.data, context) });
        } catch (error) {
          throwIfCancelled(context.signal);
          this.refused = toError(error);
          return this.asked;
        }
      }
      const entry = await this.store.get(id);
      // Copied, so that what a step does to it does not change the cache.
      if (entry) return result({ output: await outputOf(step, (plain(entry, '') as StepCacheEntry).output), cached: true });
      const { name, message } = step;
      const text = typeof message === 'function' ? await message(input, context) : message === undefined ? input : fillTask(message, input, context);
      return { step: name, message: textOf(text), id };
    } catch (error) {
      throwIfCancelled(context.signal);
      return result({ status: 'failed', error: toError(error) });
    }
  }

  /** Keep `data` as the answer to `step`. Throws when another one came first: the run that brought it does the steps after the pause. */
  private async take(step: Pause, id: string, data: unknown, context: WorkflowContext): Promise<unknown> {
    const copy = () => (data === undefined ? undefined : plain(data, 'the answer'));
    const output = await outputOf(step, copy());
    const entry: StepCacheEntry = { ...(data !== undefined && { output: copy() }), variables: {} };
    throwIfCancelled(context.signal);
    const { store } = this;
    const added = store.add ? await store.add(id, entry) : !(await store.get(id)) && (await store.set(id, entry), true);
    if (!added) throw this.late(step.name);
    this.taken = true;
    return output;
  }

  /** The run has ended: keep where it waits. Throws when the answer was not taken, and keeps nothing: nobody has seen a new question then. */
  async end(paused: FlowPause | undefined, failure: unknown): Promise<void> {
    if (this.answer && !this.taken) {
      throw this.refused ?? Object.assign(new Error(
        `The answer was not used: flow ${this.flow} no longer comes to the pause "${this.asked?.step}" as it was asked, `
        + 'because something before it changed or failed, or is not in the cache. Call run() to see where the flow is now.',
      ), { cause: failure });
    }
    if (!paused || (await this.waiting())?.id === paused.id) return;
    // Unless it was answered while this run was at work: another run may be further.
    if (!(await this.store.get(paused.id))) await this.store.set(this.key, { output: { ...paused }, variables: {} });
  }
}
