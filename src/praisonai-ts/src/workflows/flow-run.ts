/**
 * Watching a flow while it runs: `flow.streamEvents()`, the `hooks` option and
 * `flow.getHistory()`. Loaded by a run that uses one of them.
 */

import { WorkflowHooksExecutor, type StepContext, type WorkflowHooksConfig, type WorkflowRef } from '../hooks/workflow-hooks';
import type { AgentEvent } from '../agent/simple';
import type { StepResult, StepStatus, WorkflowContext } from './index';
import type { FlowPause } from './patterns';
import { textOf } from './step-prompt';

/** The step an event belongs to. */
export interface FlowEventSource {
  /** Name of the step. */
  step: string;
  /** Number of the step in this run, from 0, in the order they start. Unlike the name, always unique. */
  stepId: number;
  /** Name of the agent that works on it, when it is an agent step. */
  agent?: string;
}

/** How a run of a flow ended. */
export interface FlowResult {
  /** `failed` when a step stopped the flow, `cancelled` when it was stopped from outside, `paused` when it waits at a `pause()`. */
  status: 'completed' | 'failed' | 'cancelled' | 'paused';
  /** The output of the last step; `undefined` unless `status` is `completed`. */
  output: any;
  /** Every step that ended, as `flow.run()` returns them. */
  results: StepResult[];
  /** Why it did not complete. */
  error?: string;
  /** Where it waits for {@link AgentFlow.answer}. */
  paused?: FlowPause;
}

/**
 * What {@link AgentFlow.streamEvents} reports. What an agent says and does carries
 * the step it belongs to, so steps that run at the same time can be told apart.
 * New types may be added: ignore the ones you do not know.
 *
 * The last event is always `finish`, `paused` or `error`, and carries the {@link FlowResult}.
 */
export type FlowEvent =
  /** The step starts. */
  | ({ type: 'step_start' } & FlowEventSource)
  /** What the agent says or does while it works on the step. */
  | (Exclude<AgentEvent, { type: 'partial' | 'finish' | 'error' }> & FlowEventSource)
  /** The step runs again: drop the text it wrote so far. */
  | ({ type: 'step_retry'; attempt: number; reason: string } & FlowEventSource)
  /** The step has ended. `text` is its output as text, and `value` the checked answer of a `Task` with a schema. `cached`: it came from the `cache`. */
  | ({ type: 'step_finish'; status: StepStatus; text: string; output?: any; value?: any; error?: string; cached?: true } & FlowEventSource)
  /** The run has ended. `text` is the last output as text. */
  | { type: 'finish'; text: string; result: FlowResult }
  /** The run has ended at a `pause()`, and waits for {@link AgentFlow.answer}. */
  | ({ type: 'paused'; result: FlowResult } & FlowPause)
  /** A step failed and stopped the flow, or the run was cancelled. */
  | { type: 'error'; error: Error; result: FlowResult };

/** One step in {@link AgentFlow.getHistory}. */
export interface FlowHistoryEntry {
  step: string;
  /** When the step ended (ISO 8601). */
  timestamp: string;
  success: boolean;
  /** The first 500 characters of the output. */
  output: string;
  /** Why it failed. */
  error?: string;
}

/** A step as its observers see it. */
export interface WatchedStep {
  source: FlowEventSource;
  /** Position among the flow's own steps, and how many there are. A step inside a pattern has the position of the pattern. */
  index: number;
  total: number;
  input: any;
  context: WorkflowContext;
}

export interface FlowObserver {
  start?(step: WatchedStep): Promise<void> | void;
  retry?(step: WatchedStep, attempt: number, reason: string): void;
  finish(step: WatchedStep, result: StepResult): Promise<void> | void;
}

/** What the steps of a run report to. Shared by its patterns and the flows it includes. */
export interface FlowWatch {
  observers: readonly FlowObserver[];
  emit?: (event: FlowEvent) => void;
  /** Steps started so far. */
  steps: { count: number };
}

export function streamObserver(emit: (event: FlowEvent) => void): FlowObserver {
  return {
    start: ({ source }) => emit({ type: 'step_start', ...source }),
    retry: ({ source }, attempt, reason) => emit({ type: 'step_retry', attempt, reason, ...source }),
    finish: ({ source }, { status, output, value, error, cached }) => emit({
      type: 'step_finish', status, text: textOf(output),
      ...(output !== undefined && { output }), ...(value !== undefined && { value }), ...(error && { error: error.message }),
      ...(cached && { cached }), ...source,
    }),
  };
}

export function historyObserver(history: FlowHistoryEntry[]): FlowObserver {
  return {
    finish: ({ source }, { output, error }) => {
      history.push({
        step: source.step,
        timestamp: new Date().toISOString(),
        success: !error,
        output: textOf(output).slice(0, 500),
        ...(error && { error: error.message }),
      });
    },
  };
}

/** Python: `_notify_step_start` and friends. A hook that throws is logged and does not stop the flow. */
export class FlowHooks implements FlowObserver {
  private readonly hooks: WorkflowHooksExecutor;

  constructor(hooks: WorkflowHooksConfig, private readonly flow: WorkflowRef) {
    this.hooks = new WorkflowHooksExecutor(hooks);
  }

  started = (input: any) => this.hooks.onWorkflowStart(this.flow, input);
  completed = (result: any) => this.hooks.onWorkflowComplete(this.flow, result);
  failed = (error: Error) => this.hooks.onWorkflowError(this.flow, error);

  start = (step: WatchedStep) => this.hooks.onStepStart(step.source.step, this.stepContext(step));

  finish = (step: WatchedStep, { output, error }: StepResult) => (error
    ? this.hooks.onStepError(step.source.step, error, this.stepContext(step))
    : this.hooks.onStepComplete(step.source.step, output, this.stepContext(step)));

  private stepContext({ source, index, total, input, context }: WatchedStep): StepContext {
    const previousResults: Record<string, any> = {};
    for (const [name, result] of context.stepResults) if (name !== source.step) previousResults[name] = result.output;
    return { stepName: source.step, stepIndex: index, totalSteps: total, input, previousResults };
  }
}
