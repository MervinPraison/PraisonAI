/**
 * Keeping a run of an `AgentFlow` in a database after each of its steps, and going on
 * with it in a later program. Loaded by a run with a `db`.
 *
 * A run is one `DbRun`, with its state in `metadata.flow`.
 */

import { throwIfCancelled } from '../agent/cancelled';
import { answerOf, answersTo, buildTaskOutput } from '../agent/engine/task-output';
import type { Task as TeamTask } from '../agent/types';
import type { DbAdapter } from '../db/types';
import { redactText } from '../observability/redact';
import { Logger } from '../utils/logger';
import { plainCopy } from '../utils/plain-copy';
import type { AgentFlowRunOptions, StepResult, WorkflowContext } from './index';
import { Loop } from './loop';
import { agentOfStep, namesakeOf, noteNamesake, teamTasksIn } from './loop-scope';
import { If, Include, Parallel, Route, type FlowStep } from './patterns';
import { Repeat } from './repeat';

/** Where a run is between two steps. */
export interface FlowPosition {
  /** Index of the next step. */
  next: number;
  currentInput: any;
  lastOutput: any;
}

/** A step result as JSON. */
interface SavedResult extends Omit<StepResult, 'error'> {
  error?: { name: string; message: string };
  /** The agent whose last answer this is: see `namesakeOf`. */
  namesake?: string;
  /** Index among the flow's `Task({ description, agent })`s of the one that gave this answer, or -1. */
  task: number;
}

interface SavedFlow extends FlowPosition {
  version: 1;
  steps: string[];
  input?: any;
  variables: Record<string, any>;
  results: SavedResult[];
  stepResults: SavedResult[];
  /**
   * Where else the object in `currentInput` is found. JSON makes a copy of each, but a prompt
   * leaves out an input that *is* the variable or the output the task names already.
   */
  same: { input: boolean; variables: string[]; stepResults: string[] };
}

/** The names of the steps, the same in every process: the name of an agent that has none is a random one. */
function stepNames(steps: readonly FlowStep[]): string[] {
  const patterns = { If, Include, Loop, Parallel, Repeat, Route };
  return steps.map((step, i) => {
    const pattern = Object.entries(patterns).find(([, kind]) => step instanceof kind)?.[0];
    const name = pattern ?? (step as { name?: string }).name ?? '';
    const generated = (agentOfStep(step) as { _generatedName?: string } | undefined)?._generatedName;
    return (generated && name.startsWith(generated) ? `Agent${name.slice(generated.length)}` : name) || `step_${i + 1}`;
  });
}

function saveResult(result: StepResult, tasks: readonly TeamTask[]): SavedResult {
  const { error, ...rest } = result;
  const { name = 'Error', message = String(error) } = (error ?? {}) as Partial<Error>;
  return {
    ...rest,
    ...(error && { error: { name, message: redactText(String(message)) } }),
    namesake: namesakeOf(result),
    task: tasks.findIndex((task) => answersTo(task, [result]).length > 0),
  };
}

function loadResult({ error, namesake, task: _task, ...rest }: SavedResult): StepResult {
  const result: StepResult = { ...rest, ...(error && { error: Object.assign(new Error(error.message), { name: error.name }) }) };
  if (namesake !== undefined) noteNamesake(result, namesake);
  return result;
}

/** Give `task` its answer back: a later task that names it in `context`, and `task.valueIn(run)`, read it there. */
function restoreTask(task: TeamTask, result: StepResult): void {
  answerOf(task, result);
  if (result.status === 'completed') {
    const warnings = task.nonFatalErrors.length;
    const output = buildTaskOutput(task, String(result.output ?? ''), task.agent?.name);
    // The run that got the answer has reported them.
    task.nonFatalErrors.length = warnings;
    task.result = 'value' in result ? { ...output, value: result.value } : output;
    task.status = 'completed';
  } else if (result.error) {
    task.status = 'failed';
  }
}

export class FlowCheckpoint {
  /** Where the run begins, or goes on. */
  start: FlowPosition;
  private readonly names: string[];
  private readonly tasks: TeamTask[];
  /** The last write, so that they do not overtake each other. */
  private writing: Promise<unknown> = Promise.resolve();

  private constructor(
    private readonly db: DbAdapter,
    private readonly id: string,
    steps: readonly FlowStep[],
    private readonly context: WorkflowContext,
    private readonly results: StepResult[],
  ) {
    this.start = { next: 0, currentInput: context.input, lastOutput: undefined };
    this.names = stepNames(steps);
    this.tasks = [...teamTasksIn(steps)];
  }

  /**
   * Begin a saved run, or take up the one that `options.resume` names: its input, variables and
   * results are then in `context` and `record`. `record` has the checkpoint before anything is written.
   */
  static async open(
    flow: string, steps: readonly FlowStep[], context: WorkflowContext,
    record: { results: StepResult[]; checkpoint?: FlowCheckpoint }, options: AgentFlowRunOptions,
  ): Promise<void> {
    const { db, runId, resume } = options;
    const id = resume ?? runId;
    if (!db) throw new Error('`runId` and `resume` need a `db`, where the run is saved.');
    if (!id) throw new Error('A run with a `db` needs a `runId` to be saved under, or `resume` with the id of a saved run.');
    if (resume !== undefined && runId !== undefined && runId !== resume) {
      throw new Error(`\`resume\` goes on with run '${resume}' under its own id: leave out \`runId\`.`);
    }
    if (![db.getRun, db.createRun, db.updateRun].every((method) => typeof method === 'function')) {
      throw new Error('This `db` only keeps messages, not runs. Use one such as db("sqlite:./data.db").');
    }

    const found = await db.getRun(id);
    throwIfCancelled(context.signal);
    const checkpoint = new FlowCheckpoint(db, id, steps, context, record.results);
    const { names } = checkpoint;
    if (resume === undefined) {
      if (found) throw new Error(`There is a run '${id}' already. Go on with it by flow.resume('${id}', { db }), or choose another \`runId\`.`);
      record.checkpoint = checkpoint;
      return checkpoint.write(`before step '${names[0] ?? 'end'}'`, () => db.createRun({
        id, sessionId: `workflow:${flow}`, status: 'running', startedAt: Date.now(), metadata: checkpoint.metadata(checkpoint.start),
      }));
    }

    if (!found) throw new Error(`There is no run '${id}' to resume.`);
    if (found.metadata?.flow?.version !== 1) throw new Error(`Run '${id}' cannot be resumed: it is not a workflow run, or another version saved it.`);
    if (found.status === 'completed') throw new Error(`Run '${id}' is completed: there is nothing to resume.`);
    // A copy, as an adapter may hand out the object it keeps.
    const saved: SavedFlow = plainCopy(found.metadata.flow);
    if (JSON.stringify(saved.steps) !== JSON.stringify(names)) {
      throw new Error(`Run '${id}' cannot be resumed: it was saved with the steps ${saved.steps.join(', ')}, and the workflow has ${names.join(', ')}.`);
    }
    checkpoint.restore(saved, options);
    record.checkpoint = checkpoint;
    // An empty `error`, because an adapter leaves out `undefined` and would keep the old one.
    return checkpoint.write(`before step '${names[saved.next] ?? 'end'}'`, () =>
      db.updateRun(id, { status: 'running', error: '', metadata: checkpoint.metadata(checkpoint.start) }));
  }

  private restore(saved: SavedFlow, options: AgentFlowRunOptions): void {
    const { context, tasks } = this;
    const { next, currentInput, lastOutput, input, variables, same } = saved;
    this.start = { next, currentInput, lastOutput };
    context.input = same.input ? currentInput : input;
    for (const name of same.variables) variables[name] = currentInput;
    // The variables of the flow are in there already.
    Object.assign(context.metadata, variables, options.metadata, options.variables);
    for (const kept of saved.results) {
      const result = loadResult(kept);
      const task = tasks[kept.task];
      // Only the flow's own steps are compared, so another task may stand here inside a pattern.
      if (task && (!task.name || task.name === result.stepName)) restoreTask(task, result);
      this.results.push(result);
    }
    for (const kept of saved.stepResults) {
      const result = loadResult(kept);
      if (same.stepResults.includes(result.stepName)) result.output = currentInput;
      context.stepResults.set(result.stepName, result);
    }
  }

  /** Save the run after the step at index `done`. */
  async save(position: FlowPosition, done: number): Promise<void> {
    // What a cancelled run still finishes must not write over a run that was resumed meanwhile.
    throwIfCancelled(this.context.signal);
    await this.write(`after step '${this.names[done]}'`, () => this.db.updateRun(this.id, { metadata: this.metadata(position) }));
  }

  /** The run has ended, and every step is saved. */
  async complete(): Promise<void> {
    throwIfCancelled(this.context.signal);
    await this.write('as completed', () => this.db.updateRun(this.id, { status: 'completed', completedAt: Date.now() }));
  }

  /** The run has ended with `error`, and can be resumed. Never rejects: `error` is what the caller has to hear. */
  async fail(error: unknown): Promise<void> {
    try {
      await this.writing.catch(() => undefined);
      await this.db.updateRun(this.id, { status: 'failed', error: redactText(String((error as Error)?.message ?? error)) });
    } catch (reason) {
      await Logger.warnAlways(`Workflow run '${this.id}' could not be marked as failed:`, reason);
    }
  }

  private async write(when: string, change: () => Promise<void>): Promise<void> {
    try {
      await (this.writing = this.writing.then(change));
    } catch (error) {
      throw Object.assign(new Error(`Workflow run '${this.id}' could not be saved ${when}: ${(error as Error)?.message ?? error}`), { cause: error });
    }
  }

  /** The metadata of the run at `position`. Throws when something in it cannot be written as JSON. */
  private metadata(position: FlowPosition): { flow: SavedFlow } {
    const { currentInput } = position;
    const { input, metadata } = this.context;
    const kept = [...this.context.stepResults.values()];
    const isSame = (value: unknown) => typeof value === 'object' && value !== null && value === currentInput;
    return plainCopy<{ flow: SavedFlow }>({
      flow: {
        version: 1,
        steps: this.names,
        ...position,
        input,
        variables: metadata,
        results: this.results.map((result) => saveResult(result, this.tasks)),
        stepResults: kept.map((result) => saveResult(result, this.tasks)),
        same: {
          input: isSame(input),
          variables: Object.keys(metadata).filter((name) => isSame(metadata[name])),
          stepResults: kept.filter(({ output }) => isSame(output)).map(({ stepName }) => stepName),
        },
      },
    });
  }
}
