/**
 * The `Task` that `import { Task } from 'praisonai'` gives you.
 *
 * One name, two shapes, told apart by `execute`:
 *
 * - `new Task({ description, agent, ... })` is a task for an `AgentTeam`
 *   (Python's `Task`), and may be a step of an `AgentFlow` too. It is a real `agent/types` Task, so `task.status` and
 *   `task.result` are filled in by the run.
 * - `new Task({ name, execute, ... })` is a step for an `AgentFlow`, exactly as
 *   before.
 */
import { Task as TeamTask, type TaskConfig as TeamTaskConfig, type TypedTaskConfig } from './types';
import { Task as FlowTask, type TaskConfig as FlowTaskConfig } from '../workflows';

export interface TaskConstructor {
  /** A step for an `AgentFlow`. */
  new <TInput = any, TOutput = any>(config: FlowTaskConfig<TInput, TOutput>): FlowTask<TInput, TOutput>;
  // `class MyStep extends Task`, `Task<In>` and `Task<In, Out>` compile only when a
  // single signature takes that many type arguments. The unused ones keep these
  // two out of the way.
  /** A task for an `AgentTeam`. With a schema as `output`, `task.value` is the checked answer. */
  new <TValue, _B, _C>(config: TypedTaskConfig<TValue>): TeamTask<TValue>;
  new <_A, _B, _C>(config: TeamTaskConfig): TeamTask;
  readonly prototype: FlowTask;
}

function construct(this: unknown, config: FlowTaskConfig | TeamTaskConfig): FlowTask | TeamTask {
  if (!new.target) throw new TypeError("Class constructor Task cannot be invoked without 'new'");
  if (typeof (config as FlowTaskConfig | undefined)?.execute !== 'function') {
    return new TeamTask(config as TeamTaskConfig);
  }
  // A subclass keeps its own prototype.
  return Reflect.construct(FlowTask, [config], new.target === (construct as unknown) ? FlowTask : new.target);
}

construct.prototype = FlowTask.prototype;
Object.defineProperty(construct, 'name', { value: 'Task' });
Object.defineProperty(construct, Symbol.hasInstance, {
  value(this: unknown, value: unknown): boolean {
    if (this !== construct) return Function.prototype[Symbol.hasInstance].call(this as Function, value);
    return value instanceof FlowTask || value instanceof TeamTask;
  },
});

export const Task = construct as unknown as TaskConstructor;
/** As a type, `Task` is the AgentFlow step it has always been; use {@link TeamTask} for a team's task. */
export type Task<TInput = any, TOutput = any> = FlowTask<TInput, TOutput>;
export type { TeamTask };
