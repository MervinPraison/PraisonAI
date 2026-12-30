/** The parts of a `useChat` message that show which task of a team, or step of a flow, is at work. */

/** How far a task is. */
type Progress = 'running' | 'retrying' | 'completed' | 'failed' | 'cancelled';

/**
 * `data` of a `data-task` part: one task of a team. A page reads it with
 * `useChat<UIMessage<never, { task: TaskDataPart }>>()`, where `UIMessage` is the type of `ai`.
 * A page that stops reading by itself keeps the last status it saw.
 */
export interface TaskDataPart {
  /** Name of the task: its `name`, else `task_<n>`. */
  task: string;
  /** Name of the agent that works on it. */
  agent?: string;
  status: Progress;
}

/** `data` of a `data-step` part: one step of a flow. Each round of a loop is a step of its own. */
export interface StepDataPart {
  /** Name of the step. */
  step: string;
  /** Name of the agent that works on it, when it is an agent step. */
  agent?: string;
  status: Progress | 'skipped';
}

type Part = { type: 'data-task'; id: string; data: TaskDataPart } | { type: 'data-step'; id: string; data: StepDataPart };

const STATUS: Record<string, (event: any) => StepDataPart['status']> = {
  start: () => 'running',
  retry: () => 'retrying',
  finish: ({ status }) => status,
};

/** Follows the events of one run. `useChat` replaces a part with the next one of its `type` and `id`. */
export class TaskParts {
  /** Tasks and steps that have not ended. */
  private readonly open = new Map<string, Part>();

  /** @param prefix - of the ids, in a message that may have the parts of an earlier run */
  constructor(private readonly prefix = '') {}

  /** The part for an event of a team or a flow, or none when it does not change how far a task is. */
  next(event: any): Part[] {
    const [, kind, change] = /^(task|step)_(start|retry|finish)$/.exec(event.type) ?? [];
    if (!kind) return [];
    const id = `${this.prefix}${kind}-${event[`${kind}Id`]}`;
    const part = { type: `data-${kind}`, id, data: { [kind]: event[kind], agent: event.agent, status: STATUS[change](event) } } as unknown as Part;
    if (change === 'finish') this.open.delete(id);
    else this.open.set(id, part);
    return [part];
  }

  /** The run is over: what never said how it ended was stopped with it. */
  end(): Part[] {
    const stopped = [...this.open.values()].map((part) => ({ ...part, data: { ...part.data, status: 'cancelled' } }) as Part);
    this.open.clear();
    return stopped;
  }
}

/** Who made a tool call. A page reads it as `part.callProviderMetadata.praisonai`. */
export function calledBy({ agent, task, step }: any): { providerMetadata?: object } {
  return task === undefined && step === undefined ? {} : { providerMetadata: { praisonai: { agent, task, step } } };
}
