import { startWithoutHistory, supportsRunScope, withRunScope } from '../agent/run-scope';
import { callAndForget } from '../utils/callback';
import { timerDelay } from '../utils/timers';
import { parseSchedule } from './parse';
import { nextRunTime, type ScheduleJob } from './store';

/** An `Agent`, a team, or anything else with `start(task)`. */
export interface SchedulableAgent {
  start(...args: any[]): unknown;
  /** USD spent so far, when the agent counts it. */
  readonly totalCost?: number;
}

export interface AgentSchedulerOptions {
  agent: SchedulableAgent;
  /** What the agent is asked to do each time. */
  task: string;
  /** Seconds one attempt may take. Default: no limit. */
  timeout?: number;
  /** Stop when the runs have cost this much, in USD. Default 1.00; `null` for no limit. */
  maxCost?: number | null;
  onSuccess?: (result: any) => void;
  /** Called when a run failed after all its attempts. */
  onFailure?: (error: Error) => void;
}

export interface AgentSchedulerStartOptions {
  /** `hourly`, `*\/30m`, `every day at 9am`, `cron:0 7 * * *`: see `parseSchedule`. */
  scheduleExpr: string;
  /** Attempts per run. Default 3, with 30 seconds and then more between them, at most 5 minutes. */
  maxRetries?: number;
  /** Run once now, then on schedule. Default false. */
  runImmediately?: boolean;
  /** IANA name for clock times. Default: PRAISONAI_SCHEDULE_TIMEZONE, else this computer's zone. */
  timezone?: string;
}

export interface AgentSchedulerStats {
  isRunning: boolean;
  totalExecutions: number;
  successfulExecutions: number;
  failedExecutions: number;
  /** Percent. */
  successRate: number;
  /** USD, for agents that count it. */
  totalCost: number;
  remainingBudget: number | null;
  lastExecutionAt?: Date;
  nextExecutionAt?: Date;
}

/**
 * Runs one agent on a schedule, in this program and as long as it runs.
 * For schedules that are kept between programs, use `ScheduleLoop`.
 *
 * @example
 * const scheduler = new AgentScheduler({ agent, task: 'Check the news', maxCost: 1 });
 * scheduler.start({ scheduleExpr: 'every day at 9am' });
 */
export class AgentScheduler {
  private readonly options: AgentSchedulerOptions;
  private readonly maxCost: number | null;
  private run?: AbortController;
  private job?: ScheduleJob;
  private executions = 0;
  private successes = 0;
  private failures = 0;
  private spent = 0;
  private nextExecutionAt?: Date;
  private lastExecutionAt?: Date;

  constructor(options: AgentSchedulerOptions) {
    if (typeof options?.agent?.start !== 'function') throw new TypeError('AgentScheduler needs an agent');
    if (!options.task) throw new TypeError('AgentScheduler needs a task');
    this.options = options;
    this.maxCost = options.maxCost === undefined ? 1 : options.maxCost;
  }

  get isRunning(): boolean {
    return this.run !== undefined;
  }

  /** Begin. False when it is running already. A wrong expression throws. */
  start(options: AgentSchedulerStartOptions | string): boolean {
    if (this.run) return false;
    const { scheduleExpr, maxRetries = 3, runImmediately = false, timezone } =
      typeof options === 'string' ? { scheduleExpr: options } as AgentSchedulerStartOptions : options;
    this.job = {
      id: '', name: '', prompt: this.options.task, enabled: true, runCount: 0, since: Date.now(),
      ...parseSchedule(scheduleExpr, timezone),
    };
    this.run = new AbortController();
    void this.loop(this.job, this.run, Math.max(1, maxRetries), runImmediately);
    return true;
  }

  /** No new runs, and no new attempts. An attempt that has begun ends as it would. */
  stop(): void {
    this.run?.abort();
    this.run = undefined;
    this.nextExecutionAt = undefined;
  }

  getStats(): AgentSchedulerStats {
    return {
      isRunning: this.isRunning,
      totalExecutions: this.executions,
      successfulExecutions: this.successes,
      failedExecutions: this.failures,
      successRate: this.executions === 0 ? 0 : (this.successes / this.executions) * 100,
      totalCost: this.spent,
      remainingBudget: this.maxCost === null ? null : Math.max(0, this.maxCost - this.spent),
      ...(this.lastExecutionAt ? { lastExecutionAt: this.lastExecutionAt } : {}),
      ...(this.nextExecutionAt ? { nextExecutionAt: this.nextExecutionAt } : {}),
    };
  }

  private async loop(job: ScheduleJob, { signal }: AbortController, maxRetries: number, runImmediately: boolean): Promise<void> {
    for (let now = runImmediately; ; now = false) {
      if (!now) {
        this.nextExecutionAt = nextRunTime(job);
        await wait(this.nextExecutionAt.getTime() - Date.now(), signal);
      }
      if (signal.aborted) return;
      if (this.maxCost !== null && this.spent >= this.maxCost) {
        console.error(`[AgentScheduler] stopped: ${this.spent.toFixed(4)} USD spent, the limit is ${this.maxCost}`);
        break;
      }
      this.nextExecutionAt = undefined;
      // Runs that came due while this one worked are made up once.
      job.lastRun = Date.now();
      await this.execute(maxRetries, signal);
      if (signal.aborted) return;
      if (job.at && !now) break;
    }
    this.stop();
  }

  private async execute(maxRetries: number, signal: AbortSignal): Promise<void> {
    const { onSuccess, onFailure } = this.options;
    this.executions++;
    this.lastExecutionAt = new Date();
    for (let attempt = 1; ; attempt++) {
      const before = this.options.agent.totalCost ?? 0;
      let result: unknown;
      let failure: Error | undefined;
      try {
        result = await this.attempt();
      } catch (error) {
        failure = error instanceof Error ? error : new Error(String(error));
      }
      this.spent += Math.max(0, (this.options.agent.totalCost ?? 0) - before);

      if (!failure) {
        this.successes++;
        this.tell(() => onSuccess?.(result));
        return;
      }
      if (attempt < maxRetries && !signal.aborted) {
        await wait(Math.min(30_000 * 2 ** (attempt - 1), 300_000), signal);
        if (!signal.aborted) continue;
      }
      this.failures++;
      if (onFailure) this.tell(() => onFailure(failure!));
      else console.error(`[AgentScheduler] ${failure.message}`);
      return;
    }
  }

  /** One turn that does not add to the agent's conversation: each run starts afresh. */
  private async attempt(): Promise<unknown> {
    const { agent, task, timeout } = this.options;
    if (!timeout) return startWithoutHistory(agent, task);
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    const late = new Promise<never>((_, reject) => {
      timer = setTimeout(() => {
        const error = new Error(`The run took longer than ${timeout} seconds`);
        reject(error);
        controller.abort(error);
      }, timerDelay(timeout * 1000));
    });
    const answer = Promise.resolve(supportsRunScope(agent)
      ? agent.start(task, undefined, undefined, controller.signal, undefined, withRunScope(undefined, {}))
      : agent.start(task));
    try {
      return await Promise.race([answer, late]);
    } finally {
      clearTimeout(timer);
    }
  }

  /** A callback that throws must not end the schedule. */
  private tell(callback: () => unknown): void {
    callAndForget(callback, (error) => console.error('[AgentScheduler] callback failed:', error));
  }
}

/** Wait, in steps when it is longer than one timer can, and follow the clock when the computer slept. */
async function wait(ms: number, signal: AbortSignal): Promise<void> {
  const end = Date.now() + ms;
  for (let left = ms; left > 0 && !signal.aborted; left = end - Date.now()) {
    await new Promise<void>((resolve) => {
      const done = () => {
        clearTimeout(timer);
        signal.removeEventListener('abort', done);
        resolve();
      };
      const timer = setTimeout(done, timerDelay(left));
      signal.addEventListener('abort', done);
    });
  }
}
