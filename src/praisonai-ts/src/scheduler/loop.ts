import { callAndForget } from '../utils/callback';
import { getDefaultStore, type ScheduleJob, type ScheduleStore } from './store';

export interface ScheduleLoopOptions {
  /** Runs one due job. What it returns is ignored; when it throws, the job keeps the message as `lastError`. */
  onTrigger: (job: ScheduleJob) => unknown;
  /** Default: the file that the CLI and the schedule tools use. */
  store?: ScheduleStore;
  /** Seconds between two looks at the store. Default 30. */
  tickSeconds?: number;
  /** Called when a job failed, or when the store could not be read (`job` is undefined). */
  onError?: (error: Error, job?: ScheduleJob) => void;
}

/**
 * Runs saved schedules when they are due.
 *
 * @example
 * const loop = new ScheduleLoop({ onTrigger: (job) => agent.start(job.prompt) });
 * loop.start();   // keeps the program running until loop.stop()
 */
export class ScheduleLoop {
  private readonly store: ScheduleStore;
  private readonly tickMs: number;
  private readonly busy = new Set<string>();
  private timer?: ReturnType<typeof setInterval>;

  constructor(private readonly options: ScheduleLoopOptions) {
    this.store = options.store ?? getDefaultStore();
    const seconds = options.tickSeconds ?? 30;
    if (!(seconds > 0 && seconds <= 86_400)) throw new RangeError('tickSeconds must be between 0 and 86400');
    this.tickMs = seconds * 1000;
  }

  get isRunning(): boolean {
    return this.timer !== undefined;
  }

  start(): void {
    if (this.timer) return;
    const tick = () => this.fireDue().catch((error) => this.report(error));
    this.timer = setInterval(() => void tick(), this.tickMs);
    void tick();
  }

  /** No new runs. A run that has begun is not ended. */
  stop(): void {
    clearInterval(this.timer);
    this.timer = undefined;
  }

  /** Run what is due now, once, and wait for it. For your own timer, such as the cron of a host. */
  async fireDue(): Promise<void> {
    const due = await this.store.claimDue(Date.now(), this.busy);
    await Promise.all(due.map((job) => this.run(job)));
  }

  private async run(job: ScheduleJob): Promise<void> {
    this.busy.add(job.id);
    let failure: Error | undefined;
    try {
      await this.options.onTrigger(job);
    } catch (error) {
      failure = error instanceof Error ? error : new Error(String(error));
      this.report(failure, job);
    }
    try {
      await this.store.finish(job, failure && (failure.message || failure.name));
    } catch (error) {
      this.report(error, job);
    } finally {
      this.busy.delete(job.id);
    }
  }

  private report(error: unknown, job?: ScheduleJob): void {
    const failure = error instanceof Error ? error : new Error(String(error));
    const { onError } = this.options;
    if (onError) callAndForget(() => onError(failure, job), (reason) => console.error('[ScheduleLoop] onError failed:', reason));
    else console.error(`[ScheduleLoop]${job ? ` ${job.name}` : ''}: ${failure.message}`);
  }
}
