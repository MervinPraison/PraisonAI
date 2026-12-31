/**
 * Saved schedules. The CLI (`praisonai-ts scheduler`), the schedule tools of an
 * agent and `ScheduleLoop` read and write the same file.
 */
import * as path from 'path';
import { nextCronTime } from '../cli/features/cron';
import { readJson, updateJson } from '../cli/runtime/json-file';
import { getDataDir } from '../utils/data-dir';
import { randomUUID } from '../utils/uuid';

export interface ScheduleJob {
  id: string;
  /** Unique in its store. */
  name: string;
  /** What the agent is asked to do. */
  prompt: string;
  /** Seconds between two runs. One of `interval`, `cron` and `at` is set. */
  interval?: number;
  cron?: string;
  /** ISO 8601: the job runs one time, then it is removed. */
  at?: string;
  /** IANA name for `cron`. */
  timezone?: string;
  enabled: boolean;
  /** Runs that were due before this time do not count: when it was created or enabled. */
  since: number;
  lastRun?: number;
  /** Runs so far, failed ones too. */
  runCount: number;
  /** Remove the job after this many runs. */
  maxRuns?: number;
  /** ISO 8601: the job does not run from this time on, and is removed. */
  until?: string;
  lastError?: string;
}

export type NewScheduleJob = Pick<ScheduleJob, 'name' | 'prompt'>
  & Partial<Pick<ScheduleJob, 'interval' | 'cron' | 'at' | 'timezone' | 'maxRuns' | 'until' | 'enabled'>>;

/** What `ScheduleLoop` and the schedule tools need from a store. Write your own to keep jobs elsewhere. */
export interface ScheduleStore {
  list(): Promise<ScheduleJob[]>;
  add(job: NewScheduleJob): Promise<ScheduleJob>;
  /** By id or by name. False when there is none. */
  remove(idOrName: string): Promise<boolean>;
  setEnabled(idOrName: string, enabled: boolean): Promise<ScheduleJob | undefined>;
  /**
   * Take the jobs that are due at `now`, in one step: no other loop on this
   * store gets the same run. Jobs whose id is in `busy` are left for later.
   */
  claimDue(now: number, busy?: ReadonlySet<string>): Promise<ScheduleJob[]>;
  /** Take one job now, due or not. It keeps its next run, also a one-time job. */
  claim(idOrName: string, now: number): Promise<ScheduleJob | undefined>;
  /** Say how a taken run went. */
  finish(job: ScheduleJob, error?: string): Promise<void>;
}

/** When the job runs next. A run that was missed is due at once, one time, as in Python. */
export function nextRunTime({ cron, timezone, interval, at, since, lastRun }: ScheduleJob): Date {
  if (at) return new Date(at);
  const last = Math.max(since, lastRun ?? 0);
  return cron ? nextCronTime(cron, new Date(last), timezone) : new Date(last + interval! * 1000);
}

const isOver = ({ until }: ScheduleJob, now: number) => until !== undefined && !(now < Date.parse(until));
function isDue(job: ScheduleJob, now: number): boolean {
  try {
    return job.enabled && !isOver(job, now) && nextRunTime(job).getTime() <= now;
  } catch {
    return false; // A job edited by hand into something unreadable must not keep the others from running.
  }
}
const matches = (idOrName: string) => ({ id, name }: ScheduleJob) => id === idOrName || name === idOrName;

const UNFINISHED = 'Its last run has not finished. If nothing is running it, enable it to run it again.';

/** Count a run and move the job on. The last run switches the job off until `finish`, so a crash cannot run it twice or lose it. */
function take(job: ScheduleJob, now: number, byHand = false): ScheduleJob {
  job.lastRun = now;
  job.runCount++;
  if (byHand) return { ...job };
  if (job.at || (job.maxRuns !== undefined && job.runCount >= job.maxRuns)) {
    job.enabled = false;
    job.lastError = UNFINISHED;
  }
  return { ...job };
}

/** Schedules in one JSON file, which several programs may use at the same time. */
export class FileScheduleStore implements ScheduleStore {
  /** The file. Default: `<PraisonAI folder>/cli/schedules.json`, the one the CLI uses. */
  readonly file: string;

  constructor(file?: string) {
    this.file = file ?? path.join(getDataDir(), 'cli', 'schedules.json');
  }

  private change<R>(edit: (jobs: ScheduleJob[]) => R): Promise<R> {
    return updateJson<ScheduleJob[], R>(this.file, [], edit);
  }

  async list(): Promise<ScheduleJob[]> {
    return readJson<ScheduleJob[]>(this.file, []);
  }

  async add(job: NewScheduleJob): Promise<ScheduleJob> {
    if (!job.name) throw new Error('A schedule needs a name');
    if ([job.interval, job.cron, job.at].filter((when) => when !== undefined).length !== 1) {
      throw new Error('A schedule needs one of interval, cron and at');
    }
    if (job.interval !== undefined && !(job.interval >= 1)) throw new Error('interval must be a number of seconds, 1 or more');
    if (job.maxRuns !== undefined && !(Number.isInteger(job.maxRuns) && job.maxRuns >= 1)) throw new Error('maxRuns must be a whole number, 1 or more');
    for (const time of [job.at, job.until]) {
      if (time !== undefined && Number.isNaN(Date.parse(time))) throw new Error(`Not an ISO 8601 time: ${time}`);
    }
    const saved: ScheduleJob = { id: `task_${randomUUID().slice(0, 8)}`, enabled: true, ...job, since: Date.now(), runCount: 0 };
    nextRunTime(saved); // refuses a wrong expression or time zone
    return this.change((jobs) => {
      if (jobs.some(({ name }) => name === job.name)) throw new Error(`A schedule named ${job.name} exists. Remove it first.`);
      jobs.push(saved);
      return { ...saved };
    });
  }

  remove(idOrName: string): Promise<boolean> {
    return this.change((jobs) => {
      const index = jobs.findIndex(matches(idOrName));
      if (index >= 0) jobs.splice(index, 1);
      return index >= 0;
    });
  }

  setEnabled(idOrName: string, enabled: boolean): Promise<ScheduleJob | undefined> {
    return this.change((jobs) => {
      const job = jobs.find(matches(idOrName));
      if (!job) return undefined;
      if (enabled && !job.enabled) {
        job.since = Date.now();
        // Its last run failed or never ended: that run does not count.
        if (job.maxRuns !== undefined && job.runCount >= job.maxRuns) job.runCount = job.maxRuns - 1;
      }
      job.enabled = enabled;
      return { ...job };
    });
  }

  async claimDue(now: number, busy: ReadonlySet<string> = new Set()): Promise<ScheduleJob[]> {
    const wanted = (job: ScheduleJob) => !busy.has(job.id) && isDue(job, now);
    // Looking is cheap; the file is locked and written only when there is something to do.
    if (!(await this.list()).some((job) => wanted(job) || (isOver(job, now) && !busy.has(job.id)))) return [];
    return this.change((jobs) => {
      const due = jobs.filter(wanted).map((job) => take(job, now));
      for (let i = jobs.length - 1; i >= 0; i--) {
        if (isOver(jobs[i], now) && !busy.has(jobs[i].id)) jobs.splice(i, 1);
      }
      return due;
    });
  }

  claim(idOrName: string, now: number): Promise<ScheduleJob | undefined> {
    return this.change((jobs) => {
      const job = jobs.find(matches(idOrName));
      return job && take(job, now, true);
    });
  }

  finish({ id, enabled }: ScheduleJob, error?: string): Promise<void> {
    return this.change((jobs) => {
      const index = jobs.findIndex((job) => job.id === id);
      if (index < 0) return;
      const job = jobs[index];
      if (error !== undefined) job.lastError = error;
      // Switched off by `take`: that was its last run. A failed job stays, switched off, to be seen.
      else if (!enabled && job.lastError === UNFINISHED) jobs.splice(index, 1);
      else delete job.lastError;
    });
  }
}

let defaultStore: ScheduleStore | undefined;

/** The store the schedule tools and `ScheduleLoop` use when none is given. */
export function getDefaultStore(): ScheduleStore {
  return defaultStore ?? new FileScheduleStore();
}

/** Use another store, everywhere in this program. `undefined` brings back the file. */
export function setDefaultStore(store: ScheduleStore | undefined): void {
  defaultStore = store;
}
