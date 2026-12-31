/**
 * Schedule expressions, the same ones Python reads
 * (praisonaiagents/scheduler/parser.py).
 *
 * - `hourly`, `daily`, `weekly`, `3600` (seconds), `*\/30m`, `every 5 minutes`
 * - `cron:0 7 * * *`, or just `0 7 * * *`
 * - `at:2026-03-01T09:00:00`, `in 20 minutes`, `at 9am` (one time)
 * - `every day at 9am`, `weekdays at 9am`, `every monday 9am`, `mon,wed 17:30`
 */
import { nextCronTime } from '../cli/features/cron';

/** When a job runs: exactly one of the three. */
export type Schedule =
  | { interval: number; cron?: undefined; at?: undefined; timezone?: string }
  | { cron: string; interval?: undefined; at?: undefined; timezone?: string }
  /** ISO 8601 with an offset. */
  | { at: string; interval?: undefined; cron?: undefined; timezone?: string };

const KEYWORDS = new Map([['hourly', 3600], ['daily', 86_400], ['weekly', 604_800]]);

const UNITS: Record<string, number> = { s: 1, sec: 1, second: 1, m: 60, min: 60, minute: 60, h: 3600, hr: 3600, hour: 3600, day: 86_400, week: 604_800 };
const UNIT = '(s|m|h|(?:sec|second|min|minute|hr|hour|day|week)s?)';
const INTERVAL = new RegExp(`^(?:every\\s+|\\*/)?(\\d+)\\s*${UNIT}$`);
const EVERY_UNIT = new RegExp(`^every\\s+${UNIT}$`);
const RELATIVE = new RegExp(`^in\\s+(\\d+)\\s*${UNIT}$`);

const DAYS = new Map(Object.entries({
  sunday: '0', sun: '0', monday: '1', mon: '1', tuesday: '2', tue: '2', tues: '2', wednesday: '3', wed: '3',
  thursday: '4', thu: '4', thur: '4', thurs: '4', friday: '5', fri: '5', saturday: '6', sat: '6',
  weekday: '1-5', weekdays: '1-5', weekend: '0,6', weekends: '0,6',
}));
const FILLER = new Set(['every', 'each', 'at', 'on', 'and', 'day', 'daily', 'the', 'of', 'a']);

const unitSeconds = (unit: string) => UNITS[unit] ?? UNITS[unit.replace(/s$/, '')];

/** `9am`, `9:30pm` or `17:00` as [hour, minute]. */
function parseClock(text: string): [number, number] | undefined {
  const [, hourText, minuteText = '0', half] = /^(\d{1,2})(?::(\d{2}))?(am|pm)?$/.exec(text) ?? [];
  if (hourText === undefined) return undefined;
  let hour = Number(hourText);
  if (half) {
    if (hour < 1 || hour > 12) return undefined;
    hour = (hour % 12) + (half === 'pm' ? 12 : 0);
  }
  return hour > 23 || Number(minuteText) > 59 ? undefined : [hour, Number(minuteText)];
}

/** Days and a clock time in words, or undefined when it is something else. */
function parseWords(text: string): { minute: number; hour: number; weekdays: string } | undefined {
  const days: string[] = [];
  let clock: [number, number] | undefined;
  for (const word of text.replace(/(\d)\s+(am|pm)\b/g, '$1$2').split(/[\s,]+/).filter(Boolean)) {
    const day = DAYS.get(word);
    if (day) days.push(day);
    else if (!FILLER.has(word)) {
      const time = clock ? undefined : parseClock(word);
      if (!time) return undefined;
      clock = time;
    }
  }
  return clock && { hour: clock[0], minute: clock[1], weekdays: days.join(',') || '*' };
}

/**
 * The moment an ISO 8601 time names. Without an offset it is the time on the
 * clock in `timezone` (else PRAISONAI_SCHEDULE_TIMEZONE, else this computer's zone).
 */
export function parseTime(text: string, timezone?: string): Date {
  const [, date, hour = '00', minute = '00', second = '00', fraction, offset] =
    /^(\d{4}-\d{2}-\d{2})(?:[T ](\d{2}):(\d{2})(?::(\d{2})(?:\.(\d+))?)?\s*(Z|[+-]\d{2}:?\d{2})?)?$/i.exec(text.trim()) ?? [];
  // `.5` is 500 milliseconds; digits past the third are dropped, not rounded.
  const milliseconds = fraction ? Number(fraction.slice(0, 3).padEnd(3, '0')) : 0;
  const utc = Date.parse(`${date}T${hour}:${minute}:${second}Z`);
  // 2026-02-30 is a date to `Date.parse`, in March.
  if (Number.isNaN(utc) || !new Date(utc).toISOString().startsWith(date)) throw new Error(`Not an ISO 8601 time: ${text}`);
  if (offset) return new Date(new Date(`${date}T${hour}:${minute}:${second}${offset}`).getTime() + milliseconds);
  // The cron engine knows the zones and their clock changes.
  const [, month, day] = date.split('-').map(Number);
  const from = new Date(utc - 26 * 3600_000);
  const at = nextCronTime(`${Number(minute)} ${Number(hour)} ${day} ${month} *`, from, timezone);
  return new Date(at.getTime() + Number(second) * 1000 + milliseconds);
}

/** Read a schedule expression. Throws an error that says what is accepted. */
export function parseSchedule(expression: string, timezone?: string): Schedule {
  const given = expression.trim();
  const text = given.toLowerCase().replace(/\s+/g, ' ');
  const zone = timezone ? { timezone } : {};
  if (timezone) nextCronTime('* * * * *', new Date(), timezone); // refuses an unknown zone

  const interval = (seconds: number): Schedule => {
    if (!(seconds >= 1)) throw new Error('A schedule interval must be at least 1 second');
    return { interval: seconds, ...zone };
  };
  const cron = (value: string): Schedule => {
    nextCronTime(value, new Date(), timezone); // refuses a wrong expression
    return { cron: value, ...zone };
  };
  const once = (time: Date): Schedule => ({ at: time.toISOString(), ...zone });

  const keyword = KEYWORDS.get(text);
  if (keyword) return interval(keyword);
  if (text.startsWith('cron:')) return cron(given.slice(5).trim());
  if (text.startsWith('at:')) return once(parseTime(given.slice(3), timezone));
  if (/^\d+$/.test(text)) return interval(Number(text));

  const every = INTERVAL.exec(text);
  if (every) return interval(Number(every[1]) * unitSeconds(every[2]));
  const everyUnit = EVERY_UNIT.exec(text);
  if (everyUnit) return interval(unitSeconds(everyUnit[1]));
  const relative = RELATIVE.exec(text);
  if (relative) return once(new Date(Date.now() + Number(relative[1]) * unitSeconds(relative[2]) * 1000));

  // Python wants `cron:` in front; the bare form cannot mean anything else.
  if (text.startsWith('@') || (text.split(' ').length === 5 && /^[\d*]/.test(text) && /[*]/.test(text))) return cron(given);

  const words = parseWords(text);
  if (words) {
    const value = `${words.minute} ${words.hour} * * ${words.weekdays}`;
    if (words.weekdays !== '*' || /^(every|daily|each)\b/.test(text)) return cron(value);
    return once(nextCronTime(value, new Date(), timezone));
  }
  throw new Error(`Unrecognised schedule: "${expression}". Use "hourly", "daily", "every 5 minutes", "in 20 minutes", `
    + '"at 9am", "every day at 9am", "weekdays at 9am", "every monday 9am", "cron:0 7 * * *" or "at:2026-03-01T09:00:00".');
}

/** Python name of {@link parseSchedule}. */
export const parse_schedule = parseSchedule;
