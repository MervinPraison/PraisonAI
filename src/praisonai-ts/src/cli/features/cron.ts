/**
 * Cron expressions: `minute hour day month weekday`, or @hourly, @daily, @weekly,
 * @monthly and @yearly.
 *
 * A field holds `*`, numbers, ranges (`1-5`), steps (`0-59/15`, `10-40/10`, `5/20`)
 * and lists of these; months and weekdays may be named (`jan`, `mon-fri`), and
 * Sunday is 0 or 7. When both the day and the weekday are limited, either one is
 * enough. Same rules as Python, which uses croniter.
 */

interface Field {
  name: string;
  min: number;
  max: number;
  names?: string[];
}

const FIELDS: Field[] = [
  { name: 'minute', min: 0, max: 59 },
  { name: 'hour', min: 0, max: 23 },
  { name: 'day', min: 1, max: 31 },
  { name: 'month', min: 1, max: 12, names: ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec'] },
  { name: 'weekday', min: 0, max: 7, names: ['sun', 'mon', 'tue', 'wed', 'thu', 'fri', 'sat'] },
];

const MACROS: Record<string, string> = {
  '@hourly': '0 * * * *',
  '@daily': '0 0 * * *',
  '@midnight': '0 0 * * *',
  '@weekly': '0 0 * * 0',
  '@monthly': '0 0 1 * *',
  '@yearly': '0 0 1 1 *',
  '@annually': '0 0 1 1 *',
};

const MINUTE = 60_000;
const DAY = 24 * 60 * MINUTE;
/** 29 February can be eight years away (2096 to 2104); with a weekday, longer. */
const MAX_DAYS = 41 * 366;

export interface Cron {
  minutes: number[];
  hours: number[];
  days: Set<number>;
  months: Set<number>;
  weekdays: Set<number>;
  /** Day and weekday are both limited: one of them is enough. */
  eitherDay: boolean;
}

function parseField(text: string, { name, min, max, names }: Field): number[] {
  const wrong = () => new Error(`Invalid cron expression: "${text}" is not a ${name} (${min}-${max})`);
  const number = (value: string): number => {
    const named = names?.indexOf(value.toLowerCase()) ?? -1;
    const parsed = named >= 0 ? named + (min === 1 ? 1 : 0) : /^\d+$/.test(value) ? Number(value) : NaN;
    if (!(parsed >= min && parsed <= max)) throw wrong();
    return parsed;
  };
  const values = new Set<number>();
  for (const part of text.split(',')) {
    const [, from, to, step] = /^(\*|\?|\w+)(?:-(\w+))?(?:\/(\d+))?$/.exec(part) ?? [];
    if (from === undefined || step === '0' || Number(step) === 0) throw wrong();
    const any = from === '*' || from === '?';
    if (any && to !== undefined) throw wrong();
    // Weekday 7 is only another name for Sunday.
    const last = name === 'weekday' ? 6 : max;
    const start = any ? min : number(from);
    const end = to !== undefined ? number(to) : any || step !== undefined ? last : start;
    if (end < start && to !== undefined) throw wrong();
    for (let value = start; value <= Math.max(end, start); value += Number(step ?? 1)) {
      values.add(name === 'weekday' ? value % 7 : value);
    }
  }
  return [...values].sort((a, b) => a - b);
}

/** Read a cron expression. Throws an error that names the wrong field. */
export function parseCron(expression: string): Cron {
  const text = expression.trim();
  const parts = (MACROS[text.toLowerCase()] ?? text).split(/\s+/);
  if (parts.length !== 5) {
    throw new Error('Invalid cron expression. Expected: minute hour day month weekday');
  }
  const [minutes, hours, days, months, weekdays] = parts.map((part, index) => parseField(part, FIELDS[index]));
  const limited = (part: string) => part !== '*' && part !== '?';
  return {
    minutes, hours,
    days: new Set(days), months: new Set(months), weekdays: new Set(weekdays),
    eitherDay: limited(parts[2]) && limited(parts[4]),
  };
}

const clocks = new Map<string, Intl.DateTimeFormat>();

/** Minutes east of UTC in this zone at this time, in milliseconds. */
function offsetAt(time: number, zone: string): number {
  let clock = clocks.get(zone);
  if (!clock) {
    try {
      clock = new Intl.DateTimeFormat('en-US', {
        timeZone: zone, hourCycle: 'h23',
        year: 'numeric', month: 'numeric', day: 'numeric', hour: 'numeric', minute: 'numeric', second: 'numeric',
      });
    } catch {
      throw new Error(`Unknown time zone: ${zone}. Use a name such as Europe/London.`);
    }
    clocks.set(zone, clock);
  }
  const part: Record<string, number> = {};
  for (const { type, value } of clock.formatToParts(time)) part[type] = Number(value);
  return Date.UTC(part.year, part.month - 1, part.day, part.hour, part.minute, part.second) - Math.floor(time / 1000) * 1000;
}

/** The time zone of this computer. */
const localZone = () => Intl.DateTimeFormat().resolvedOptions().timeZone;

/**
 * The first time after `from` that matches. `timezone` is an IANA name; the
 * default is PRAISONAI_SCHEDULE_TIMEZONE, else the zone of this computer.
 *
 * When clocks go forward, a time that is skipped runs at the first moment after
 * the gap, unless the job runs every hour anyway. When they go back, a time that comes twice runs twice, as in Python.
 */
export function nextCronTime(cron: string | Cron, from: Date = new Date(), timezone?: string): Date {
  const { minutes, hours, days, months, weekdays, eitherDay } = typeof cron === 'string' ? parseCron(cron) : cron;
  const zone = timezone || process.env.PRAISONAI_SCHEDULE_TIMEZONE || localZone();
  const start = from.getTime();
  // Days are counted on the clock of the zone, written as if it were UTC.
  const firstDay = Math.floor((start + offsetAt(start, zone)) / DAY) * DAY;

  for (let n = 0; n < MAX_DAYS; n++) {
    const day = firstDay + n * DAY;
    const date = new Date(day);
    if (!months.has(date.getUTCMonth() + 1)) continue;
    const dayMatches = days.has(date.getUTCDate());
    const weekdayMatches = weekdays.has(date.getUTCDay());
    if (eitherDay ? !dayMatches && !weekdayMatches : !dayMatches || !weekdayMatches) continue;

    // An offset holds for the whole day unless the clocks change on it.
    const offsets = [...new Set([offsetAt(day - DAY / 2, zone), offsetAt(day + 1.5 * DAY, zone)])];
    let best = Infinity;
    for (const hour of hours) {
      for (const minute of minutes) {
        const wall = day + (hour * 60 + minute) * MINUTE;
        const times = offsets.map((offset) => wall - offset);
        const real = offsets.length === 1 ? times : times.filter((time) => time + offsetAt(time, zone) === wall);
        if (real.length === 0 && hours.length < 24) real.push(endOfGap(Math.min(...times), Math.max(...times), zone));
        for (const time of real) {
          if (time > start && time < best) best = time;
        }
      }
      if (best < Infinity && offsets.length === 1) break;
    }
    if (best < Infinity) return new Date(best);
  }
  throw new Error('Invalid cron expression: no date ever matches it');
}

/** The minute in which the zone's offset changes, between two times around it. */
function endOfGap(before: number, after: number, zone: string): number {
  const offset = offsetAt(before, zone);
  while (after - before > MINUTE) {
    const middle = Math.floor((before + after) / 2 / MINUTE) * MINUTE;
    if (offsetAt(middle, zone) === offset) before = middle;
    else after = middle;
  }
  return after;
}
