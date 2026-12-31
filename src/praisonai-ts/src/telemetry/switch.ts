/**
 * Whether the runs of an agent are counted. Off unless the user turns it on:
 * `new Agent({ telemetry: true })` for one agent, `enableTelemetry()` or
 * `PRAISONAI_TELEMETRY_ENABLED=true` for all of them. An opt-out in the
 * environment wins over all three.
 *
 * Small on purpose: every agent run asks {@link countsUsage}, and only one that
 * is counted loads the rest (`./agent-usage`).
 */

const OPT_OUT = ['DO_NOT_TRACK', 'PRAISONAI_TELEMETRY_DISABLED', 'PRAISONAI_DISABLE_TELEMETRY', 'PRAISONAI_PERFORMANCE_DISABLED'];
const OPT_IN = ['PRAISONAI_TELEMETRY_ENABLED', 'PRAISONAI_PERFORMANCE_ENABLED'];

/** What `enableTelemetry()` or `disableTelemetry()` said last. */
let chosen: boolean | undefined;

function isSet(names: string[]): boolean {
  const env = typeof process === 'undefined' ? undefined : process.env;
  return names.some((name) => /^(true|1|yes)$/i.test(env?.[name] ?? ''));
}

/** The environment says no. Nothing in a program changes that. */
export function telemetryOptedOut(): boolean {
  return isSet(OPT_OUT);
}

export function chooseUsage(on: boolean): void {
  chosen = on;
}

/** Are the runs of an agent with this `telemetry` option counted? */
export function countsUsage(option?: boolean): boolean {
  if (option === false || chosen === false) return false;
  return (option || chosen || isSet(OPT_IN)) === true && !telemetryOptedOut();
}
