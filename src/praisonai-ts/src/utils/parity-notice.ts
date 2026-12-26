/**
 * Parity notices for options accepted from the Python SDK surface.
 *
 * The signature parity gate (src/praisonai/praisonai/_dev/parity/signatures)
 * requires every Python constructor/method parameter to exist on the
 * TypeScript side. Some of those parameters are accepted and typed before the
 * behaviour behind them is ported. Such an option must never be silently
 * ignored: a setting that is accepted and does nothing is a defect that no
 * test catches. This helper makes the gap audible once per process and
 * queryable from code.
 *
 * Usage inside a constructor:
 *
 *   if (config.sandbox !== undefined) notYetHonoured('Agent', 'sandbox');
 *
 * Silence with PRAISONAI_PARITY_SILENT=1 (for example in tests), and read
 * back what was accepted-but-unhonoured with `unhonouredOptions()`.
 */

/**
 * Every option this SDK accepts for Python parity but does not yet act on.
 *
 * This is the ledger, not a convenience: the name and signature gates both
 * measure whether a parameter EXISTS, so an option that is accepted and does
 * nothing passes them both. Nothing counted these until they were counted by
 * hand and there were 76. Declaring them in one place makes the number
 * generated rather than remembered -- `praisonai._dev.parity.behaviour` reads
 * this file, writes BEHAVIOUR_PARITY.md, and fails the build if the total
 * grows.
 *
 * To close one: implement the behaviour, delete its entry here, add a test
 * that proves the option changes what the code does, and regenerate.
 * The list is the work queue, and it is meant to shrink to nothing.
 *
 * READ THIS BEFORE "CLOSING" ANY OF THE ENTRIES BELOW.
 *
 * Verified against praisonaiagents on 2026-09-08: Python does not act on most
 * of them either, so implementing them here would make TypeScript DIVERGE from
 * the reference rather than match it.
 *
 *   - AgentTeam knowledge / guardrails / web / reflection / caching / learn:
 *     Python's AgentTeam constructor logs that it "does not yet apply them at
 *     the team level; pass these to individual Agent(...) instances instead".
 *     See TEAM_OPTION_NOTES in agent/team.ts.
 *   - Task web / reflection / autonomy / planning: Python's Task assigns each
 *     to self, and nothing in agents.py or process.py ever reads them back
 *     (grep for `task.<option>`: zero hits). They are stored and ignored.
 *
 * That leaves AgentTeam.autonomy and AgentTeam.toolsRunOn as the only two
 * entries blocked on TypeScript-side work, and both wait on larger subsystems
 * (per-Agent autonomy, and sandbox compute providers).
 *
 * The count below is therefore NOT a backlog of ten missing features. It is
 * kept as-is rather than trimmed, because silently shrinking a parity number
 * is the failure this tooling exists to catch -- but anyone treating it as a
 * work queue should start from the two entries named above.
 */
export const UNHONOURED_OPTIONS: Readonly<Record<string, readonly string[]>> = {
  'AgentTeam.__init__': [
    'knowledge', 'guardrails', 'web', 'reflection', 'caching', 'learn',
  ],
  'Task.__init__': [
    'autonomy', 'web', 'reflection', 'planning',
  ],
} as const;

/** The options still unhonoured for one surface, or [] if the surface is clean. */
export function unhonouredFor(surface: string): readonly string[] {
  return UNHONOURED_OPTIONS[surface] ?? [];
}

/** How many options are accepted but not yet acted on, across every surface. */
export function unhonouredCount(): number {
  return Object.values(UNHONOURED_OPTIONS).reduce((n, list) => n + list.length, 0);
}

const seen = new Set<string>();

/** Whether PRAISONAI_PARITY_SILENT turns these notices off. */
export function silenced(): boolean {
  const env = (globalThis as { process?: { env?: Record<string, string | undefined> } }).process?.env;
  return env?.PRAISONAI_PARITY_SILENT === '1' || env?.PRAISONAI_PARITY_SILENT === 'true';
}

/**
 * Record that `option` on `surface` was supplied by the caller but is not yet
 * honoured by the TypeScript implementation. Warns once per (surface, option).
 */
export function notYetHonoured(surface: string, option: string, detail?: string): void {
  sayOnce(surface, option, `is accepted for parity with the Python SDK but is not yet honoured in TypeScript.${detail ? ` ${detail}` : ''}`);
}

/** The same for an option that works, only not beside the others that were given. `why` is a sentence. */
export function hasNoEffect(surface: string, option: string, why: string): void {
  sayOnce(surface, option, `has no effect here. ${why}`);
}

function sayOnce(surface: string, option: string, what: string): void {
  const key = `${surface}.${option}`;
  if (seen.has(key)) return;
  seen.add(key);
  if (!silenced()) console.warn(`[praisonai] ${surface}: option "${option}" ${what}`);
}

/** Every (surface, option) pair reported so far, as "Surface.option" keys. */
export function unhonouredOptions(): string[] {
  return Array.from(seen).sort();
}

/** Test helper: forget previously reported keys so warnings fire again. */
export function resetParityNotices(): void {
  seen.clear();
}

/** The settings that are not in `known`, which is in camelCase; the snake_case of a known one counts as known. */
export function unknownFields(value: Record<string, unknown>, known: readonly string[]): Record<string, unknown> {
  const camel = (key: string) => key.replace(/_([a-z])/g, (_, letter: string) => letter.toUpperCase());
  return Object.fromEntries(Object.entries(value).filter(([key]) => !known.includes(camel(key))));
}

/** Say which settings of an option nothing reads, a misspelled one for example. */
export function warnUnknownFields(option: string, value: Record<string, unknown>, known: readonly string[]): void {
  const unknown = Object.keys(unknownFields(value, known));
  if (unknown.length === 0 || silenced()) return;
  console.warn(`[praisonai] ${option}: nothing reads ${unknown.join(', ')}. Valid fields: ${known.join(', ')}`);
}
