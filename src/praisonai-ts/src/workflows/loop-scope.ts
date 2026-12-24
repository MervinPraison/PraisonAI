/**
 * Keeping concurrent iterations and branches apart.
 *
 * Each one runs on its own copy of the workflow context, so a step reads its own
 * item and its own earlier steps. What they wrote goes back to the shared
 * context when all are done, in item order (Python: `_isolate_scope`).
 */

import { DEFAULT_MAX_PARALLEL_WORKERS } from './patterns';
import type { WorkflowContext } from './index';

/**
 * A context of its own for one iteration or branch. The copy is one level deep:
 * an object or list stored in the context stays the same object in every copy.
 */
export function forkContext(parent: WorkflowContext): WorkflowContext {
  const stepResults = new Map(parent.stepResults);
  const metadata = { ...parent.metadata };
  return {
    ...parent,
    stepResults,
    metadata,
    get: <T = any>(stepName: string) => stepResults.get(stepName)?.output as T | undefined,
    set: (key: string, value: any) => { metadata[key] = value; },
  };
}

/**
 * Write what each fork changed back to `parent`, in order, so the last item wins
 * whatever finished last.
 *
 * @param own - names that belong to one iteration only, such as the current item.
 */
export function mergeForks(
  parent: WorkflowContext,
  forks: ReadonlyArray<WorkflowContext | undefined>,
  own: readonly string[] = [],
): void {
  const metadata = { ...parent.metadata };
  const stepResults = new Map(parent.stepResults);
  for (const fork of forks) {
    if (!fork) continue;
    for (const [key, value] of Object.entries(fork.metadata)) {
      if (!own.includes(key) && (!(key in metadata) || value !== metadata[key])) parent.metadata[key] = value;
    }
    for (const [name, result] of fork.stepResults) {
      if (result !== stepResults.get(name)) parent.stepResults.set(name, result);
    }
  }
}

/** Python: _effective_workers — clamp by item count and the default cap. */
export function effectiveWorkers(userMax: number | null | undefined, count: number): number {
  if (count <= 0) return 1;
  if (userMax !== null && userMax !== undefined && userMax > 0) {
    return Math.max(1, Math.min(userMax, count));
  }
  return Math.max(1, Math.min(DEFAULT_MAX_PARALLEL_WORKERS, count));
}

/** Run `run(0..count-1)` with at most `workers` at a time; `stopped` ends the hand-out of new ones. */
export async function runPool(
  count: number,
  workers: number,
  run: (index: number) => Promise<void>,
  stopped: () => boolean,
): Promise<void> {
  let next = 0;
  const worker = async (): Promise<void> => {
    while (next < count && !stopped()) await run(next++);
  };
  await Promise.all(Array.from({ length: workers }, () => worker()));
}
