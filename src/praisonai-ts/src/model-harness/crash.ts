/**
 * A crash that the test runner survives: see `crash()` and `untilCrash()` in ../testing.
 *
 * What runs inside `untilCrash()` counts as one program. When it dies, its scripted models give
 * no more answers and its run journals take no more steps, as if the process were gone, and
 * the locks of its runs are given back, which the operating system does for a dead process.
 * Loaded by the first `untilCrash()`. Node.js only.
 */
import { AsyncLocalStorage } from 'async_hooks';
// Not the global one, which a test runner with fake timers replaces.
import { setImmediate } from 'timers';
import { RunJournal } from '../runtime/journal';
import { ScriptedModel } from './scripted';

interface Program {
  dead: boolean;
  die(): void;
  journals: Set<RunJournal>;
  /** The durable runs that it works on, by id. */
  runs: Map<string, (over: boolean) => void>;
}

const programs = new AsyncLocalStorage<Program>();
const never = (): Promise<never> => new Promise(() => undefined);

/** From here on `method` never ends in a program that is dead. */
function endsWithProgram(prototype: any, method: string): void {
  const original = prototype[method];
  prototype[method] = async function (...args: unknown[]) {
    const program = programs.getStore();
    if (!program) return original.apply(this, args);
    if (program.dead) return never();
    if (this instanceof RunJournal) program.journals.add(this);
    const result = await original.apply(this, args);
    return program.dead ? never() : result;
  };
}

let watching = false;
/** Once, and not at import: a file of this package does nothing when it loads. */
function watchPrograms(): void {
  if (watching) return;
  watching = true;
  endsWithProgram(ScriptedModel.prototype, 'next');
  // Every other method of the journal begins with this one.
  endsWithProgram(RunJournal.prototype, 'open');

  const { claim } = RunJournal.prototype;
  RunJournal.prototype.claim = async function (runId) {
    const release = await claim.call(this, runId);
    const program = programs.getStore();
    if (!program || !release) return release;
    if (program.dead) {
      release(false);
      return never();
    }
    program.runs.set(runId, release);
    return (over) => {
      if (program.runs.delete(runId)) release(over);
    };
  };
}

export function crash(): Promise<never> | undefined {
  const program = programs.getStore();
  program?.die();
  return program && never();
}

export async function untilCrash(run: () => unknown): Promise<string[]> {
  watchPrograms();
  let program!: Program;
  const death = new Promise<void>((resolve) => {
    program = { dead: false, die() { this.dead = true; resolve(); }, journals: new Set(), runs: new Map() };
  });
  const end = programs.run(program, async () => run()).then(() => {
    if (!program.dead) throw new Error('untilCrash: the program came to its end without a crash().');
  });
  await Promise.race([death, end]);
  // A step that was just being written is either on the disk now, or never will be.
  await new Promise<void>((resolve) => { setImmediate(resolve); });
  const left = [...program.runs];
  left.forEach(([, release]) => release(false));
  await Promise.all([...program.journals].map((journal) => journal.close()));
  return left.map(([runId]) => runId);
}
