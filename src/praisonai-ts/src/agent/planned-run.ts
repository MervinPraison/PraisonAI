/**
 * Plan a task, work through every step, then write one report.
 *
 * Python parity: `Agent._start_with_planning` (agent/execution_mixin.py).
 * Loaded by `agent.start()` with `planning` only. The steps are turns of the
 * agent's own conversation, so each one sees the results of those before it.
 */
import type { Plan } from '../planning';
import type { RunHost } from './autonomous-run';
import { throwIfCancelled } from './cancelled';
import { Logger } from '../utils/logger';

export interface PlannedRunOptions {
  /** Drafts the plan. */
  plan(signal: AbortSignal | undefined): Promise<Plan>;
  /** Most steps of the plan that are run. */
  maxSteps: number;
  signal?: AbortSignal;
}

/** Python `_planning_compilation_prompt`. */
function reportPrompt(task: string, results: ReadonlyArray<{ description: string; result: string }>): string {
  return [
    'Compile one comprehensive, detailed answer to the task below from the results of its steps.',
    `Task: ${task}`,
    `## Results\n\n${results.map(({ description, result }, i) => `### Step ${i + 1}: ${description}\n\n${result}`).join('\n\n')}`,
    '## Instructions\n1. Combine everything into a single, well-organised document with clear headings.\n'
    + '2. Preserve all details, numbers and findings; do not summarise them away.\n'
    + '3. Do not describe the steps themselves.',
    'Write the complete answer:',
  ].join('\n\n');
}

/**
 * `answer` marks the turn whose text is returned: it is the one that has to fit
 * an output schema.
 */
export async function runPlanned(
  host: Pick<RunHost, 'name' | 'signal'> & { turn(prompt: string, answer: boolean, signal: AbortSignal | undefined): Promise<string> },
  task: string,
  options: PlannedRunOptions,
): Promise<string> {
  const signal = options.signal ?? host.signal;
  throwIfCancelled(signal);
  const plan = await options.plan(signal);
  throwIfCancelled(signal);
  if (plan.steps.length > options.maxSteps) {
    await Logger.warnAlways(`Agent ${host.name}: the plan has ${plan.steps.length} steps; only the first ${options.maxSteps} are run (planning.maxSteps).`);
  }
  const steps = plan.steps.slice(0, options.maxSteps);
  // Nothing to work through: answer directly.
  if (steps.length === 0) return host.turn(task, true, signal);

  plan.start();
  const results: Array<{ description: string; result: string }> = [];
  for (const [i, step] of steps.entries()) {
    throwIfCancelled(signal);
    await Logger.info(`Step ${i + 1}/${steps.length}: ${step.description}`);
    step.start();
    try {
      const prompt = `Step ${i + 1} of ${steps.length}: ${step.description}\n\n`
        + `It is part of this task: ${task}\nDo this step only.${i > 0 ? ' Build on the results of the steps before it.' : ''}`;
      results.push({ description: step.description, result: await host.turn(prompt, steps.length === 1, signal) });
    } catch (error) {
      step.fail();
      throw error;
    }
    step.complete();
  }
  // The answer of a single step is the whole answer. It counts, also when the run was ended after it.
  if (steps.length > 1) throwIfCancelled(signal);
  const answer = steps.length === 1 ? results[0].result : await host.turn(reportPrompt(task, results), true, signal);
  plan.complete();
  return answer;
}
