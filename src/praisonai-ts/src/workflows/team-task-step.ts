/**
 * A `Task({ description, agent })` as a step of an `AgentFlow` (Python: any `Task`
 * may be a workflow step). A team of one runs it, so its retries, guardrails,
 * structured output, callbacks and `outputFile` work as they do in a team.
 */

import { AgentTeam } from '../agent/team';
import type { TeamResult } from '../agent/team-run';
import type { Task as TeamTask } from '../agent/types';
import type { WorkflowContext } from './index';
import { noteRetry, reporterOf } from './loop-scope';
import { substituteWorkflowVariables } from './patterns';
import { flowVariables, unplacedInput } from './step-prompt';

/** Returns the text of the answer; `onValue` gets the checked one of a task with a schema. */
export async function runTeamTask(
  task: TeamTask, input: unknown, context: WorkflowContext, onValue?: (value: unknown) => void,
): Promise<any> {
  const variables: Record<string, any> = { ...flowVariables(context), previous_output: input };
  if (context.input !== undefined) variables.input = context.input;
  // A team knows its variables by their whole name.
  for (const [placeholder, name] of `${task.description} ${task.expected_output} ${task.outputFile}`.matchAll(/\{\{\s*([^{}]+\.[^{}]+?)\s*\}\}/g)) {
    const value = substituteWorkflowVariables(placeholder, variables);
    if (value !== placeholder) variables[name] = value;
  }
  const previous = unplacedInput(task.description, input, context, false);
  const content = previous && `Context from previous step:\n${previous}`;
  const team = new AgentTeam({ agents: task.agent ? [task.agent] : [], tasks: [task], variables, verbose: false });
  const report = reporterOf(context);
  let result: TeamResult | undefined;
  if (report) {
    for await (const event of team.streamEvents(content, { rerun: true, signal: context.signal })) {
      if (event.type === 'finish' || event.type === 'error') result = event.result;
      else if (event.type === 'task_retry') noteRetry(context, event.attempt, event.reason);
      else if (event.type !== 'task_start' && event.type !== 'task_finish') {
        const { task: _name, taskId: _id, ...said } = event;
        report(said);
      }
    }
  } else {
    result = await team.start(content, { returnResult: true, rerun: true, signal: context.signal });
  }
  const outcome = result?.tasks[0];
  if (outcome?.status !== 'completed') {
    throw new Error(outcome?.error ?? result?.error ?? `Task ${outcome?.name ?? task.name} ${outcome?.status ?? 'did not run'}`);
  }
  if (task.outputVariable) context.set(task.outputVariable, outcome.result);
  if ('value' in outcome) onValue?.(outcome.value);
  return outcome.result;
}
