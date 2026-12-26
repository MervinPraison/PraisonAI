/**
 * What a step can refer to by name, and the prompt of a step that has a task
 * (Python: `_substitute_action_variables`).
 */

import { evaluateWhen } from '../agent/engine/conditions';
import { substituteWorkflowVariables } from './patterns';
import { namesakeOf } from './loop-scope';
import type { WorkflowContext } from './index';

/** `value` as text for a prompt: an object as JSON, nothing as ''. */
export const textOf = (value: unknown): string =>
  (typeof value === 'string' ? value : value === undefined ? '' : JSON.stringify(value) ?? String(value));

/**
 * The variables of a run by name: the output of every step so far, as `<step>`
 * and as `<step>_output` (the name Python gives it), then what the flow was
 * given and what steps wrote with `ctx.set()`, which win. The name of an agent with
 * several steps stands for its last answer.
 */
export function flowVariables(context: WorkflowContext): Record<string, any> {
  const variables: Record<string, any> = {};
  for (const [name, result] of context.stepResults) {
    const { output } = result;
    if (output === undefined) continue;
    variables[name] = variables[`${name}_output`] = output;
    const agent = namesakeOf(result);
    if (agent !== undefined) variables[agent] = output;
  }
  return Object.assign(variables, context.metadata);
}

/**
 * Evaluate the condition of a step or a branch. It knows the variables of the run,
 * `input` (of the flow), `previous_output` (`given`, what the step is handed) and
 * `result` (the last output, unless `{{result}}` is a variable).
 */
export function flowCondition(condition: string, context: WorkflowContext, given: unknown): boolean {
  const variables: Record<string, any> = { context, ...flowVariables(context) };
  const last = [...context.stepResults.values()].filter(({ status }) => status === 'completed').pop();
  if (last && !('result' in variables && condition.includes('{{'))) variables.result = last.output;
  if (context.input !== undefined) variables.input = context.input;
  return evaluateWhen(condition, variables, given);
}

/** True when `task` names the variable that holds `input`, such as `{{item}}` or `{{item.name}}` in a loop. */
function namesInput(task: string, input: unknown, variables: Record<string, any>): boolean {
  if (input === undefined || input === null) return false;
  return [...task.matchAll(/\{\{([^}]+)\}\}/g)].some(([, name]) => variables[name.trim().split('.')[0]] === input);
}

/** Nothing has completed before this step, and it is given what the flow was started with. */
const isFirstStep = (input: unknown, context: WorkflowContext): boolean =>
  input === context.input && ![...context.stepResults.values()].some(({ status }) => status === 'completed');

/**
 * What the step is given, as text to add to its task: '' when the task says itself
 * where it goes, or when there is nothing to add.
 *
 * @param flowInput - whether a first step is told what the flow was started with.
 */
export function unplacedInput(task: string, input: unknown, context: WorkflowContext, flowInput = true): string {
  const first = isFirstStep(input, context);
  const placed = (first ? /\{\{\s*input\s*\}\}/ : /\{\{\s*previous_output\s*\}\}/).test(task);
  if (placed || (first && !flowInput) || input === null || namesInput(task, input, flowVariables(context))) return '';
  return textOf(input);
}

/** `task` with its placeholders filled in. What an answer or the input contains is never filled in. */
export function fillTask(task: string, input: unknown, context: WorkflowContext): string {
  return substituteWorkflowVariables(task, flowVariables(context), input, context.input);
}

/** The prompt of `flow.agent(agent, task)`. */
export function agentStepPrompt(task: string, input: unknown, context: WorkflowContext): string {
  const prompt = fillTask(task, isFirstStep(input, context) ? undefined : input, context);
  const added = unplacedInput(task, input, context);
  return added ? `${prompt}\n\nInput: ${added}` : prompt;
}

/** The prompt of a step with an `action` (YAML), as Python writes it. */
export function actionPrompt(action: string, input: unknown, context: WorkflowContext): string {
  const added = unplacedInput(action, input, context, false);
  return `${fillTask(action, input, context)}${added && `\n\nContext from previous step:\n${added}`}`;
}

const SUBJECT = Symbol('subject');
const CHOICE = Symbol('choice');
const ROUNDS = Symbol('rounds');
interface RoutedContext extends WorkflowContext {
  /** The item, inside a loop. */
  [SUBJECT]?: unknown;
  /** The answer that chose the route at work. */
  [CHOICE]?: string;
  /** The round of every loop around the step at work, the outermost first. */
  [ROUNDS]?: number[];
}

/** Run `work` with a loop's `item` or round, or the answer that chose a route, known to {@link inputPrompt}. */
async function within<T>(key: typeof SUBJECT | typeof CHOICE | typeof ROUNDS, value: any, context: RoutedContext, work: () => Promise<T>): Promise<T> {
  const before = context[key];
  context[key] = value;
  try {
    return await work();
  } finally {
    context[key] = before as any;
  }
}

export const withItem = <T>(item: unknown, round: number, context: WorkflowContext, work: () => Promise<T>): Promise<T> =>
  within(SUBJECT, item, context, () => within(ROUNDS, [...roundsOf(context), round], context, work));
export const withChoice = <T>(answer: unknown, context: WorkflowContext, work: () => Promise<T>): Promise<T> => within(CHOICE, textOf(answer), context, work);

/** The rounds that {@link withItem} noted. An inner loop hides the variables of the one around it, but not these. */
export const roundsOf = (context: RoutedContext): readonly number[] => context[ROUNDS] ?? [];

/** What the three above say in `context`. */
export const routedBy = (context: RoutedContext): unknown[] => [context[SUBJECT], context[CHOICE], ...roundsOf(context)];

/**
 * The prompt of an agent without a task: what it is given. An agent that a route chose is
 * told the request as well, as the answer that chose it is only a label (Python: `_execute_route`).
 */
export function inputPrompt(input: unknown, context: RoutedContext): string {
  const text = textOf(input);
  const request = textOf(context[SUBJECT] ?? context.input);
  return text && text === context[CHOICE] && request && request !== text ? `${request}\n\nContext from previous step:\n${text}` : text;
}
