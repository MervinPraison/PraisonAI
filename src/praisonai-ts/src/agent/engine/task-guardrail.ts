/**
 * `guardrails`: checking a task's answer before it counts.
 *
 * Port of `praisonaiagents/task/task.py::_process_guardrail` and
 * `agents.py::_apply_task_guardrail`. A check function answers
 * `[true, replacement?]` or `[false, reason]`; a string is a rule judged by a
 * model. Anything that is not a clear yes is a no: a check that throws, or
 * returns something else, rejects the answer.
 */

import type { Agent } from '../simple';
import { Logger } from '../../utils/logger';
import type { Task, TaskOutput } from '../types';
import { checkedTaskOutput, wholeJson } from './task-output';

const REJECTED = 'Guardrail validation failed';

function readVerdict(value: unknown): [boolean, unknown] {
    if (Array.isArray(value)) {
        const [ok, payload] = value;
        if (ok === true) return [true, payload];
        // `['too short', 'no title']` is a list of problems, not a yes.
        if (!ok) return [false, payload || REJECTED];
    }
    if (typeof value === 'boolean') return value ? [true, undefined] : [false, REJECTED];
    // Python's GuardrailResult, and the result this SDK's own Guardrail returns.
    if (typeof value === 'object' && value !== null) {
        const v = value as Record<string, unknown>;
        if (typeof v.success === 'boolean') return v.success ? [true, v.result] : [false, v.error || REJECTED];
        if (typeof v.status === 'string') return v.status === 'passed' ? [true, v.modifiedContent] : [false, v.message || REJECTED];
    }
    return [false, 'Guardrail validation error: a guardrail must return [passed, valueOrReason]'];
}

/** The model that judges a written rule: a name, or the agent's own way to ask its model. */
export interface GuardrailJudge {
    model?: string;
    complete?: (prompt: string) => Promise<string>;
}

/** Ask with the agent's own model client, so its key and endpoint apply to the judge too. */
export function judgeOf(agent: any, signal?: AbortSignal): GuardrailJudge {
    return {
        model: agent?.getModel?.(),
        complete: typeof (agent as Agent | undefined)?.['completeOnce'] === 'function'
            ? (prompt) => (agent as Agent)['completeOnce']([{ role: 'user', content: prompt }], { signal })
            : undefined,
    };
}

/**
 * Judge `output` with the task's guardrail.
 *
 * @param judge - the model for a string guardrail. Without it a string cannot
 *   be judged and passes, which only happens when a caller runs it by hand.
 */
export async function runTaskGuardrail(task: Task, output: TaskOutput, judge?: GuardrailJudge): Promise<[boolean, unknown]> {
    const { guardrail } = task;
    if (typeof guardrail === 'function') {
        try {
            return readVerdict(await guardrail(output));
        } catch (err) {
            // The judge has no money left: that says nothing about the answer, and ends the run.
            if ((err as Error | null)?.name === 'BudgetExceededError') throw err;
            // GuardrailRetry is a rejection with a message for the model, not a fault.
            const feedback = (err as { feedback?: unknown } | null)?.feedback;
            if (typeof feedback === 'string') return [false, feedback || REJECTED];
            return [false, `Guardrail validation error: ${err instanceof Error ? err.message : String(err)}`];
        }
    }
    if (typeof guardrail !== 'string' || !judge) return [true, output];
    const { LLMGuardrail } = await import('../../guardrails/llm-guardrail');
    const result = await new LLMGuardrail({ name: task.name ?? 'task', criteria: guardrail, llm: judge.model, complete: judge.complete }).check(output.raw);
    return result.status === 'passed' ? [true, output] : [false, result.reasoning || result.message || REJECTED];
}

/** What a checked answer became: the output to use, or why it was rejected. */
export interface CheckedOutput {
    output: TaskOutput;
    rejection?: string;
    /** Nobody can review the answer, so another try cannot be accepted either. */
    final?: boolean;
}

/** True when a task's answer has to be accepted before it counts. */
export function needsCheck(task: Task): boolean {
    return task.guardrail !== undefined || task.humanInput;
}

/**
 * Run the task's guardrail, then ask a person when the task has `humanInput`
 * (Python: `_apply_human_review`, which only sees answers that passed the guardrail).
 * The shared approval manager asks; when nothing answers there, the terminal does.
 */
export async function checkTaskOutput(task: Task, output: TaskOutput, judge: GuardrailJudge): Promise<CheckedOutput> {
    const checked = await applyGuardrail(task, output, judge);
    if (checked.rejection !== undefined || !task.humanInput) return checked;
    const [{ reviewTaskOutput }, { createCLIApprovalPrompt }] = await Promise.all([
        import('../task-review'), import('../../ai/tool-approval'),
    ]);
    let nobody = false;
    const { approved, reason } = await reviewTaskOutput(task, checked.output.raw, {
        fallback: (request, context) => {
            nobody = !process.stdin?.isTTY;
            return createCLIApprovalPrompt()(request, context);
        },
    });
    if (approved) return checked;
    return {
        output: checked.output,
        rejection: nobody ? 'nobody can review it: set an approval backend, or run in a terminal' : reason ?? REJECTED,
        final: nobody,
    };
}

/**
 * Run the task's guardrail and apply a replacement it returned: a text, a changed
 * output, or any other value as JSON. A replacement for a task that asked for
 * structured output has to parse too.
 */
async function applyGuardrail(task: Task, output: TaskOutput, judge: GuardrailJudge): Promise<CheckedOutput> {
    const original = output.raw;
    const [ok, payload] = await task.runGuardrail(output, judge);
    if (!ok) return { output, rejection: String(payload) };

    const accepted = typeof (payload as TaskOutput | undefined)?.raw === 'string' ? payload as TaskOutput : output;
    if (typeof payload === 'string') output.raw = payload;
    else if (accepted === output && payload !== output && payload !== undefined && payload !== null && payload !== true) {
        let text: string | undefined;
        try {
            text = JSON.stringify(payload);
        } catch {
            return { output, rejection: 'The guardrail returned a value that cannot be written as JSON' };
        }
        if (text !== undefined) output.raw = text;
        else void Logger.warnAlways(`Task '${task.name ?? task.description}': the guardrail returned a ${typeof payload}, which cannot be an answer.`);
    }
    if (accepted === output && output.raw === original) return { output };
    if (task.outputJson === undefined && task.outputPydantic === undefined) return { output: accepted };
    const before = task.nonFatalErrors.length;
    const rebuilt = await checkedTaskOutput(task, wholeJson(accepted.raw) ?? accepted.raw, output.agent);
    const problems = task.nonFatalErrors.slice(before);
    return problems.length > 0
        ? { output: accepted, rejection: `The guardrail changed the answer, and the new answer is not what the task asked for (${problems.join('; ')})` }
        : { output: rebuilt };
}
