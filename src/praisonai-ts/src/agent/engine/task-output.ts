/**
 * Turning an agent's raw text into a `TaskOutput`, and resolving the
 * `outputConfig` object onto the task's individual output fields.
 *
 * `buildTaskOutput` ports `praisonaiagents/agents/agents.py::_process_task_result`:
 * the raw text is stripped of a markdown fence and parsed when the task asked
 * for `outputJson` or `outputPydantic`; a parse failure is recorded as a
 * non-fatal error and the raw text stands.
 *
 * `readValue` gives the checked answer back, from a Task or from what a run
 * returned.
 *
 * `resolveOutputConfig` ports
 * `praisonaiagents/workflows/workflow_configs.py::resolve_step_output_config`:
 * a string is a file path, an object supplies `file` / `json_model` /
 * `pydantic_model` / `variable`.
 */

import type { TemplateConfig } from '../features/templates';
import type { Task, TaskOutput } from '../types';
import { isSchema, isSchemaObject } from '../../schema/to-json-schema';

/** The fields an `outputConfig` (Python `TaskOutputConfig`) can carry. */
export interface ResolvedOutputConfig {
    file?: string;
    json?: unknown;
    pydantic?: unknown;
    variable?: string;
}

function isRecord(value: unknown): value is Record<string, unknown> {
    return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/** Resolve an `outputConfig` value; `undefined` when it carries nothing. */
export function resolveOutputConfig(value: unknown): ResolvedOutputConfig | undefined {
    if (value === undefined || value === null) return undefined;
    if (typeof value === 'string') return { file: value };
    if (!isRecord(value)) return undefined;
    const resolved: ResolvedOutputConfig = {};
    if (typeof value.file === 'string') resolved.file = value.file;
    const json = value.jsonModel ?? value.json_model ?? value.json;
    if (json !== undefined && json !== null) resolved.json = json;
    const pydantic = value.pydanticModel ?? value.pydantic_model ?? value.pydantic;
    if (pydantic !== undefined && pydantic !== null) resolved.pydantic = pydantic;
    if (typeof value.variable === 'string') resolved.variable = value.variable;
    return Object.keys(resolved).length > 0 ? resolved : undefined;
}

/**
 * Resolve the unified `output` of a task: a string is a file path, an object with one
 * of the names of an `outputConfig` is one, and anything else is a schema.
 */
export function resolveUnifiedOutput(output: unknown): ResolvedOutputConfig {
    if (output === undefined || output === null) return {};
    const named = typeof output === 'string' || (isRecord(output) && !isSchemaObject(output)
        && ['file', 'variable', 'json', 'jsonModel', 'json_model', 'pydantic', 'pydanticModel', 'pydantic_model'].some((key) => key in output));
    return named ? resolveOutputConfig(output) ?? {} : { json: output };
}

/**
 * Python `Agents.clean_json_output`: strip a ```json fence so the payload can
 * be parsed.
 */
export function cleanJsonOutput(raw: string): string {
    let text = raw.trim();
    if (text.startsWith('```')) {
        text = text.replace(/^```[a-zA-Z]*\s*/, '');
        if (text.endsWith('```')) text = text.slice(0, -3);
    }
    return text.trim();
}

/** The JSON that `text` is, without a fence around it; `undefined` when it is something else, or has other words around it. */
export function wholeJson(text: string): string | undefined {
    const cleaned = cleanJsonOutput(text);
    try {
        JSON.parse(cleaned);
        return cleaned;
    } catch {
        return undefined;
    }
}

/**
 * Build the `TaskOutput` for `raw`.
 *
 * A task with neither `outputJson` nor `outputPydantic` gets a plain `RAW`
 * output; asking for either parses the text and sets the matching field and
 * `outputFormat`. A parse failure is appended to the task's `nonFatalErrors`.
 */
export function buildTaskOutput(task: Task, raw: string, agentName = 'Agent'): TaskOutput {
    const output: TaskOutput = {
        description: task.description,
        summary: task.description.slice(0, 10),
        raw,
        agent: agentName,
        outputFormat: 'RAW',
    };
    if (task.outputJson === undefined && task.outputPydantic === undefined) return output;

    const cleaned = cleanJsonOutput(raw);
    let parsed: unknown;
    try {
        parsed = JSON.parse(cleaned);
    } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        task.nonFatalErrors.push(`output parse: ${message}`);
        return output;
    }

    if (task.outputJson !== undefined) {
        if (isRecord(parsed)) {
            output.outputJson = parsed;
            output.outputFormat = 'JSON';
        } else {
            task.nonFatalErrors.push('output parse: expected a JSON object');
        }
    }
    if (task.outputPydantic !== undefined) {
        if (isRecord(parsed)) {
            output.outputPydantic = parsed;
            output.outputFormat = 'Pydantic';
        } else {
            task.nonFatalErrors.push('output parse: expected a JSON object for pydantic');
        }
    }
    return output;
}

/**
 * {@link buildTaskOutput}, with the checked answer as `value` when the task has a
 * schema. An agent has made its answer fit already; what a `handler` or a guardrail
 * wrote may not, and is then a non-fatal error. So is JSON with other words around it:
 * who reads the text or the output file could not parse it. `agent` had the task, when
 * the task does not name one.
 */
export async function checkedTaskOutput(task: Task, raw: string, agentName?: string, agent: unknown = task.agent): Promise<TaskOutput> {
    const before = task.nonFatalErrors.length;
    const output = buildTaskOutput(task, raw, agentName);
    const schema = task.outputJson ?? task.outputPydantic;
    if (!isSchema(schema)) return output; // `outputJson: true` asks for JSON of any form
    const [{ TypedOutput }, { outOfResponseTemplate }] = await Promise.all([import('../loop/typed-output'), import('../features/templates')]);
    try {
        const { _templates: templates } = (agent ?? {}) as { _templates?: TemplateConfig };
        const typed = new TypedOutput(schema, templates);
        const text = outOfResponseTemplate(templates, raw);
        if (wholeJson(text) !== undefined) {
            output.value = await typed.read(raw);
        } else {
            const checked = await typed.check(text, true); // a text, where the schema asks for one
            if ('problem' in checked) throw new Error(checked.problem);
            if (checked.text !== text) throw new Error('other words stand around the JSON');
            output.value = checked.value;
        }
        task.nonFatalErrors.length = before; // a list or a text is no JSON object, but may be what was asked for
    } catch (error) {
        if (task.nonFatalErrors.length === before) task.nonFatalErrors.push(error instanceof Error ? error.message : String(error));
    }
    return output;
}

// ------------------------------------------------------------ reading a checked answer

/** One result of a run: a team's `TeamTaskResult` or a flow's `StepResult`. */
export interface TaskAnswer {
    status: string;
    /** The text, of a team's task. */
    result?: string;
    /** The text, of a flow's step. */
    output?: unknown;
    value?: unknown;
    error?: string | Error;
    warnings?: readonly string[];
}

// The ESM and the CommonJS build each load this file, and a Task may come from the other one.
const OWNER = Symbol.for('praisonai.answerOf');

/** Note that `result` is the answer of `task`, where JSON and a copy do not see it, and return it. */
export function answerOf<T extends TaskAnswer>(task: Task | undefined, result: T): T {
    return task ? Object.defineProperty(result, OWNER, { value: task }) : result;
}

/** The results in `run` that belong to `task`: several when it ran once for each item. */
export function answersTo(task: Task, run: readonly TaskAnswer[]): TaskAnswer[] {
    return run.filter((result) => (result as { [OWNER]?: Task })[OWNER] === task);
}

/** What `answers` say `task` has answered. Throws when that is nothing, so that a value always has its type. */
export function readValue(task: Task, answers: readonly TaskAnswer[]): any {
    const name = `Task "${task.name ?? task.description}"`;
    if (answers.length > 1) throw new Error(`${name} ran once for each item: read the \`value\` of each of its results.`);
    const [answer] = answers;
    if (answer?.status !== 'completed') {
        const { error } = answer ?? {};
        const why = (error instanceof Error ? error.message : error)
            ?? (answer && (task.loopOver || task.inputFile) ? 'it runs once for each item, so read the `value` of each result of the run'
                : `it is ${answer?.status ?? 'not part of this run'}`);
        throw new Error(`${name} has no answer: ${why}`);
    }
    if ((task.outputJson ?? task.outputPydantic) == null) return answer.result ?? answer.output;
    if (!('value' in answer)) { // a schema may make `undefined` of an answer
        const why = isSchema(task.outputJson ?? task.outputPydantic) ? answer.warnings?.join('; ') ?? ''
            : 'Its `output` is no schema: give a zod schema such as z.object({ ... }), another Standard Schema or a JSON Schema.';
        throw new Error(`${name} has no checked answer. ${why}`.trim());
    }
    return answer.value;
}
