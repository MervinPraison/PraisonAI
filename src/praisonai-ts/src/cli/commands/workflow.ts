/**
 * Workflow command - Execute a multi-agent workflow
 */

import * as fs from 'fs';
import * as path from 'path';
import { evaluateWorkflowCondition, substituteWorkflowVariables, type FlowPause } from '../../workflows/patterns';
import { parseYamlDocument } from '../../workflows/yaml-parser';
import type { StepCacheProtocol } from '../../workflows/step-cache';
import { EXIT_CODES } from '../spec/cli-spec';
import { resolveConfig } from '../config/resolve';
import { printSuccess, outputJson, formatSuccess } from '../output/json';
import * as pretty from '../output/pretty';
import { createError, ERROR_CODES, exitMissingArg, exitWithNormalizedError } from '../output/errors';

export interface WorkflowOptions {
  parallel?: boolean;
  model?: string;
  trace?: boolean;
  /** `--cache`, alone or with a file. */
  cache?: boolean | string;
  /** `--answer`, for the pause at which the workflow waits. */
  answer?: string;
  /** `--pause-id`, the pause that the answer is for. */
  pauseId?: string;
  verbose?: boolean;
  profile?: string;
  config?: string;
  output?: 'json' | 'text' | 'pretty';
  json?: boolean;
}

interface Task {
  name: string;
  agent?: string;
  task?: string;
  depends_on?: string[];
  condition?: string | number | boolean;
  /** Seconds. */
  timeout?: number;
}

interface WorkflowDefinition {
  name?: string;
  description?: string;
  agents?: Record<string, any>;
  steps?: Task[] | string;
  variables?: Record<string, unknown>;
}

/** The file's settings. `writer: gpt-6-luna` under `agents:` is short for `writer: { llm: gpt-6-luna }`. */
export function readWorkflow(content: string): WorkflowDefinition {
  const data = parseYamlDocument(content);
  const workflow: WorkflowDefinition = data && typeof data === 'object' && !Array.isArray(data) ? data : {};
  const { agents, steps } = workflow;
  for (const [name, agent] of Object.entries(agents ?? {})) {
    if (agent === null || typeof agent !== 'object') agents![name] = agent ? { llm: String(agent) } : {};
  }
  if (Array.isArray(steps)) {
    workflow.steps = steps.map((step) => ({ ...step, ...(step.task == null ? {} : { task: String(step.task).trimEnd() }) }));
  }
  return workflow;
}

/**
 * What only an AgentFlow file has: steps with an `action`, a pattern such as `route:`, or agents under `roles:`.
 * Steps that all name just an agent are one too: each agent works on the answer before it.
 */
export function isFlowFile(content: string, workflow: WorkflowDefinition): boolean {
  if (/^roles:/m.test(content)) return true;
  const steps = Array.isArray(workflow.steps) ? workflow.steps : [];
  if (steps.some((step) => !('task' in step) && ['action', 'description', 'route', 'parallel', 'loop', 'repeat', 'include', 'if', 'pause'].some((key) => key in step))) return true;
  return steps.some((step) => step.agent) && !steps.some((step) => 'task' in step || 'depends_on' in step);
}

/** The flow in a file in the format of AgentFlow, which is also Python's. `input` takes the place of the file's `topic`. */
export async function readFlowFile(content: string, model?: string, input?: string, cache?: StepCacheProtocol) {
  const { YAMLWorkflowParser, parseYamlDocument } = await import('../../workflows/yaml-parser');
  const parser = new YAMLWorkflowParser();
  parser.cache = cache;
  const file = parseYamlDocument(content);
  const data = parser.normalizeYamlConfig(input && file && 'topic' in file ? { ...file, topic: input } : file);
  return parser.parseWorkflowData({ ...data, workflow: { default_llm: model, ...data.workflow } });
}

/** Where `--cache` keeps the finished steps of the workflow `name` in `file`. Another file may have the same name, and must not take its answers. */
async function openCache(given: string | true, name: string, file: string) {
  const [{ FileStepCache }, { getDataDir }, { cacheFileName }] = await Promise.all([
    import('../../workflows/file-step-cache'), import('../../utils/data-dir'), import('../../cache/file-key'),
  ]);
  return new FileStepCache(given === true ? path.join(getDataDir(), 'runs', cacheFileName(`flow-${name} ${file}`)) : given);
}

type StepResults = Record<string, { status: string; output?: unknown; error?: string; message?: string; cached?: true }>;

/** The value of `--answer`: JSON, else the text itself. What starts like an object or a list has to be one. */
function readAnswer(given: string): unknown {
  try {
    return JSON.parse(given);
  } catch {
    if (/^\s*[[{]/.test(given)) throw createError(ERROR_CODES.INVALID_ARGS, `--answer is not valid JSON: ${given}`, EXIT_CODES.INVALID_ARGUMENTS);
    return given;
  }
}

/** Run a flow file and add how each step ended to `results`. Returns the pause at which it waits. Throws when a step stops it. */
async function runFlowFile(
  content: string, results: StepResults, model: string | undefined, input: string | undefined, show: boolean, cache?: StepCacheProtocol, answer?: string, pauseId?: string,
): Promise<FlowPause | undefined> {
  const flow = await readFlowFile(content, model, input, cache);
  for await (const event of flow.streamEvents(input, { ...(answer !== undefined && { answer: { data: readAnswer(answer), pauseId } }) })) {
    if (event.type === 'step_start' && show) await pretty.info(`Running step: ${event.step}`);
    else if (event.type === 'step_finish' || event.type === 'paused') {
      let name = event.step;
      for (let turn = 2; name in results; turn++) name = `${event.step} (${turn})`;
      if (event.type === 'paused') {
        results[name] = { status: 'paused', message: event.message };
        return event.result.paused;
      }
      results[name] = {
        status: event.status, ...(event.error ? { error: event.error } : { output: event.output === undefined ? event.text : event.output }), ...(event.cached && { cached: true }),
      };
      if (show && event.cached) await pretty.info(`${event.step} was taken from the cache`);
      if (show && event.text) console.log(event.text);
    } else if (event.type === 'error') throw event.error;
  }
  return undefined;
}

/** The variables a task or a condition names: `{{one.title}}` names `one`. A condition without braces is searched for the name itself. */
function namesAny({ task = '', condition }: Task, names: string[]): boolean {
  const texts = [task, String(condition ?? '')];
  const placed = texts.flatMap((text) => [...text.matchAll(/\{\{([^}]+)\}\}/g)].map(([, name]) => name.trim()));
  const words = texts[1].includes('{{') ? '' : ` ${texts[1]} `;
  return names.some((name) => placed.some((one) => one === name || one.startsWith(`${name}.`))
    || words.split(name).some((before, i, all) => i + 1 < all.length && /\W$/.test(before) && /^\W/.test(all[i + 1])));
}

/**
 * With --parallel, the steps that each step waits for: those in `depends_on`, and the earlier
 * ones its task or condition names. Throws when steps wait for each other.
 *
 * @param last - the names that stand for the last answer before the step.
 */
function planParallel(steps: Task[], last: string[]): Map<Task, Task[]> {
  const waits = new Map(steps.map((step, i): [Task, Task[]] => {
    const all = !step.depends_on!.length && namesAny(step, last);
    return [step, steps.filter((other, at) => other !== step
      && (step.depends_on!.includes(other.name) || (at < i && (all || namesAny(step, [other.name])))))];
  }));
  const ready = new Set<Task>();
  for (let before = -1; before < ready.size;) {
    before = ready.size;
    for (const [step, others] of waits) if (others.every((other) => ready.has(other))) ready.add(step);
  }
  const stuck = steps.filter((step) => !ready.has(step));
  if (stuck.length) throw new Error(`These steps wait for each other, so --parallel cannot start them: ${stuck.map(({ name }) => name).join(', ')}`);
  return waits;
}

const INPUT = /\{\{\s*input\s*\}\}/;

/** Record what runs from here on. The returned function prints it to stderr, so that `--json` stays JSON. */
async function startTrace(): Promise<() => void> {
  const { MemoryObservabilityAdapter, setObservabilityAdapter, resetObservabilityAdapter } = await import('../../observability');
  const recorded = new MemoryObservabilityAdapter();
  setObservabilityAdapter(recorded);
  return () => {
    resetObservabilityAdapter();
    const spans = recorded.getAllSpans();
    if (spans.length === 0) return;
    const print = (parentId: string | undefined, indent: string) => {
      for (const span of spans.filter((one) => one.parentId === parentId)) {
        const took = span.endTime === undefined ? 'not finished' : `${span.endTime - span.startTime}ms`;
        console.error(`${indent}${span.kind} ${span.name}: ${span.status}, ${took}`);
        print(span.id, `${indent}  `);
      }
    };
    console.error('Trace:');
    print(undefined, '  ');
  };
}

export async function execute(args: string[], options: WorkflowOptions): Promise<void> {
  const workflowFile = args[0];
  const outputFormat = options.json ? 'json' : (options.output || 'pretty');
  
  if (!workflowFile) {
    return exitMissingArg(outputFormat, 'Please provide a workflow file path');
  }

  // Resolve config
  const config = resolveConfig({
    configPath: options.config,
    profile: options.profile,
    model: options.model,
    verbose: options.verbose
  });

  const startTime = Date.now();
  const input = args.slice(1).join(' ') || undefined;
  const results: Record<string, any> = {};
  let printTrace: (() => void) | undefined;

  try {
    if (options.pauseId !== undefined && options.answer === undefined) throw new Error('--pause-id goes with --answer.');
    if (options.trace) printTrace = await startTrace();
    // Read and parse workflow file
    const filePath = path.resolve(workflowFile);
    if (!fs.existsSync(filePath)) {
      throw new Error(`Workflow file not found: ${filePath}`);
    }

    const content = fs.readFileSync(filePath, 'utf-8');
    const workflow = readWorkflow(content);

    if (outputFormat !== 'json') {
      await pretty.heading(`Executing workflow: ${workflow.name || 'Unnamed'}`);
      if (workflow.description) {
        await pretty.info(workflow.description);
      }
    }

    // Execute workflow steps
    let steps = workflow.steps || [];
    let paused: FlowPause | undefined;
    const isFlow = isFlowFile(content, workflow);
    if (isFlow) {
      if (options.parallel) throw new Error("--parallel does not work with this file. Put the steps under a 'parallel:' step instead.");
      const first = (Array.isArray(steps) ? steps[0] : undefined) as object | undefined;
      if (input !== undefined && !/\{\s*(input|topic)\s*\}/.test(content) && (!first || 'action' in first || 'description' in first)) {
        await pretty.warn(`No step of this file says {{input}}, so "${input}" may not reach an agent.`);
      }
      const cache = options.cache ? await openCache(options.cache, workflow.name || 'Unnamed', filePath) : undefined;
      if (cache && outputFormat !== 'json') await pretty.info(`Finished steps are kept in ${cache.path}`);
      paused = await runFlowFile(content, results, config.model, input, outputFormat !== 'json', cache, options.answer, options.pauseId);
      steps = Object.keys(results).map((name) => ({ name }));
    }

    if (options.cache && !isFlow) throw new Error("--cache does not work with this file: its steps have a 'task'. It keeps the steps of a file whose steps have an 'action'.");
    if (options.answer !== undefined && !isFlow) throw new Error("--answer does not work with this file: it has no 'pause:' step.");

    // A scalar `steps: foo` parses to a string, whose `.length` passes the
    // empty check below and then throws `steps.map is not a function`. Reject
    // anything that is not a real list up front, with a diagnosable message.
    if (!Array.isArray(steps) || steps.length === 0) {
      throw new Error(
        `No steps found in ${filePath}. A workflow needs a 'steps:' list, ` +
        `each entry naming an 'agent' and a 'task'.`
      );
    }

    for (const [index, step] of steps.entries()) {
      if (!step || typeof step !== 'object') throw new Error(`An entry of 'steps:' needs a 'name', an 'agent' and a 'task', not '${step}'.`);
      step.name ??= `step ${index + 1}`;
      if (step.timeout != null && !(Number(step.timeout) > 0)) throw createError(ERROR_CODES.WORKFLOW_ERROR, `Step '${step.name}': timeout '${step.timeout}' is not a number of seconds above 0.`);
      step.depends_on = [step.depends_on ?? []].flat();
      const unknown = step.depends_on.find((name) => !steps.some((other) => other?.name === name));
      if (unknown !== undefined) throw new Error(`Step '${step.name}' depends on '${unknown}', which is not a step of the workflow.`);
    }

    // A declared `agents:` block that names an agent a step never references,
    // or a step referencing an agent the block never declares, is a wrong-schema
    // file -- flag it rather than silently running with the generic fallback.
    const declaredAgents = workflow.agents || {};
    if (Object.keys(declaredAgents).length) {
      for (const step of steps) {
        if (step.agent && !(step.agent in declaredAgents)) {
          throw new Error(
            `Step '${step.name}' references agent '${step.agent}', ` +
            `which is not defined in the workflow's 'agents:' block.`
          );
        }
      }
    }

    // The text after the file goes where the tasks say `{{input}}`, else to the steps that nothing comes before.
    const placed = steps.some((step) => step.task?.match(INPUT));
    const taskOf = (step: Task, first: boolean, variables: Record<string, unknown>): string => {
      const text = substituteWorkflowVariables(step.task!, variables);
      return input === undefined || placed || !first ? text : `${text}\n\nInput: ${input}`;
    };

    const { Agent } = await import('../../agent');

    // Every step used to be marked 'completed' without an agent being built or
    // a model being called, so a typo'd agent name, a missing task or an absent
    // API key all reported success. Steps run in declaration order so each can
    // see what came before; --parallel starts each one as soon as those it depends on are done.
    const failures: Array<{ step: string; error: string }> = [];
    const outputs: Record<string, string> = {};

    // A step's context is its declared `depends_on` outputs when given, else
    // every earlier step's output. Honouring depends_on means a dependent no
    // longer receives unrelated steps' text.
    const lastNames = ['previous_output', 'result'].filter((name) => !(name in (workflow.variables ?? {})) && !steps.some((step) => step.name === name));
    const contextFor = (step: Task): string[] => {
      const deps = step.depends_on ?? [];
      if (deps.length) {
        return deps.map(d => outputs[d]).filter((o): o is string => o != null);
      }
      if (!options.parallel) return Object.values(outputs);
      // Together with others, a step gets the earlier answers only when it asks for the last one.
      if (!namesAny(step, lastNames)) return [];
      return steps.slice(0, steps.indexOf(step)).map(({ name }) => outputs[name]).filter((o) => o != null);
    };

    /** The answer, or undefined when the condition of the step is false. */
    const runStep = async (step: Task, context: string[]): Promise<string | undefined> => {
      // What `condition:` and `task:` can name.
      const last = context.at(-1);
      const variables = {
        ...(last !== undefined && { result: last, previous_output: last }), ...workflow.variables, ...outputs, ...(input !== undefined && { input }),
      };
      if (step.condition != null && step.condition !== '' && !evaluateWorkflowCondition(String(step.condition), variables, last)) {
        if (outputFormat !== 'json') await pretty.info(`Skipped step: ${step.name}, its condition is false`);
        return undefined;
      }
      if (outputFormat !== 'json') {
        await pretty.info(`Running step: ${step.name}`);
      }
      if (!step.task) {
        throw new Error(`Step '${step.name}' has no 'task' to run`);
      }
      const declared: any = declaredAgents[step.agent || ''] || {};
      const agent = new Agent({
        name: step.agent || step.name,
        instructions: declared.instructions || declared.role ||
          'You are a helpful AI assistant executing one step of a workflow.',
        llm: declared.llm || config.model,
        // The steps' answers are shown as they stream; a quiet agent prints nothing.
        verbose: outputFormat !== 'json',
      });
      const prompt = [...context, taskOf(step, context.length === 0, variables)].join('\n\n');
      const limit = step.timeout == null ? undefined : AbortSignal.timeout(Number(step.timeout) * 1000);
      const output = await agent.start(prompt, { signal: limit }).catch((error) => {
        throw limit?.aborted ? new Error(`timed out after ${step.timeout} s`) : error;
      });
      if (outputFormat !== 'json') await pretty.newline();
      return String(output ?? '');
    };

    const record = (step: Task, outcome: PromiseSettledResult<string | undefined>) => {
      if (outcome.status === 'fulfilled' && outcome.value === undefined) {
        results[step.name] = { status: 'skipped' };
      } else if (outcome.status === 'fulfilled') {
        results[step.name] = { status: 'completed', output: outcome.value };
        outputs[step.name] = outcome.value!;
      } else {
        const message = outcome.reason instanceof Error
          ? outcome.reason.message : String(outcome.reason);
        results[step.name] = { status: 'failed', error: message };
        failures.push({ step: step.name, error: message });
      }
    };

    if (options.parallel) {
      const waits = planParallel(steps, lastNames);
      const work = new Map<Task, Promise<string | undefined>>();
      const notRun = new Set<Task>();
      const start = (step: Task): Promise<string | undefined> => {
        let running = work.get(step);
        if (!running) {
          running = (async () => {
            const before = await Promise.allSettled(waits.get(step)!.map(start));
            // As without --parallel, nothing is asked of a step whose dependency failed.
            if (before.some(({ status }) => status === 'rejected')) {
              notRun.add(step);
              throw new Error('a step before it failed');
            }
            const output = await runStep(step, contextFor(step));
            if (output !== undefined) outputs[step.name] = output;
            return output;
          })();
          work.set(step, running);
        }
        return running;
      };
      const settled = await Promise.allSettled(steps.map(start));
      steps.forEach((step, i) => { if (!notRun.has(step)) record(step, settled[i]); });
    } else {
      for (const step of isFlow ? [] : steps) {
        const settled = await Promise.allSettled([runStep(step, contextFor(step))]);
        record(step, settled[0]);
        // A failed step stops a sequential run; carrying on would feed the next
        // step context that was never produced.
        if (failures.length) break;
      }
    }

    if (failures.length) {
      throw new Error(
        `${failures.length} of ${steps.length} step(s) failed: ` +
        failures.map(f => `${f.step}: ${f.error}`).join('; ')
      );
    }

    const duration = Date.now() - startTime;
    printTrace?.();

    if (outputFormat === 'json') {
      outputJson(formatSuccess(
        {
          workflow: workflow.name || 'Unnamed',
          steps: steps.length,
          results,
          ...(paused && { paused })
        },
        {
          duration_ms: duration,
          model: config.model
        }
      ));
    } else {
      if (!paused) await pretty.success(`Workflow completed in ${duration}ms`);
      else await pretty.info(`The workflow waits for an answer. Run the same command again with --answer <answer> --pause-id ${paused.id}\n${paused.message}`);
      await pretty.newline();
      await pretty.keyValue({
        'Steps executed': Object.values(results).filter(({ status }) => status !== 'skipped' && status !== 'paused').length,
        'Duration': `${duration}ms`
      });
    }

  } catch (error) {
    printTrace?.();
    // The answers so far, in the form they have under `data` when all went well.
    const details = Object.keys(results).length > 0 ? { results } : undefined;
    await exitWithNormalizedError(outputFormat, error, { verbose: config.verbose, details });
  }
}
