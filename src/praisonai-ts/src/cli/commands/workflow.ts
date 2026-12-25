/**
 * Workflow command - Execute a multi-agent workflow
 */

import * as fs from 'fs';
import * as path from 'path';
import { parseYamlDocument } from '../../workflows/yaml-parser';
import { resolveConfig } from '../config/resolve';
import { printSuccess, printError, outputJson, formatSuccess, formatError } from '../output/json';
import * as pretty from '../output/pretty';
import { EXIT_CODES } from '../spec/cli-spec';
import { ERROR_CODES, normalizeError } from '../output/errors';

export interface WorkflowOptions {
  parallel?: boolean;
  model?: string;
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
}

interface WorkflowDefinition {
  name?: string;
  description?: string;
  agents?: Record<string, any>;
  steps?: Task[] | string;
}

/** The file's settings. `writer: gpt-6-luna` under `agents:` is short for `writer: { llm: gpt-6-luna }`. */
function readWorkflow(content: string): WorkflowDefinition {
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

/** What only an AgentFlow file has: steps with an `action`, a pattern such as `route:`, or agents under `roles:`. */
function isFlowFile(content: string, workflow: WorkflowDefinition): boolean {
  if (/^roles:/m.test(content)) return true;
  const steps = Array.isArray(workflow.steps) ? workflow.steps : [];
  return steps.some((step) => !('task' in step) && ['action', 'description', 'route', 'parallel', 'loop', 'repeat', 'include', 'if'].some((key) => key in step));
}

/** Run a file in the format of AgentFlow, which is also Python's. Throws when a step stops it. */
async function runFlowFile(content: string, model: string | undefined, show: boolean) {
  const { YAMLWorkflowParser, parseYamlDocument } = await import('../../workflows/yaml-parser');
  const parser = new YAMLWorkflowParser();
  const data = parser.normalizeYamlConfig(parseYamlDocument(content));
  const flow = parser.parseWorkflowData({ ...data, workflow: { default_llm: model, ...data.workflow } });
  const results: Record<string, { status: string; output?: unknown; error?: string }> = {};
  for await (const event of flow.streamEvents()) {
    if (event.type === 'step_start' && show) await pretty.info(`Running step: ${event.step}`);
    else if (event.type === 'step_finish') {
      let name = event.step;
      for (let turn = 2; name in results; turn++) name = `${event.step} (${turn})`;
      results[name] = { status: event.status, ...(event.error ? { error: event.error } : { output: event.output ?? event.text }) };
      if (show && event.text) console.log(event.text);
    } else if (event.type === 'error') throw event.error;
  }
  return results;
}

export async function execute(args: string[], options: WorkflowOptions): Promise<void> {
  const workflowFile = args[0];
  
  if (!workflowFile) {
    if (options.json || options.output === 'json') {
      printError(ERROR_CODES.MISSING_ARG, 'Please provide a workflow file path');
    } else {
      await pretty.error('Please provide a workflow file path');
    }
    process.exit(EXIT_CODES.INVALID_ARGUMENTS);
  }

  // Resolve config
  const config = resolveConfig({
    configPath: options.config,
    profile: options.profile,
    model: options.model,
    verbose: options.verbose
  });

  const startTime = Date.now();
  const outputFormat = options.json ? 'json' : (options.output || 'pretty');

  try {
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
    const results: Record<string, any> = {};
    let steps = workflow.steps || [];
    const isFlow = isFlowFile(content, workflow);
    if (isFlow) {
      if (options.parallel) throw new Error("--parallel does not work with this file. Put the steps under a 'parallel:' step instead.");
      Object.assign(results, await runFlowFile(content, config.model, outputFormat !== 'json'));
      steps = Object.keys(results).map((name) => ({ name }));
    }

    // A scalar `steps: foo` parses to a string, whose `.length` passes the
    // empty check below and then throws `steps.map is not a function`. Reject
    // anything that is not a real list up front, with a diagnosable message.
    if (!Array.isArray(steps) || steps.length === 0) {
      throw new Error(
        `No steps found in ${filePath}. A workflow needs a 'steps:' list, ` +
        `each entry naming an 'agent' and a 'task'.`
      );
    }

    for (const step of steps) {
      if (!step || typeof step !== 'object') throw new Error(`An entry of 'steps:' needs a 'name', an 'agent' and a 'task', not '${step}'.`);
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

    const { Agent } = await import('../../agent');

    // Every step used to be marked 'completed' without an agent being built or
    // a model being called, so a typo'd agent name, a missing task or an absent
    // API key all reported success. Steps run in declaration order so each can
    // see what came before; --parallel runs them together without that context.
    const failures: Array<{ step: string; error: string }> = [];
    const outputs: Record<string, string> = {};

    // A step's context is its declared `depends_on` outputs when given, else
    // every earlier step's output. Honouring depends_on means a dependent no
    // longer receives unrelated steps' text.
    const contextFor = (step: Task): string[] => {
      if (options.parallel) return [];
      const deps = step.depends_on ?? [];
      if (deps.length) {
        return deps.map(d => outputs[d]).filter((o): o is string => o != null);
      }
      return Object.values(outputs);
    };

    const runStep = async (step: Task, context: string[]): Promise<string> => {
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
        verbose: config.verbose || outputFormat !== 'json',
      });
      const prompt = context.length
        ? `${context.join('\n\n')}\n\n${step.task}`
        : String(step.task);
      const output = await agent.start(prompt);
      if (outputFormat !== 'json') await pretty.newline();
      return String(output ?? '');
    };

    const record = (step: Task, outcome: PromiseSettledResult<string>) => {
      if (outcome.status === 'fulfilled') {
        results[step.name] = { status: 'completed', output: outcome.value };
        outputs[step.name] = outcome.value;
      } else {
        const message = outcome.reason instanceof Error
          ? outcome.reason.message : String(outcome.reason);
        results[step.name] = { status: 'failed', error: message };
        failures.push({ step: step.name, error: message });
      }
    };

    if (options.parallel) {
      const settled = await Promise.allSettled(steps.map(step => runStep(step, [])));
      steps.forEach((step, i) => record(step, settled[i]));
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

    if (outputFormat === 'json') {
      outputJson(formatSuccess(
        {
          workflow: workflow.name || 'Unnamed',
          steps: steps.length,
          results
        },
        {
          duration_ms: duration,
          model: config.model
        }
      ));
    } else {
      await pretty.success(`Workflow completed in ${duration}ms`);
      await pretty.newline();
      await pretty.keyValue({
        'Steps executed': steps.length,
        'Duration': `${duration}ms`
      });
    }

  } catch (error) {
    const cliError = normalizeError(error);
    
    if (outputFormat === 'json') {
      outputJson(formatError(cliError.code, cliError.message, cliError.details));
    } else {
      await pretty.error(cliError.message);
      if (config.verbose && error instanceof Error && error.stack) {
        await pretty.dim(error.stack);
      }
    }
    
    process.exit(cliError.exitCode);
  }
}
