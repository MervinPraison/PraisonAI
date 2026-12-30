/**
 * Run command - Run an agent with a task
 */

import { Agent } from '../../agent';
import { isSuspended } from '../../agent/run-suspended';
import * as fs from 'fs';
import { parseYamlDocument } from '../../workflows/yaml-parser';
import { resolveConfig } from '../config/resolve';
import { printSuccess, outputJson, formatSuccess } from '../output/json';
import * as pretty from '../output/pretty';
import { ERROR_CODES, exitMissingArg, exitWithError, exitWithNormalizedError } from '../output/errors';
import { EXIT_CODES } from '../spec/cli-spec';
import { openExtras, type AgentExtras, type ExtrasOptions } from '../runtime/agent-extras';
import { Logger } from '../../utils/logger';
import { openConversation } from '../runtime/conversation';

export interface RunOptions extends ExtrasOptions {
  agent?: string;
  session?: string;
  model?: string;
  verbose?: boolean;
  profile?: string;
  config?: string;
  output?: 'json' | 'text' | 'pretty';
  json?: boolean;
  durable?: boolean;
  resume?: string;
  interrupted?: boolean;
  deleteEnded?: boolean;
}

const TEXT_KEYS = ['name', 'instructions', 'role', 'goal', 'backstory'] as const;

function parseAgentFile(file: string): any {
  const text = fs.readFileSync(file, 'utf8').replace(/^\uFEFF/, '');
  if (!/\.json$/i.test(file) && !/^\s*\{/.test(text)) return parseYamlDocument(text);
  try {
    return JSON.parse(text);
  } catch {
    // What the parser says quotes the text, which may hold a key.
    throw new Error(`${file} is not valid JSON`);
  }
}

/** The agent that a YAML or JSON file describes: those keys, `llm` or `model`, and `tools`. */
function readAgentFile(file: string) {
  if (!fs.existsSync(file)) throw new Error(`Agent file not found: ${file}`);
  const data = parseAgentFile(file);
  if (!data || typeof data !== 'object' || Array.isArray(data)) throw new Error(`${file} does not describe an agent`);
  const known = [...TEXT_KEYS, 'llm', 'model', 'tools'] as string[];
  const unknown = Object.keys(data).filter((key) => !known.includes(key));
  if (unknown.length > 0) throw new Error(`${file}: unknown key ${unknown.join(', ')}. An agent file has ${known.join(', ')}.`);
  const texts: Partial<Record<(typeof TEXT_KEYS)[number], string>> = {};
  for (const key of TEXT_KEYS) if (data[key] != null) texts[key] = String(data[key]);
  if (!texts.instructions && !texts.role && !texts.goal) throw new Error(`${file} needs instructions, or a role and a goal`);
  const tools = [data.tools ?? []].flat().map(String).join(',');
  return { texts, model: (data.model ?? data.llm) as string | undefined, tools };
}

async function listInterrupted(outputFormat: string, deleteEnded?: boolean): Promise<void> {
  const { RunJournal } = await import('../../runtime/journal');
  const journal = new RunJournal();
  try {
    if (deleteEnded) {
      const deleted = await journal.deleteEndedRuns();
      return outputFormat === 'json' ? outputJson(formatSuccess({ deleted })) : pretty.plain(`Removed ${deleted} ended ${deleted === 1 ? 'run' : 'runs'}.`);
    }
    const metas = await Promise.all((await journal.interruptedRuns()).map((id) => journal.runMeta(id)));
    const runs = metas.flatMap((meta) => (meta ? [{ id: meta.runId, agent: meta.agent, startedAt: meta.createdAt * 1000, attempts: meta.attempts, lastError: meta.lastError, task: meta.task }] : []));
    if (outputFormat === 'json') return outputJson(formatSuccess({ runs, count: runs.length }));
    if (runs.length === 0) return pretty.plain('No run was interrupted.');
    const oneLine = (text: string) => [...text.replace(/\s+/g, ' ').trim()].slice(0, 60).join('');
    pretty.table(['ID', 'Agent', 'Started', 'Attempts', 'Task'],
      runs.map(({ id, agent, startedAt, attempts, task }) => [id, agent, new Date(startedAt).toLocaleString(), String(attempts), oneLine(task)]));
  } finally {
    await journal.close();
  }
}

async function readRun(runId: string) {
  const { RunJournal } = await import('../../runtime/journal');
  const journal = new RunJournal();
  return journal.runMeta(runId).finally(() => journal.close());
}

/** The task of the run to go on with, when it is one of the agent `name`. */
async function taskOf(runId: string, name: string): Promise<string | undefined> {
  const meta = await readRun(runId);
  if (meta?.metadata.team) {
    throw new Error(`The run ${runId} is one of the team '${meta.agent}'. Go on with it in its own program: team.start(input, { resumeRunId }).`);
  }
  if (meta && meta.agent !== name) {
    throw new Error(`The run ${runId} is one of the agent '${meta.agent}', and this one is '${name}'. ` +
      'Give its file with --agent, or go on with it in its own program: agent.start(task, { resumeRunId }).');
  }
  return meta?.task;
}

export async function execute(args: string[], options: RunOptions): Promise<void> {
  let task = args.join(' ');
  const outputFormat = options.json ? 'json' : (options.output || 'pretty');
  const { resume } = options;

  if (options.deleteEnded && (task || resume !== undefined || options.interrupted || options.durable || options.agent)) {
    return exitWithError(outputFormat, '--delete-ended stands alone: it removes the ended runs of all agents, and runs nothing', { code: ERROR_CODES.INVALID_ARGS, exitCode: EXIT_CODES.INVALID_ARGUMENTS });
  }
  if (options.interrupted || options.deleteEnded) {
    return listInterrupted(outputFormat, options.deleteEnded).catch((error) => exitWithNormalizedError(outputFormat, error, options));
  }
  if (!task && resume === undefined) {
    return exitMissingArg(outputFormat, 'Please provide a task');
  }

  const startTime = Date.now();

  let verbose = options.verbose;
  let extras: AgentExtras | undefined;
  let agent: Agent | undefined;
  try {
    const file = options.agent ? readAgentFile(options.agent) : undefined;
    // Resolve config with precedence
    const config = resolveConfig({
      configPath: options.config,
      profile: options.profile,
      model: options.model ?? file?.model,
      verbose: options.verbose
    });
    verbose = config.verbose;
    const tools = [file?.tools, options.tools].filter(Boolean);
    extras = await openExtras({ ...options, tools: tools.length > 1 ? tools.join(',') : tools[0] });
    const conversation = await openConversation(options);
    // Create agent
    agent = new Agent({
      name: 'CLI Agent',
      ...(file ? file.texts : { instructions: 'You are a helpful AI assistant.' }),
      llm: config.model,
      ...extras?.config,
      durable: options.durable,
      verbose: config.verbose && outputFormat !== 'json'
    });
    if (conversation.history.length > 0) agent.setHistory(conversation.history);

    if (resume !== undefined) {
      const before = await taskOf(resume, agent.name);
      task ||= before ?? '';
    }

    // Execute task. Pretty output shows the answer while it arrives.
    let shown = false;
    const show = (token: string) => {
      shown = true;
      process.stdout.write(token);
    };
    const result = await agent.start(task, undefined, outputFormat === 'pretty' ? show : undefined, undefined, undefined, { resumeRunId: resume });
    await conversation.save(task, result);

    const duration = Date.now() - startTime;

    if (outputFormat === 'json') {
      outputJson(formatSuccess(
        { 
          result: result,
          agent: agent.name,
          task: task,
          ...(agent.lastDurableRunId && { runId: agent.lastDurableRunId })
        },
        {
          duration_ms: duration,
          // An agent file may give a block with a key in it: only the name is printed.
          model: typeof config.model === 'string' ? config.model : agent['llm']
        }
      ));
    } else {
      console.log(shown ? '' : result);
    }

    await extras?.close();
  } catch (error) {
    await extras?.close();
    const runId = agent?.lastDurableRunId;
    if (runId && outputFormat !== 'json' && !isSuspended(error) && (await readRun(runId).catch(() => undefined))?.status === 'running') await Logger.warnAlways(`The run did not end. Go on with it: praisonai-ts run --resume ${runId}`);
    await exitWithNormalizedError(outputFormat, error, { verbose, ...(runId && { details: { runId } }) });
  }
}
