/**
 * Run command - Run an agent with a task
 */

import { Agent } from '../../agent';
import * as fs from 'fs';
import { parseYamlDocument } from '../../workflows/yaml-parser';
import { resolveConfig } from '../config/resolve';
import { printSuccess, printError, outputJson, formatSuccess, formatError } from '../output/json';
import * as pretty from '../output/pretty';
import { EXIT_CODES } from '../spec/cli-spec';
import { ERROR_CODES, normalizeError } from '../output/errors';
import { openExtras, type AgentExtras, type ExtrasOptions } from '../runtime/agent-extras';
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
}

const TEXT_KEYS = ['name', 'instructions', 'role', 'goal', 'backstory'] as const;

/** The agent that a YAML or JSON file describes: those keys, `llm` or `model`, and `tools`. */
function readAgentFile(file: string) {
  if (!fs.existsSync(file)) throw new Error(`Agent file not found: ${file}`);
  const data = parseYamlDocument(fs.readFileSync(file, 'utf8'));
  if (!data || typeof data !== 'object' || Array.isArray(data)) throw new Error(`${file} does not describe an agent`);
  const known = [...TEXT_KEYS, 'llm', 'model', 'tools'] as string[];
  const unknown = Object.keys(data).filter((key) => !known.includes(key));
  if (unknown.length > 0) throw new Error(`${file}: unknown key ${unknown.join(', ')}. An agent file has ${known.join(', ')}.`);
  const texts: Partial<Record<(typeof TEXT_KEYS)[number], string>> = {};
  for (const key of TEXT_KEYS) if (data[key] !== undefined) texts[key] = String(data[key]);
  if (!texts.instructions && !texts.role && !texts.goal) throw new Error(`${file} needs instructions, or a role and a goal`);
  const tools = [data.tools ?? []].flat().map(String).join(',');
  return { texts, model: (data.model ?? data.llm) as string | undefined, tools };
}

export async function execute(args: string[], options: RunOptions): Promise<void> {
  const task = args.join(' ');
  
  if (!task) {
    if (options.json || options.output === 'json') {
      printError(ERROR_CODES.MISSING_ARG, 'Please provide a task');
    } else {
      await pretty.error('Please provide a task');
    }
    process.exit(EXIT_CODES.INVALID_ARGUMENTS);
  }

  const startTime = Date.now();
  const outputFormat = options.json ? 'json' : (options.output || 'pretty');

  let verbose = options.verbose;
  let extras: AgentExtras | undefined;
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
    const agent = new Agent({
      name: 'CLI Agent',
      ...(file ? file.texts : { instructions: 'You are a helpful AI assistant.' }),
      llm: config.model,
      ...extras?.config,
      verbose: config.verbose && outputFormat !== 'json'
    });
    if (conversation.history.length > 0) agent.setHistory(conversation.history);

    // Execute task. Pretty output shows the answer while it arrives.
    let shown = false;
    const show = (token: string) => {
      shown = true;
      process.stdout.write(token);
    };
    const result = await agent.start(task, undefined, outputFormat === 'pretty' ? show : undefined);
    await conversation.save(task, result);

    const duration = Date.now() - startTime;

    if (outputFormat === 'json') {
      outputJson(formatSuccess(
        { 
          result: result,
          agent: agent.name,
          task: task
        },
        {
          duration_ms: duration,
          model: config.model
        }
      ));
    } else {
      console.log(shown ? '' : result);
    }

    await extras?.close();
  } catch (error) {
    await extras?.close();
    const cliError = normalizeError(error);
    
    if (outputFormat === 'json') {
      outputJson(formatError(cliError.code, cliError.message, cliError.details));
    } else {
      await pretty.error(cliError.message);
      if (verbose && error instanceof Error && error.stack) {
        await pretty.dim(error.stack);
      }
    }
    
    process.exit(cliError.exitCode);
  }
}
