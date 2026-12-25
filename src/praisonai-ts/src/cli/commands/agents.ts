/**
 * Agents command - Run multi-agent orchestration
 * 
 * Usage:
 *   praisonai-ts agents run --agents "researcher,writer" "Research AI trends"
 */

import { Agent, Agents } from '../../agent';
import { assertTeamProcess } from '../../agent/team-options';
import { resolveConfig } from '../config/resolve';
import { printSuccess, printError, outputJson, formatSuccess, formatError } from '../output/json';
import * as pretty from '../output/pretty';
import { EXIT_CODES } from '../spec/cli-spec';
import { ERROR_CODES, exitWithError, normalizeError } from '../output/errors';

export interface AgentsOptions {
  agents?: string;  // Comma-separated agent instructions
  process?: 'sequential' | 'parallel';
  model?: string;
  verbose?: boolean;
  profile?: string;
  config?: string;
  output?: 'json' | 'text' | 'pretty';
  json?: boolean;
}

/**
 * Parse agent definitions from comma-separated string
 */
function parseAgentDefinitions(agentsStr: string): string[] {
  return agentsStr.split(',').map(s => s.trim()).filter(s => s.length > 0);
}

/**
 * Execute agents run subcommand
 */
export async function executeRun(args: string[], options: AgentsOptions): Promise<void> {
  const prompt = args.join(' ');
  
  if (!prompt) {
    if (options.json || options.output === 'json') {
      printError(ERROR_CODES.MISSING_ARG, 'Please provide a prompt/task');
    } else {
      await pretty.error('Please provide a prompt/task');
    }
    process.exit(EXIT_CODES.INVALID_ARGUMENTS);
  }

  const config = resolveConfig({
    configPath: options.config,
    profile: options.profile,
    model: options.model,
    verbose: options.verbose
  });

  const startTime = Date.now();
  const outputFormat = options.json ? 'json' : (options.output || 'pretty');
  try {
    if (options.process !== undefined) assertTeamProcess(options.process);
  } catch (error) {
    await exitWithError(outputFormat, (error as Error).message, { code: ERROR_CODES.INVALID_ARGS, exitCode: EXIT_CODES.INVALID_ARGUMENTS });
  }

  try {
    // Create agents from definitions or use defaults
    // Pretty output shows the answers as they stream; a quiet agent prints nothing.
    // Those of agents at work at the same time would be mixed up, so they are shown at the end.
    const live = outputFormat === 'pretty' && options.process !== 'parallel';
    const loud = config.verbose && outputFormat !== 'json';
    const verbose = loud || live;
    let agentList: Agent[];
    
    if (options.agents) {
      const definitions = parseAgentDefinitions(options.agents);
      agentList = definitions.map((instructions, i) => 
        new Agent({
          instructions,
          name: `Agent_${i + 1}`,
          llm: config.model,
          verbose
        })
      );
    } else {
      // Default: create a researcher and writer
      agentList = [
        new Agent({
          // Keep user-controlled task text in the task/user-message channel.
          // It must not become part of the agent's trusted instructions.
          instructions: 'Research the assigned topic thoroughly.',
          name: 'Researcher',
          llm: config.model,
          verbose
        }),
        new Agent({
          instructions: 'Summarize and write a clear report based on the research provided.',
          name: 'Writer',
          llm: config.model,
          verbose
        })
      ];
    }

    if (outputFormat !== 'json') {
      await pretty.heading(`Running ${agentList.length} agents (${options.process || 'sequential'})`);
    }

    const agents = new Agents({
      agents: agentList,
      // Pass the CLI prompt as a task, rather than interpolating it into
      // trusted agent instructions (CWE-1427 prompt injection).
      // Each agent gets a task of its own; in a sequence it also sees the answers so far.
      tasks: options.agents || options.process === 'parallel'
        ? agentList.map(() => prompt)
        : [prompt, 'Summarize and write a clear report based on the research provided.'],
      process: options.process || 'sequential',
      verbose: loud,
      ...(live && {
        hooks: {
          onTaskStart: ({ agent }: { agent?: string }) => pretty.info(`${agent}:`),
          // A streamed answer does not end its line.
          onTaskComplete: () => console.log('\n'),
        },
      }),
    });

    const results = await agents.start();
    const duration = Date.now() - startTime;

    if (outputFormat === 'json') {
      outputJson(formatSuccess(
        { 
          results,
          agentCount: agentList.length,
          process: options.process || 'sequential'
        },
        {
          duration_ms: duration,
          model: config.model
        }
      ));
    } else {
      if (!live) {
        results.forEach((result, i) => {
          console.log(`\n--- Agent ${i + 1} ---\n${result}`);
        });
      }
      if (outputFormat === 'text') return;
      if (!live) console.log();
      await pretty.success(`Completed ${agentList.length} agents in ${duration}ms`);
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

/**
 * Main execute function - routes to subcommands
 */
export async function execute(args: string[], options: AgentsOptions): Promise<void> {
  const subcommand = args[0];
  const subArgs = args.slice(1);
  
  switch (subcommand) {
    case 'run':
      return executeRun(subArgs, options);
    default:
      // If no subcommand, treat as run
      if (subcommand) {
        return executeRun(args, options);
      }
      
      if (options.json || options.output === 'json') {
        printError(ERROR_CODES.MISSING_ARG, 'Please provide a task/prompt');
      } else {
        await pretty.error('Usage: praisonai-ts agents [run] <task>');
        await pretty.info('  agents run "Research AI"     - Run with default agents');
        await pretty.info('  agents run --agents "..." "Research AI" - Run with custom agents');
        await pretty.info('  agents run --process parallel "Research AI" - Run in parallel');
      }
      process.exit(EXIT_CODES.INVALID_ARGUMENTS);
  }
}
