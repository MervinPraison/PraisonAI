#!/usr/bin/env node
/**
 * PraisonAI TypeScript CLI
 * Implements CLI Spec v1.0.0
 * 
 * Binary: praisonai-ts
 * Package: praisonai (npm)
 */

import * as os from 'os';
import * as path from 'path';
import { validateCommand, COMMANDS, getAllFlags, EXIT_CODES, CLI_SPEC_VERSION } from './spec/cli-spec';
import { exitInvalidArgs, exitError } from './runtime/exit';
import { outputJson, formatError } from './output/json';
import { ERROR_CODES, normalizeError } from './output/errors';
import { loadCommand } from './runtime/lazy';

export interface ParsedArgs {
  command: string;
  subcommand?: string;
  args: string[];
  options: Record<string, unknown>;
}

/** Still flags of this CLI after the command line of another program (`mcp add fs npx -y server --json`). */
const OUTPUT_FLAGS = new Set(['--json', '--output', '--verbose']);

/**
 * Parse command line arguments according to CLI spec
 */
function parseArgs(argv: string[]): ParsedArgs {
  const result: ParsedArgs = {
    command: 'help',
    args: [],
    options: {}
  };

  let i = 0;
  let foundCommand = false;

  while (i < argv.length) {
    const arg = argv[i];

    if (arg === '--') {
      // Everything after -- is meant literally.
      result.args.push(...argv.slice(i + 1));
      break;
    }
    const literalFrom = result.subcommand ? COMMANDS[result.command].subcommands?.[result.subcommand]?.literalFrom : undefined;
    if (literalFrom !== undefined && result.args.length >= literalFrom && !OUTPUT_FLAGS.has(arg)) {
      result.args.push(arg);
      i++;
      continue;
    }

    const isLongFlag = arg.startsWith('--');
    if (isLongFlag || (arg.startsWith('-') && arg.length === 2)) {
      const key = arg.slice(isLongFlag ? 2 : 1);
      const matches = (flag: { name: string; short?: string }) =>
        (isLongFlag ? flag.name : flag.short) === key;
      const command = COMMANDS[result.command];
      const subcommandFlags = result.subcommand
        ? command?.subcommands?.[result.subcommand]?.flags
        : undefined;
      // Keep the chat and run aliases usable before the command name.
      const flag = getAllFlags(result.command).find(matches)
        ?? subcommandFlags?.find(matches)
        ?? COMMANDS.chat.flags?.find(matches)
        ?? COMMANDS.run.flags?.find(matches);
      const flagName = flag?.name ?? key;
      const nextArg = argv[i + 1];

      if (flag?.type === 'boolean' || !nextArg || nextArg.startsWith('-')) {
        result.options[flagName] = true;
      } else {
        // `0` stays text: commands take a number 0 for a flag that was not given.
        result.options[flagName] = flag?.type === 'integer' && /^[1-9]\d*$/.test(nextArg) ? Number(nextArg) : nextArg;
        i++;
      }
    } else if (!foundCommand) {
      // First non-flag argument is the command
      result.command = arg;
      foundCommand = true;
    } else if (!result.subcommand && COMMANDS[result.command]?.subcommands) {
      // Check if this is a subcommand
      const cmdSpec = COMMANDS[result.command];
      if (cmdSpec.subcommands && Object.prototype.hasOwnProperty.call(cmdSpec.subcommands, arg)) {
        result.subcommand = arg;
      } else {
        result.args.push(arg);
      }
    } else {
      // Positional argument
      result.args.push(arg);
    }
    i++;
  }

  // Handle --json shorthand
  if (result.options.json) {
    result.options.output = 'json';
  }

  return result;
}

/** Commands read `userId` as well as `user-id`. */
function withCamelCase(options: Record<string, unknown>): Record<string, unknown> {
  const all = { ...options };
  for (const [name, value] of Object.entries(options)) {
    all[name.replace(/-([a-z0-9])/g, (_, letter: string) => letter.toUpperCase())] ??= value;
  }
  return all;
}

/**
 * Load and execute a command (lazy loading)
 */
async function executeCommand(parsed: ParsedArgs): Promise<void> {
  const { command, subcommand, args, options } = parsed;

  // `jobs remote --help` prints its own help.
  if ((options.help || options.h) && validateCommand(command) && !(command === 'jobs' && subcommand === 'remote')) {
    await (await loadCommand('help')).execute([command], withCamelCase(options));
    return;
  }

  // Validate command exists
  if (!validateCommand(command)) {
    const isJson = options.output === 'json' || options.json;
    if (isJson) {
      outputJson(formatError(ERROR_CODES.INVALID_ARGS, `Unknown command: ${command}`));
    } else {
      console.error(`Error: Unknown command '${command}'`);
      console.error('Run "praisonai-ts help" for available commands');
    }
    process.exit(EXIT_CODES.INVALID_ARGUMENTS);
  }

  // Lazy load the command module
  try {
    const commandModule = await loadCommand(command);
    
    // Pass subcommand as first arg if present
    const commandArgs = subcommand ? [subcommand, ...args] : args;
    
    await commandModule.execute(commandArgs, withCamelCase(options));
  } catch (error: unknown) {
    const cliError = normalizeError(error);
    const isJson = options.output === 'json' || options.json;
    
    if (isJson) {
      outputJson(formatError(cliError.code, cliError.message, cliError.details));
    } else {
      console.error(`Error: ${cliError.message}`);
      if (options.verbose && error instanceof Error && error.stack) {
        console.error(error.stack);
      }
    }
    
    process.exit(cliError.exitCode);
  }
}

/**
 * Let Node keep the compiled form of what a command loads (Node 22.8+), so the
 * next start does not compile the model client again. NODE_DISABLE_COMPILE_CACHE=1
 * turns it off.
 */
function keepCompiledCode(): void {
  try {
    const { enableCompileCache } = (process.getBuiltinModule?.('node:module') ?? {}) as { enableCompileCache?: (dir: string) => unknown };
    const cacheHome = process.env.XDG_CACHE_HOME || path.join(os.homedir(), '.cache');
    enableCompileCache?.(path.join(cacheHome, 'praisonai', 'compile'));
  } catch {
    // Only a speed-up.
  }
}

/**
 * Main CLI entry point
 */
async function main(): Promise<void> {
  const argv = process.argv.slice(2);
  
  // Fast path for version
  if (argv.length === 0 || argv[0] === '--help' || argv[0] === '-h') {
    const helpModule = await import('./commands/help');
    await helpModule.execute([], {});
    return;
  }
  
  if (argv[0] === '--version') {
    const versionModule = await import('./commands/version');
    await versionModule.execute([], {});
    return;
  }

  keepCompiledCode();
  const parsed = parseArgs(argv);
  await executeCommand(parsed);
}

// Export for programmatic use
export { parseArgs, executeCommand, CLI_SPEC_VERSION };

// Run CLI if executed directly
if (require.main === module) {
  main().catch((error) => {
    console.error('Fatal error:', error.message);
    process.exit(EXIT_CODES.RUNTIME_ERROR);
  });
}
