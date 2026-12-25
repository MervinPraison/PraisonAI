/** Runs one command of the CLI, as `parseArgs()` read it. */
import type { ParsedArgs } from '../index';
import { formatError, outputJson } from '../output/json';
import { ERROR_CODES, normalizeError } from '../output/errors';
import { COMMANDS, EXIT_CODES, validateCommand } from '../spec/cli-spec';
import { loadCommand } from './lazy';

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
export async function runCommand(parsed: ParsedArgs): Promise<void> {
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

  // A misspelt subcommand must not look like a success to a script.
  const { subcommands, args: ownArgs } = COMMANDS[command];
  if (subcommands && !ownArgs && !subcommand && args.length > 0 && args[0] !== 'help') {
    const message = `Unknown subcommand: ${command} ${args[0]}`;
    const names = Object.keys(subcommands).join(', ');
    if (options.output === 'json' || options.json) outputJson(formatError(ERROR_CODES.INVALID_ARGS, message, { subcommands: names }));
    else console.error(`Error: ${message}\nAvailable subcommands: ${names}`);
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
