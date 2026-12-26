/** Runs one command of the CLI, as `parseArgs()` read it. */
import type { ParsedArgs } from '../index';
import { formatError, outputJson } from '../output/json';
import { ERROR_CODES, normalizeError } from '../output/errors';
import { COMMANDS, EXIT_CODES, getAllFlags, validateCommand } from '../spec/cli-spec';
import { loadCommand } from './lazy';

/** Commands read `userId` as well as `user-id`. */
function withCamelCase(options: Record<string, unknown>): Record<string, unknown> {
  const all = { ...options };
  for (const [name, value] of Object.entries(options)) {
    all[name.replace(/-([a-z0-9])/g, (_, letter: string) => letter.toUpperCase())] ??= value;
  }
  return all;
}

/** What is wrong with the first option that the command does not have. Undefined when it has them all. */
export async function unknownOption({ command, subcommand, options }: ParsedArgs): Promise<string | undefined> {
  // An option may have swallowed the command (`--quiet chat hi`): then it is the option that is wrong.
  const commands = validateCommand(command) ? [command] : Object.keys(COMMANDS);
  const known = new Map(commands.flatMap((name) => {
    const { subcommands = {} } = COMMANDS[name];
    const chosen = subcommand ? [subcommands[subcommand]] : Object.values(subcommands);
    return [...getAllFlags(name), ...chosen.flatMap(({ flags = [] }) => flags)].map((flag) => [flag.name, flag.type] as const);
  }));
  const wrong = Object.keys(options).find((name) => !known.has(name) && name !== 'help' && name !== 'h');
  if (wrong === undefined) return undefined;

  const [name] = wrong.split('=');
  const { suggest_similar } = await import('../../config');
  const near = known.has(name) ? [known.get(name) === 'boolean' ? name : `${name} <value>`] : name.length === 1 ? [] : suggest_similar(name.replace(/^no-/, ''), [...known.keys()]);
  const written = `${wrong.length === 1 ? '-' : '--'}${wrong}`;
  if (near.length === 0 && commands.length > 1) return `Unknown option: ${written}. "praisonai-ts help" shows the commands and options`;
  const names = (near.length > 0 ? near : [...known.keys()]).map((option) => `--${option}`).join(', ');
  return `Unknown option: ${written}. ${near.length > 0 ? 'The nearest is' : 'The options are'} ${names}. Text that starts with a dash goes after "--".`;
}

/** What is wrong with a value: it was left out, or the output format does not exist. Undefined when nothing is. */
export function wrongValue({ command, subcommand, options }: ParsedArgs): string | undefined {
  const { subcommands = {} } = COMMANDS[command];
  const flags = [...getAllFlags(command), ...(subcommand ? [subcommands[subcommand]] : Object.values(subcommands)).flatMap(({ flags = [] }) => flags)];
  for (const [name, value] of Object.entries(options)) {
    const flag = flags.find((one) => one.name === name);
    const formats = name === 'output' ? flag?.enum : undefined;
    if (value === true && flag && flag.type !== 'boolean' && !flag.optionalValue) return `--${name} requires a value${formats ? `: ${formats.join(', ')}` : ''}`;
    if (formats && !formats.includes(value as string)) return `Unknown output format: ${value}. Use one of: ${formats.join(', ')}`;
  }
  return undefined;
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

  const wrongOption = await unknownOption(parsed);
  if (wrongOption) {
    if (options.output === 'json' || options.json) outputJson(formatError(ERROR_CODES.INVALID_FLAG, wrongOption));
    else console.error(`Error: ${wrongOption}`);
    process.exit(EXIT_CODES.INVALID_ARGUMENTS);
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

  const valueError = wrongValue(parsed);
  if (valueError) {
    if (options.output === 'json' || options.json) outputJson(formatError(ERROR_CODES.INVALID_ARGS, valueError));
    else console.error(`Error: ${valueError}`);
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
    // A wrong profile is refused by commands that need no config as well.
    if (options.profile !== undefined) (await import('../config/resolve')).resolveConfig(options);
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
