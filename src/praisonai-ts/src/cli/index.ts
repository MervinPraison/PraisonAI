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
import { COMMANDS, getAllFlags, EXIT_CODES, CLI_SPEC_VERSION } from './spec/cli-spec';

export interface ParsedArgs {
  command: string;
  subcommand?: string;
  args: string[];
  options: Record<string, unknown>;
}

/** Still flags of this CLI after the command line of another program (`mcp add fs npx -y server --json`). */
const OUTPUT_FLAGS = new Set(['--json', '--output', '--verbose']);

/** Whether the last word is the argument that the command needs: `sandbox exec --json true` runs `true`. */
function isOnlyArgument({ command, subcommand, args }: ParsedArgs, wordsLeft: number): boolean {
  const spec = subcommand ? COMMANDS[command].subcommands?.[subcommand] : COMMANDS[command];
  return wordsLeft === 1 && args.length === 0 && Boolean(spec?.args?.[0]?.required);
}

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
      // `--json=true`. For an option that is not on/off the text stays whole, and is refused.
      const [, onOff, given] = /^--([^=]+)=(true|false)$/.exec(arg) ?? [];
      const key = onOff ?? arg.slice(isLongFlag ? 2 : 1);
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

      if (given && flag?.type !== 'boolean') {
        result.options[arg.slice(2)] = true;
      } else if (given) {
        result.options[flagName] = given === 'true';
      } else if (flag?.type === 'boolean' && literalFrom === undefined && /^(true|false)$/.test(nextArg ?? '') && !isOnlyArgument(result, argv.length - i - 1)) {
        result.options[flagName] = nextArg === 'true';
        i++;
      } else if (flag?.type === 'boolean' || !nextArg || (nextArg.startsWith('-') && !(flag?.signed && /^-\d+$/.test(nextArg))) || (flag?.optionalValue && !nextArg.endsWith(flag.optionalValue))) {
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
    } else if (!result.subcommand && result.args.length === 0 && COMMANDS[result.command]?.subcommands) {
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

/**
 * Execute a command. What runs it is loaded here: `praisonai` exports this
 * function, and a program that imports the package rarely calls it.
 */
async function executeCommand(parsed: ParsedArgs): Promise<void> {
  const { runCommand } = await import('./runtime/run-command');
  return runCommand(parsed);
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
 * Log lines without their context: a stack, and what the server sent. A command
 * says itself what went wrong; `--verbose` and LOGLEVEL=debug show the rest.
 * With `--json` all of them go to stderr.
 */
async function setUpLogs(options: ParsedArgs['options']): Promise<void> {
  const { Logger } = await import('../utils/logger');
  Logger.offStdout = options.output === 'json';
  Logger.showDetails = Boolean(options.verbose);
  if (options.verbose || process.env.LOGLEVEL === 'debug') return;
  Logger.setFormatter({ format: ({ level, message }) => `[${level === 'WARNING' ? 'WARN' : level}] ${message}` });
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
  // The AI SDK announces its warnings here, which must not end up in the JSON on stdout.
  if (parsed.options.output === 'json') console.info = console.error;
  await setUpLogs(parsed.options);
  await executeCommand(parsed);
}

// Export for programmatic use
export { main, parseArgs, executeCommand, CLI_SPEC_VERSION };

// Run CLI if executed directly
if (require.main === module) {
  main().catch((error) => {
    console.error('Fatal error:', error.message);
    process.exit(EXIT_CODES.RUNTIME_ERROR);
  });
}
