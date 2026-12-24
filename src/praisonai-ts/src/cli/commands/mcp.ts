/**
 * MCP command - Model Context Protocol management
 */

import { cliPath, readJson, updateJson } from '../runtime/local-store';
import { isRunning, runInForeground, stopRunning } from '../runtime/foreground';
import { outputJson, formatSuccess } from '../output/json';
import * as pretty from '../output/pretty';
import { exitMissingArg, exitWithError, handleCommandError } from '../output/errors';

export interface MCPOptions {
  verbose?: boolean;
  output?: 'json' | 'text' | 'pretty';
  json?: boolean;
}

interface MCPServer {
  name: string;
  command: string;
  args?: string[];
}

type Registry = Record<string, Omit<MCPServer, 'name'>>;
const registryFile = () => cliPath('mcp.json');
const emptyRegistry = (): Registry => Object.create(null);

function findServer(name: string): MCPServer | undefined {
  const registry = readJson(registryFile(), emptyRegistry());
  return Object.prototype.hasOwnProperty.call(registry, name) ? { name, ...registry[name] } : undefined;
}

export async function execute(args: string[], options: MCPOptions): Promise<void> {
  const action = args[0] || 'list';
  const actionArgs = args.slice(1);
  const outputFormat = options.json ? 'json' : (options.output || 'pretty');

  try {
    switch (action) {
      case 'list':
        await listServers(outputFormat);
        break;
      case 'add':
        await addServer(actionArgs, outputFormat);
        break;
      case 'remove':
        await removeServer(actionArgs, outputFormat);
        break;
      case 'start':
        await startServer(actionArgs, outputFormat);
        break;
      case 'stop':
        await stopServer(actionArgs, outputFormat);
        break;
      case 'help':
      default:
        await showHelp(outputFormat);
        break;
    }
  } catch (error) {
    await handleCommandError(outputFormat, error);
  }
}

async function listServers(outputFormat: string): Promise<void> {
  const servers = Object.entries(readJson(registryFile(), emptyRegistry())).map(([name, server]) =>
    ({ name, ...server, status: isRunning(name) ? 'running' : 'stopped' }));

  if (outputFormat === 'json') {
    outputJson(formatSuccess({
      servers,
      count: servers.length
    }));
  } else {
    await pretty.heading('MCP Servers');
    if (servers.length === 0) {
      await pretty.info('No MCP servers registered');
      await pretty.dim('Run "praisonai-ts mcp add <name> <command>" to add a server');
    } else {
      for (const server of servers) {
        const statusIcon = server.status === 'running' ? '🟢' : '⚪';
        await pretty.plain(`  ${statusIcon} ${server.name}`);
        await pretty.dim(`    Command: ${server.command} ${(server.args || []).join(' ')}`);
      }
    }
    await pretty.newline();
    await pretty.info(`Total: ${servers.length} servers`);
  }
}

async function addServer(args: string[], outputFormat: string): Promise<void> {
  const name = args[0];
  const command = args[1];
  const serverArgs = args.slice(2);

  if (!name || !command) {
    await exitMissingArg(outputFormat, 'Please provide server name and command: praisonai-ts mcp add <name> <command> [args...]');
  }

  const server: MCPServer = {
    name,
    command,
    args: serverArgs.length > 0 ? serverArgs : undefined
  };

  await updateJson(registryFile(), emptyRegistry(), (registry) => {
    // Not an assignment: a server may be called __proto__.
    Object.defineProperty(registry, name, {
      value: { command, args: server.args }, enumerable: true, configurable: true, writable: true,
    });
  });

  if (outputFormat === 'json') {
    outputJson(formatSuccess({ added: true, server }));
  } else {
    await pretty.success(`MCP server added: ${name}`);
    await pretty.dim(`Command: ${command} ${serverArgs.join(' ')}`);
  }
}

async function removeServer(args: string[], outputFormat: string): Promise<void> {
  const name = args[0];
  if (!name) {
    return exitMissingArg(outputFormat, 'Please provide server name');
  }

  const removed = findServer(name) !== undefined && await updateJson(registryFile(), emptyRegistry(), (registry) => {
    const known = Object.prototype.hasOwnProperty.call(registry, name);
    delete registry[name];
    return known;
  });
  if (!removed) return exitWithError(outputFormat, `Server not found: ${name}`);

  if (outputFormat === 'json') {
    outputJson(formatSuccess({ removed, name }));
  } else {
    await pretty.success(`MCP server removed: ${name}`);
  }
}

async function startServer(args: string[], outputFormat: string): Promise<void> {
  const name = args[0];
  if (!name) {
    return exitMissingArg(outputFormat, 'Please provide server name');
  }

  const server = findServer(name);
  if (!server) return exitWithError(outputFormat, `Server not found: ${name}`);

  // The server speaks MCP on stdin and stdout, so what is said here goes to stderr.
  process.exitCode = await runInForeground(name, server.command, server.args ?? [], () => {
    if (outputFormat === 'json') console.error(JSON.stringify(formatSuccess({ started: true, server })));
    else console.error(`MCP server running: ${name} (Ctrl+C or "praisonai-ts mcp stop ${name}" ends it).\nVariables such as API keys are passed on when PRAISONAI_SHELL_ENV_ALLOWLIST names them.`);
  });
}

async function stopServer(args: string[], outputFormat: string): Promise<void> {
  const name = args[0];
  if (!name) {
    return exitMissingArg(outputFormat, 'Please provide server name');
  }

  const server = findServer(name);
  if (!server) return exitWithError(outputFormat, `Server not found: ${name}`);

  if (!(await stopRunning(name))) return exitWithError(outputFormat, `Server is not running: ${name}`);

  if (outputFormat === 'json') {
    outputJson(formatSuccess({ stopped: true, server }));
  } else {
    await pretty.success(`MCP server stopped: ${name}`);
  }
}

async function showHelp(outputFormat: string): Promise<void> {
  const help = {
    command: 'mcp',
    description: 'Model Context Protocol server management',
    subcommands: [
      { name: 'list', description: 'List registered MCP servers' },
      { name: 'add <name> <cmd> [args]', description: 'Add an MCP server' },
      { name: 'remove <name>', description: 'Remove an MCP server' },
      { name: 'start <name>', description: 'Run an MCP server here until it is stopped' },
      { name: 'stop <name>', description: 'Stop an MCP server' },
      { name: 'help', description: 'Show this help' }
    ]
  };

  if (outputFormat === 'json') {
    outputJson(formatSuccess(help));
  } else {
    await pretty.heading('MCP Command');
    await pretty.plain('Model Context Protocol server management\n');
    await pretty.plain('Subcommands:');
    for (const cmd of help.subcommands) {
      await pretty.plain(`  ${cmd.name.padEnd(25)} ${cmd.description}`);
    }
  }
}
